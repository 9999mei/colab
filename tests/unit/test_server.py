"""Unit tests for manager/app.py, manager/server.py, manager/__main__.py, and NB-4."""

from __future__ import annotations

import hashlib
import http.client
import http.server
import io
import json
import os
import re
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock
from typing import Any
from urllib.parse import quote

from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from manager import __main__ as cli_main
from manager import colab_lib
from manager.accounts import AccountManager
from manager.allocation import AllocationResult
from manager.app import ManagerApp
from manager.catalog import CatalogStore
from manager.colab_lib import AuthExpiredError, CcuSnapshot, ServerAssignment
from manager.config import Config
from manager.contract import (
    FailureKind,
    AuthStatus,
    DeployResponse,
    ErrorResponse,
    FitView,
    InspectionView,
    InstanceState,
    LlmTestResult,
    MachinePhase,
    ModelKind,
    PresetDraft,
    PresetMachineDraft,
    RouteState,
    StateView,
    TodoKind,
    TodoView,
)
from manager.deploy import DeployManager
from manager.deploy_models import SwitchState
from manager.gateway import GatewayKeyStore, GatewayServer
from manager.monitor import Monitor
from manager.oauth import OAuthManager
from manager.presets import PresetManager
from manager.procs import PortHolder
from manager.local_listener import LocalHandler, LocalHTTPServer
from manager.server import ManagerServer, ROUTES, STATIC_FILES
from manager.ssh_link import SshLink
from manager.store import JsonStore
from manager.vm import VmStatus
from tests.fixtures.catalog import PROJECT_ROOT, write_catalog_copy
from tests.fixtures.fake_comfy_http import comfy_handler
from tests.fixtures.fake_instance import FakeInstance
from tests.fixtures.fakes import CommandResult, FakeRunner, fresh_vm_answer, start_tcp_http_server, start_unix_http_server
from tests.fixtures.lan import WS_HEADERS, RawClient, private_ip
from tests.fixtures.local_pc import USER_PC_CHOICES, USER_PC_FILES, LocalPc, PcRuntime
from tests.fixtures.web_machine import probe_inspection_output

# The LAN address the app is told it has (a private one, so the page's LAN URL is offered); the LAN flow tests
# connect through this machine's real private address instead.
LAN_IP = "192.168.1.20"


def _make_config(base: Path, *, manager_port: int = 0, gateway_port: int = 0) -> Config:
    base.mkdir(parents=True, exist_ok=True)
    cat_path = write_catalog_copy(base / "models.json")
    return Config(
        project_root=Path(__file__).resolve().parents[2],
        catalog_path=cat_path,
        config_dir=base / "cfg",
        cache_dir=base / "cache",
        colab_bin=Path("/usr/bin/false"),
        ssh_bin=Path("/usr/bin/ssh"),
        lsof_bin=Path("/usr/sbin/lsof"),
        manager_port=manager_port,
        gateway_port=gateway_port,
    )


def _mk_assign(endpoint: str, accelerator: str = "G4") -> ServerAssignment:
    return ServerAssignment(
        endpoint=endpoint,
        accelerator=accelerator,
        variant="GPU",
        machine_shape="standard",
        token="tok",
        url=f"https://{endpoint}.example.test",
    )


class _FakeCreds:
    def __init__(self, code: str) -> None:
        self.code = code

    def to_json(self) -> str:
        return json.dumps(
            {
                "type": "authorized_user",
                "refresh_token": f"rt-{self.code}",
                "client_id": "cid",
                "client_secret": "csec",
            }
        )


class _FakeFlow:
    def __init__(self) -> None:
        self.credentials: _FakeCreds | None = None

    def authorization_url(self, **_kw: Any) -> tuple[str, str]:
        return "https://accounts.google.test/oauth?fake=1", "state-1"

    def fetch_token(self, code: str) -> None:
        self.credentials = _FakeCreds(code)


def _seed_account(
    app: ManagerApp,
    email: str,
    *,
    balance: float = 100.0,
    rate: float = 0.0,
    eligible: tuple[str, ...] = ("G4", "A100", "L4", "T4"),
    assignments: list[ServerAssignment] | None = None,
    auth: AuthStatus = AuthStatus.ok,
) -> None:
    cred_path = app.config.account_cred_path(email)
    cred_path.parent.mkdir(parents=True, exist_ok=True)
    cred_path.write_text('{"type":"authorized_user"}', encoding="utf-8")
    app.store.update(
        lambda d: d.setdefault("accounts", {}).setdefault(
            email, {"email": email, "threshold": 0.0, "action": "remind"}
        )
    )
    if auth == AuthStatus.reauth_required:
        app.accounts.record_facts(email, auth=AuthStatus.reauth_required)
    else:
        app.accounts.record_facts(
            email,
            ccu=CcuSnapshot(
                balance=balance,
                rate_hourly=rate,
                assignments_count=len(assignments or []),
                eligible_gpus=eligible,
                ineligible_gpus=(),
            ),
            assignments=list(assignments) if assignments is not None else [],
        )


def _running_image_instance(app: ManagerApp, sock_path: Path) -> str:
    """A running qwen-image instance forwarding to `sock_path`, its route published (which opens its listener)."""
    _seed_account(app, "a1@example.test", eligible=("G4",))
    pid = app.presets.create(
        PresetDraft(name="生图", idle_minutes=30, machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen-image-2.1-uc"])])
    )
    mid = app.deploy.start_preset(pid)[0]
    app.deploy.apply_allocation_result(mid, AllocationResult(ok=True, assignment=_mk_assign("m-s-gen")))
    wf = app.config.project_root / "comfy_assets" / "workflows" / "qwen_image_auto_api.json"
    with app.deploy._lock:
        m = app.deploy._machines[mid]
        m.phase = MachinePhase.running
        m.workflow_sha256 = {"qwen_image_auto_api.json": hashlib.sha256(wf.read_bytes()).hexdigest()}
        m.instances[0].state = InstanceState.ready
        m.instances[0].forward_ready = True
        m.instances[0].sock_path = str(sock_path)
    app.listeners.start()
    app.deploy.refresh_routes()  # the publication that opens the instance's listener
    return mid


def _build_app(
    base: Path,
    *,
    unassign_fn=None,
    list_fn=None,
    runner: FakeRunner | None = None,
    test_llm_fn=None,
    gateway_port: int = 0,
) -> tuple[ManagerApp, ManagerServer, FakeRunner]:
    cfg = _make_config(base, manager_port=0, gateway_port=gateway_port)
    cat_store = CatalogStore(cfg.catalog_path, cfg.project_root)
    cat_store.reload()
    store = JsonStore(cfg.state_path)
    oauth = OAuthManager(
        flow_factory=_FakeFlow,
        fetch_email=lambda creds: f"{creds.code}@example.test",
    )
    accounts = AccountManager(cfg, store, oauth)
    presets = PresetManager(store)
    fake_runner = runner or FakeRunner()
    ssh = SshLink(runner=fake_runner)

    unassign_cb = unassign_fn or (lambda _c, _ep: None)
    list_cb = list_fn or (lambda _c: [])

    deploy = DeployManager(
        config=cfg,
        store=store,
        catalog_store=cat_store,
        accounts=accounts,
        presets=presets,
        ssh=ssh,
        list_fn=list_cb,
        unassign_fn=unassign_cb,
        remove_local_fn=lambda _p, _s: None,
        verify_identity_fn=lambda _s, _n, _m: True,
        spawn_workers=False,
    )
    key_store = GatewayKeyStore(cfg.gateway_key_path)
    gateway = GatewayServer(
        host="127.0.0.1",
        port=gateway_port,
        key_store=key_store,
        routes_fn=deploy.routes,
        catalog_store=cat_store,
        max_body=cfg.gateway_max_body,
        lsof_bin=cfg.lsof_bin,
    )
    monitor = Monitor(
        config=cfg,
        accounts=accounts,
        deploy=deploy,
        ssh=ssh,
        ccu_fn=lambda _c: CcuSnapshot(100.0, 0.0, 0, ("G4",), ()),
        list_fn=list_cb,
        notify_fn=lambda _t, _b: None,
        async_release=False,
    )
    kwargs: dict[str, Any] = {
        "config": cfg,
        "catalog_store": cat_store,
        "store": store,
        "oauth": oauth,
        "accounts": accounts,
        "presets": presets,
        "deploy": deploy,
        "key_store": key_store,
        "ssh": ssh,
        "gateway": gateway,
        "monitor": monitor,
        "lan_ip_fn": lambda: LAN_IP,
        "unassign_fn": unassign_cb,
        "list_fn": list_cb,
        "self_check_fn": lambda: None,
        "export_keyring_fn": lambda: None,
        "async_stop": False,
        "local_runtime": PcRuntime(),  # never the project's own runtime on this machine
    }
    if test_llm_fn is not None:
        kwargs["test_llm_fn"] = test_llm_fn
    app = ManagerApp(**kwargs)
    srv = ManagerServer(app, port=0)
    return app, srv, fake_runner


class TestManagerServer(unittest.TestCase):
    def _req(
        self,
        port: int,
        method: str,
        path: str,
        *,
        body: Any = None,
        headers: dict[str, str] | None = None,
        host: str | None = None,
        json_header: bool = True,
    ) -> tuple[int, bytes]:
        hdrs: dict[str, str] = {"Host": host or f"127.0.0.1:{port}"}
        raw_body: bytes | None = None
        if method in ("POST", "PUT", "PATCH", "DELETE") and json_header:
            hdrs["Content-Type"] = "application/json"
        if body is not None:
            if isinstance(body, (bytes, bytearray)):
                raw_body = bytes(body)
            else:
                raw_body = json.dumps(body).encode("utf-8")
        if headers:
            hdrs.update(headers)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(method, path, body=raw_body, headers=hdrs)
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def test_security_host_origin_and_json_content_type(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, srv, _ = _build_app(Path(td))
            srv.start()
            try:
                p = srv.bound_port
                # Invalid Host -> 403 forbidden_origin
                st, raw = self._req(p, "GET", "/api/ping", host="evil.example:8766")
                self.assertEqual(st, 403)
                self.assertEqual(ErrorResponse.model_validate_json(raw).error.code, "forbidden_origin")

                # Invalid Origin -> 403 forbidden_origin
                st2, raw2 = self._req(
                    p, "GET", "/api/ping", headers={"Origin": "http://evil.example"}
                )
                self.assertEqual(st2, 403)
                self.assertEqual(ErrorResponse.model_validate_json(raw2).error.code, "forbidden_origin")

                # Valid localhost Origin -> 200
                st3, _ = self._req(
                    p, "GET", "/api/ping",
                    host=f"localhost:{p}",
                    headers={"Origin": f"http://localhost:{p}"},
                )
                self.assertEqual(st3, 200)

                # Write request without application/json -> 415 unsupported_media_type
                st4, raw4 = self._req(
                    p, "POST", "/api/oauth", body=b"{}", json_header=False,
                    headers={"Content-Type": "text/plain"},
                )
                self.assertEqual(st4, 415)
                self.assertEqual(
                    ErrorResponse.model_validate_json(raw4).error.code, "unsupported_media_type"
                )

                # Invalid JSON / invalid Pydantic field -> 400 invalid_request
                st5, raw5 = self._req(p, "POST", "/api/accounts", body=b"{not-json")
                self.assertEqual(st5, 400)
                self.assertEqual(ErrorResponse.model_validate_json(raw5).error.code, "invalid_request")

                st6, raw6 = self._req(p, "POST", "/api/accounts", body={"flow_id": "", "code": ""})
                self.assertEqual(st6, 400)
                self.assertEqual(ErrorResponse.model_validate_json(raw6).error.code, "invalid_request")
            finally:
                srv.stop()

    def test_built_on_the_shared_listener_on_the_wildcard_address(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _, srv, _ = _build_app(Path(td))
            self.assertTrue(issubclass(srv._handler_cls, LocalHandler))
            srv.start()
            try:
                self.assertIsInstance(srv._httpd, LocalHTTPServer)
                assert srv._httpd is not None
                self.assertEqual(srv._httpd.server_address[0], "0.0.0.0")
            finally:
                srv.stop()

    def test_registered_static_assets_served_with_type_and_missing_is_404(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            app, _, _ = _build_app(base / "app")
            web_dir = base / "web"
            for _path, (filename, _ctype) in STATIC_FILES.items():
                target = web_dir / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"/* {filename} */", encoding="utf-8")
            srv = ManagerServer(app, port=0, web_dir=web_dir)
            srv.start()
            try:
                p = srv.bound_port
                for path, (filename, ctype) in STATIC_FILES.items():
                    conn = http.client.HTTPConnection("127.0.0.1", p, timeout=5)
                    try:
                        conn.request("GET", path, headers={"Host": f"127.0.0.1:{p}"})
                        resp = conn.getresponse()
                        body = resp.read()
                        self.assertEqual(resp.status, 200, path)
                        self.assertEqual(resp.getheader("Content-Type"), ctype, path)
                        self.assertEqual(body, f"/* {filename} */".encode("utf-8"), path)
                    finally:
                        conn.close()
                (web_dir / "ui" / "gen_result.js").unlink()
                st, raw = self._req(p, "GET", "/ui/gen_result.js")
                self.assertEqual(st, 404)
                self.assertEqual(ErrorResponse.model_validate_json(raw).error.code, "not_found")
                st_unknown, _ = self._req(p, "GET", "/ui/unlisted.js")
                self.assertEqual(st_unknown, 404)
            finally:
                srv.stop()

    def test_every_asset_the_index_page_loads_is_registered_and_exists(self) -> None:
        web = PROJECT_ROOT / "manager" / "web"
        loaded = set(re.findall(r'(?:src|href)="(/[^"#?]*)"', (web / "index.html").read_text(encoding="utf-8")))
        self.assertEqual(sorted(loaded - set(STATIC_FILES)), [])  # a script or style the server would answer with 404
        self.assertEqual([path for path, (filename, _) in STATIC_FILES.items() if not (web / filename).is_file()], [])

    def test_all_api_routes_mounted_and_state_validates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            srv.start()
            try:
                p = srv.bound_port
                self.assertEqual(len(ROUTES), 52)

                # Static index.html + ping
                st_idx, html = self._req(p, "GET", "/")
                self.assertEqual(st_idx, 200)
                self.assertIn(b"<!DOCTYPE html>", html)

                st_ping, b_ping = self._req(p, "GET", "/api/ping")
                self.assertEqual(st_ping, 200)
                self.assertTrue(json.loads(b_ping)["ok"])

                # OAuth start + complete account add (201)
                st_oa, b_oa = self._req(p, "POST", "/api/oauth", body={})
                self.assertEqual(st_oa, 200)
                flow_id = json.loads(b_oa)["flow_id"]

                st_add, b_add = self._req(
                    p, "POST", "/api/accounts", body={"flow_id": flow_id, "code": "alice"}
                )
                self.assertEqual(st_add, 201)
                email = json.loads(b_add)["email"]
                self.assertEqual(email, "alice@example.test")

                # Seed live facts so placement check/deploy succeeds
                _seed_account(app, email, balance=80.0)

                # Update threshold via URL-encoded email
                enc_email = quote(email, safe="")
                st_th, b_th = self._req(
                    p, "PUT", f"/api/accounts/{enc_email}/threshold",
                    body={"threshold": 15.0, "action": "remind"},
                )
                self.assertEqual(st_th, 200)
                self.assertEqual(json.loads(b_th)["threshold"], 15.0)

                # 同时运行台数上限: a number, back to 不限 (null); 0 is refused
                cap_path = f"/api/accounts/{enc_email}/max-machines"
                for cap in (2, None):
                    st_cap, b_cap = self._req(p, "PUT", cap_path, body={"max_machines": cap})
                    self.assertEqual((st_cap, json.loads(b_cap)["max_machines"]), (200, cap))
                    self.assertEqual(app.accounts.get_config(email).max_machines, cap)
                st_bad, b_bad = self._req(p, "PUT", cap_path, body={"max_machines": 0})
                self.assertEqual((st_bad, ErrorResponse.model_validate_json(b_bad).error.code), (400, "invalid_request"))

                # Check, create (201), update (200) preset
                draft = {
                    "name": "日常对话",
                    "idle_minutes": 30,
                    "machines": [{"account": email, "gpu": "G4", "models": ["qwen3-8b-fp8"]}],
                }
                st_chk, b_chk = self._req(p, "POST", "/api/presets/check", body=draft)
                self.assertEqual(st_chk, 200)
                self.assertTrue(json.loads(b_chk)["ok"])

                st_cr, b_cr = self._req(p, "POST", "/api/presets", body=draft)
                self.assertEqual(st_cr, 201)
                pid = json.loads(b_cr)["id"]

                draft["name"] = "日常对话改"
                st_up, _ = self._req(p, "PUT", f"/api/presets/{pid}", body=draft)
                self.assertEqual(st_up, 200)

                # Deploy (202), state validates cleanly, log (200), stop machine & preset (202)
                st_dep, b_dep = self._req(p, "POST", f"/api/presets/{pid}/deploy", body={})
                self.assertEqual(st_dep, 202)
                mid = json.loads(b_dep)["machine_ids"][0]

                st_state, b_state = self._req(p, "GET", "/api/state")
                self.assertEqual(st_state, 200)
                state = StateView.model_validate_json(b_state)
                self.assertEqual(len(state.presets), 1)
                self.assertEqual(len(state.machines), 1)
                self.assertEqual(state.gateway.lan_url, f"http://{LAN_IP}:{app.config.gateway_port}")
                self.assertEqual((state.local_comfy.enabled, state.local_comfy.status, state.local_comfy.models), (False, "disabled", []))

                st_log, b_log = self._req(p, "GET", f"/api/machines/{mid}/log?after=0")
                self.assertEqual(st_log, 200)
                self.assertIn("lines", json.loads(b_log))

                # B-3: once endpoint is assigned, GET /api/machines/{mid}/log pulls VM agent + engine logs on demand!
                assigned_log = _mk_assign("m-s-logpull", "G4")
                app.deploy.apply_allocation_result(
                    mid, AllocationResult(ok=True, assignment=assigned_log, assignments_after=(assigned_log,))
                )
                app.ssh._runner._handler = lambda call: CommandResult(
                    returncode=0,
                    stdout=json.dumps(
                        {"text": "[agent] hello from vm\n", "next": 22}
                        if "agent.log" in call.argv[-1]
                        else {"text": "vllm startup line\n", "next": 18}
                    ),
                )
                st_log2, b_log2 = self._req(p, "GET", f"/api/machines/{mid}/log?after=0")
                self.assertEqual(st_log2, 200)
                log_lines = json.loads(b_log2)["lines"]
                self.assertTrue(any(l["src"] == "agent" and "hello from vm" in l["text"] for l in log_lines))
                self.assertTrue(any(l["src"] == "engine" and "vllm startup line" in l["text"] for l in log_lines))
                # SSH failure (RC 255) during log pull must still return 200 (never 500)!
                app.ssh._runner._handler = lambda _call: CommandResult(returncode=255, stderr="master dead")
                st_log3, _ = self._req(p, "GET", f"/api/machines/{mid}/log?after=0")
                self.assertEqual(st_log3, 200)

                st_sm, _ = self._req(p, "POST", f"/api/machines/{mid}/stop", body={})
                self.assertEqual(st_sm, 202)
                st_sp, _ = self._req(p, "POST", f"/api/presets/{pid}/stop", body={})
                self.assertEqual(st_sp, 202)

                # Delete preset & account (204)
                st_dp, _ = self._req(p, "DELETE", f"/api/presets/{pid}")
                self.assertEqual(st_dp, 204)
                st_da, _ = self._req(p, "DELETE", f"/api/accounts/{enc_email}")
                self.assertEqual(st_da, 204)

                # Gateway key get + regenerate, catalog reload
                st_k1, b_k1 = self._req(p, "GET", "/api/gateway/key")
                st_k2, b_k2 = self._req(p, "POST", "/api/gateway/key", body={})
                self.assertEqual(st_k1, 200)
                self.assertEqual(st_k2, 200)
                self.assertNotEqual(json.loads(b_k1)["key"], json.loads(b_k2)["key"])

                st_cat, b_cat = self._req(p, "POST", "/api/catalog/reload", body={})
                self.assertEqual(st_cat, 200)
                self.assertIsNone(json.loads(b_cat)["error"])
            finally:
                srv.stop()

    def test_deploy_clear_ended_and_preset_check_routes_mounted(self) -> None:
        """ST-2 route-mount check: POST /api/deploy, DELETE /api/machines/ended, extended /api/presets/check."""
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            _seed_account(app, "a1@example.test", balance=100.0, eligible=("G4", "A100", "L4", "T4"))
            _seed_account(app, "a2@example.test", balance=100.0, eligible=("G4", "A100", "L4", "T4"))
            pid = app.presets.create(
                PresetDraft.model_validate(
                    {
                        "name": "双机预设",
                        "idle_minutes": 30,
                        "machines": [
                            {"account": "a1@example.test", "gpu": "G4", "models": ["qwen3.8-27b-uc-1m"]},
                            {"account": "a2@example.test", "gpu": "G4", "models": ["qwen3-8b-fp8"]},
                        ],
                    }
                )
            )
            srv.start()
            try:
                p = srv.bound_port
                # 1. Missing source_preset_id -> 404 on BOTH /api/presets/check and /api/deploy.
                dual_body = {
                    "name": "双机预设",
                    "idle_minutes": 30,
                    "machines": [
                        {"account": "a1@example.test", "gpu": "G4", "models": ["qwen3.8-27b-uc-1m"]},
                        {"account": "a2@example.test", "gpu": "G4", "models": ["qwen3-8b-fp8"]},
                    ],
                }
                st_c404, b_c404 = self._req(
                    p, "POST", "/api/presets/check", body={**dual_body, "source_preset_id": "p-nope"}
                )
                self.assertEqual(st_c404, 404)
                self.assertEqual(ErrorResponse.model_validate_json(b_c404).error.code, "not_found")

                st_d404, b_d404 = self._req(
                    p, "POST", "/api/deploy", body={"draft": dual_body, "source_preset_id": "p-nope"}
                )
                self.assertEqual(st_d404, 404)
                self.assertEqual(ErrorResponse.model_validate_json(b_d404).error.code, "not_found")

                # 2. Deploy dual preset via POST /api/deploy -> 202 with preset_id bound.
                st_d1, b_d1 = self._req(
                    p,
                    "POST",
                    "/api/deploy",
                    body={"draft": dual_body, "source_preset_id": pid, "update_preset": False},
                )
                self.assertEqual(st_d1, 202)
                d1 = json.loads(b_d1)
                self.assertEqual(d1["preset_id"], pid)
                self.assertEqual(len(d1["machine_ids"]), 2)

                # 3. Anti-fake-green (B-1): when ALL machines are active (starts==[]), the unmodified check answers
                #    as its deploy would: 409 preset_busy (a name being served no longer refuses anything).
                st_all, b_all = self._req(
                    p,
                    "POST",
                    "/api/presets/check",
                    body={**dual_body, "source_preset_id": pid, "update_preset": False},
                )
                err_all = ErrorResponse.model_validate_json(b_all).error
                self.assertEqual((st_all, err_all.code, err_all.message), (409, "preset_busy", "预设「双机预设」所有机器都在运行中"))

                # 4. Partial state (machine 1 alloc_failed) -> unmodified /api/presets/check returns ok=True!
                m_fail = d1["machine_ids"][1]
                app.deploy.apply_allocation_result(m_fail, AllocationResult(ok=False, error="412"))
                st_part, b_part = self._req(
                    p,
                    "POST",
                    "/api/presets/check",
                    body={**dual_body, "source_preset_id": pid, "update_preset": False},
                )
                self.assertEqual(st_part, 200)
                self.assertTrue(json.loads(b_part)["ok"])

                # 5. Tweaked one-shot deploy via POST /api/deploy -> 202 with preset_id=None.
                adhoc_body = {
                    "name": "临时生图",
                    "idle_minutes": 60,
                    "machines": [
                        {"account": "a2@example.test", "gpu": "G4", "models": ["qwen-image-2.1-uc"]}
                    ],
                }
                st_ad, b_ad = self._req(
                    p,
                    "POST",
                    "/api/deploy",
                    body={"draft": adhoc_body, "source_preset_id": pid, "update_preset": False},
                )
                self.assertEqual(st_ad, 202)
                ad = json.loads(b_ad)
                self.assertIsNone(ad["preset_id"])
                self.assertEqual(len(ad["machine_ids"]), 1)

                # 6. DELETE /api/machines/ended without Content-Type: application/json -> 415.
                st_415, b_415 = self._req(
                    p, "DELETE", "/api/machines/ended", json_header=False, headers={"Content-Type": "text/plain"}
                )
                self.assertEqual(st_415, 415)
                self.assertEqual(
                    ErrorResponse.model_validate_json(b_415).error.code, "unsupported_media_type"
                )

                # 7. DELETE /api/machines/ended clears alloc_failed (1) while keeping 2 active machines.
                st_clr, b_clr = self._req(p, "DELETE", "/api/machines/ended", body={})
                self.assertEqual(st_clr, 200)
                self.assertEqual(json.loads(b_clr), {"cleared": 1})

                st_clr2, b_clr2 = self._req(p, "DELETE", "/api/machines/ended", body={})
                self.assertEqual(st_clr2, 200)
                self.assertEqual(json.loads(b_clr2), {"cleared": 0})

                # 8. StateView validates cleanly with ad-hoc preset_id=None and remaining active machines.
                st_s, b_s = self._req(p, "GET", "/api/state")
                self.assertEqual(st_s, 200)
                sv = StateView.model_validate_json(b_s)
                self.assertEqual(len(sv.machines), 2)
                self.assertTrue(any(m.preset_id is None for m in sv.machines))
            finally:
                srv.stop()

    def test_error_code_mapping_and_deploy_refused_details(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            _seed_account(app, "a1@example.test", balance=100.0, eligible=("T4",))
            pid_bad = app.presets.create(
                app.presets.list_presets()[0].to_draft()
                if False
                else __import__("manager.contract", fromlist=["PresetDraft"]).PresetDraft.model_validate(
                    {
                        "name": "超显存预设",
                        "idle_minutes": 30,
                        "machines": [
                            {
                                "account": "a1@example.test",
                                "gpu": "G4",
                                "models": ["qwen3.8-27b-uc-1m"],
                            }
                        ],
                    }
                )
            )
            srv.start()
            try:
                p = srv.bound_port
                # 404 not_found
                st404, b404 = self._req(p, "GET", "/api/machines/no-such/log")
                self.assertEqual(st404, 404)
                self.assertEqual(ErrorResponse.model_validate_json(b404).error.code, "not_found")

                # 409 deploy_refused with FitView details
                st_ref, b_ref = self._req(p, "POST", f"/api/presets/{pid_bad}/deploy", body={})
                self.assertEqual(st_ref, 409)
                err_ref = ErrorResponse.model_validate_json(b_ref).error
                self.assertEqual(err_ref.code, "deploy_refused")
                self.assertIsNotNone(err_ref.details)
                self.assertFalse(err_ref.details["ok"])

                # 410 auth_flow_expired
                st410, b410 = self._req(
                    p, "POST", "/api/accounts", body={"flow_id": "missing-flow", "code": "abc"}
                )
                self.assertEqual(st410, 410)
                self.assertEqual(
                    ErrorResponse.model_validate_json(b410).error.code, "auth_flow_expired"
                )

                # Busy preset -> 409 preset_busy & delete account -> 409 owns_machines
                _seed_account(app, "a1@example.test", balance=100.0, eligible=("G4",))
                st_dep, _ = self._req(p, "POST", f"/api/presets/{pid_bad}/deploy", body={})
                self.assertEqual(st_dep, 202)
                st_busy, b_busy = self._req(p, "DELETE", f"/api/presets/{pid_bad}")
                self.assertEqual(st_busy, 409)
                self.assertEqual(ErrorResponse.model_validate_json(b_busy).error.code, "preset_busy")

                st_owns, b_owns = self._req(
                    p, "DELETE", f"/api/accounts/{quote('a1@example.test', safe='')}"
                )
                self.assertEqual(st_owns, 409)
                self.assertEqual(ErrorResponse.model_validate_json(b_owns).error.code, "owns_machines")
            finally:
                srv.stop()

    def test_unmanaged_release_sync_200_and_immediate_state_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            server_list = [_mk_assign("m-s-orphan1", "G4")]
            unassigned: list[str] = []

            def _unassign(_cred: Path, ep: str) -> None:
                unassigned.append(ep)
                server_list[:] = [a for a in server_list if a.endpoint != ep]

            app, srv, _ = _build_app(
                Path(td),
                unassign_fn=_unassign,
                list_fn=lambda _c: list(server_list),
            )
            _seed_account(app, "a1@example.test", assignments=list(server_list))
            srv.start()
            try:
                p = srv.bound_port
                # Before release: unmanaged shows 1 machine + todo item.
                _, b_before = self._req(p, "GET", "/api/state")
                st_before = StateView.model_validate_json(b_before)
                self.assertEqual(len(st_before.unmanaged), 1)
                self.assertTrue(any(t.kind == TodoKind.unmanaged for t in st_before.todo))

                # Sync release -> 200 {released: true}
                st_rel, b_rel = self._req(
                    p, "POST", "/api/unmanaged/release",
                    body={"account": "a1@example.test", "endpoint": "m-s-orphan1"},
                )
                self.assertEqual(st_rel, 200)
                self.assertEqual(json.loads(b_rel), {"released": True})
                self.assertEqual(unassigned, ["m-s-orphan1"])

                # Immediately refreshed in StateView without waiting for monitor!
                _, b_after = self._req(p, "GET", "/api/state")
                st_after = StateView.model_validate_json(b_after)
                self.assertEqual(st_after.unmanaged, [])
                self.assertFalse(any(t.kind == TodoKind.unmanaged for t in st_after.todo))
            finally:
                srv.stop()

    def test_unmanaged_release_upstream_failures_return_502(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mode = ["unassign_err"]
            orphan = _mk_assign("m-s-orphan2", "G4")

            def _unassign(_cred: Path, _ep: str) -> None:
                if mode[0] == "unassign_err":
                    raise RuntimeError("google 500 boom")

            def _list(_cred: Path) -> list[ServerAssignment]:
                if mode[0] == "list_err":
                    raise RuntimeError("list timeout")
                return [orphan]  # still present!

            app, srv, _ = _build_app(Path(td), unassign_fn=_unassign, list_fn=_list)
            _seed_account(app, "a1@example.test", assignments=[orphan])
            srv.start()
            try:
                p = srv.bound_port
                for m, expected_substr in [
                    ("unassign_err", "google 500 boom"),
                    ("list_err", "list timeout"),
                    ("still_present", "仍在服务器列表中"),
                ]:
                    mode[0] = m
                    st, raw = self._req(
                        p, "POST", "/api/unmanaged/release",
                        body={"account": "a1@example.test", "endpoint": "m-s-orphan2"},
                    )
                    self.assertEqual(st, 502)
                    err = ErrorResponse.model_validate_json(raw).error
                    self.assertEqual(err.code, "upstream")
                    self.assertIn(expected_substr, err.message)
            finally:
                srv.stop()

    def test_unmanaged_release_refusals_404_and_409(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            _seed_account(app, "a1@example.test", assignments=[])
            _seed_account(app, "expired@example.test", auth=AuthStatus.reauth_required)
            pid = app.presets.create(
                PresetDraft.model_validate(
                    {
                        "name": "测试",
                        "idle_minutes": 30,
                        "machines": [
                            {"account": "a1@example.test", "gpu": "G4", "models": ["qwen3-8b-fp8"]}
                        ],
                    }
                )
            )
            mid = app.deploy.start_preset(pid)[0]
            managed = _mk_assign("m-s-managed", "G4")
            app.deploy.apply_allocation_result(
                mid,
                AllocationResult(ok=True, assignment=managed, assignments_after=(managed,)),
            )

            srv.start()
            try:
                p = srv.bound_port
                # Unknown account -> 404
                st1, b1 = self._req(
                    p, "POST", "/api/unmanaged/release",
                    body={"account": "ghost@example.test", "endpoint": "m-s-x"},
                )
                self.assertEqual(st1, 404)
                self.assertEqual(ErrorResponse.model_validate_json(b1).error.code, "not_found")

                # Endpoint not in unmanaged list -> 404
                st2, b2 = self._req(
                    p, "POST", "/api/unmanaged/release",
                    body={"account": "a1@example.test", "endpoint": "m-s-unknown"},
                )
                self.assertEqual(st2, 404)
                self.assertEqual(ErrorResponse.model_validate_json(b2).error.code, "not_found")

                # Managed endpoint -> 409 not_unmanaged
                st3, b3 = self._req(
                    p, "POST", "/api/unmanaged/release",
                    body={"account": "a1@example.test", "endpoint": "m-s-managed"},
                )
                self.assertEqual(st3, 409)
                self.assertEqual(ErrorResponse.model_validate_json(b3).error.code, "not_unmanaged")

                # Auth expired -> 409 reauth_required
                st4, b4 = self._req(
                    p, "POST", "/api/unmanaged/release",
                    body={"account": "expired@example.test", "endpoint": "m-s-any"},
                )
                self.assertEqual(st4, 409)
                self.assertEqual(ErrorResponse.model_validate_json(b4).error.code, "reauth_required")
            finally:
                srv.stop()

    # ---- taking over a machine started from the Colab web page ----

    WEB_A100 = _mk_assign("m-s-web-a100", "A100")
    WEB_CPU = _mk_assign("m-s-web-cpu", "NONE")
    def _web_vm(self, call: Any) -> CommandResult:
        """The web-started machine as the manager's SSH commands see it: the inspection, then a fresh VM."""
        if "/proc/meminfo" in call.argv[-1]:
            return CommandResult(stdout=probe_inspection_output())
        return fresh_vm_answer(call)

    def _takeover_app(self, td: str, **kw: Any) -> tuple[ManagerApp, ManagerServer, FakeRunner]:
        listed = [self.WEB_A100, self.WEB_CPU]
        app, srv, runner = _build_app(
            Path(td), list_fn=kw.pop("list_fn", lambda _c: list(listed)), runner=FakeRunner(handler=self._web_vm), **kw
        )
        _seed_account(app, "a1@example.test", assignments=list(listed))
        return app, srv, runner

    def _error(self, raw: bytes) -> tuple[str, str]:
        err = ErrorResponse.model_validate_json(raw).error
        return err.code, err.message

    def test_a_web_machine_is_offered_inspected_checked_and_taken_over(self) -> None:
        ref = {"account": "a1@example.test", "endpoint": "m-s-web-a100"}
        order = {**ref, "name": "网页 A100", "idle_minutes": 30, "models": ["qwen3.8-27b-uc-1m"]}
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = self._takeover_app(td)
            srv.start()
            try:
                p = srv.bound_port
                state = StateView.model_validate_json(self._req(p, "GET", "/api/state")[1])
                self.assertEqual(
                    [(u.endpoint, u.takeover.model_dump()) for u in state.unmanaged],
                    [("m-s-web-a100", {"allowed": True, "reason": None}),
                     ("m-s-web-cpu", {"allowed": False, "reason": "不是 NVIDIA GPU 机器，不能接管"})],
                )
                [todo] = [t for t in state.todo if t.kind == TodoKind.unmanaged]
                self.assertEqual(todo.message, "a***@example.test 有 2 台未受管理机器（A100、NONE），仍在计费；"
                                               "管理器不会自动释放它们（余额低于阈值时也不会），请接管或释放")

                st, raw = self._req(p, "POST", "/api/unmanaged/takeover/check", body=order)
                self.assertEqual((st, self._error(raw)[0]), (409, "inspection_required"))

                st, raw = self._req(p, "POST", "/api/unmanaged/inspect", body=ref)
                self.assertEqual(st, 200)
                view = InspectionView.model_validate_json(raw)
                self.assertEqual(
                    view.model_dump(exclude={"inspected_at", "expires_at"}),
                    {"account": "a1@example.test", "endpoint": "m-s-web-a100", "accelerator": "A100",
                     "gpu_name": "NVIDIA A100-SXM4-80GB", "gpu_count": 1, "vram_total_gib": 80.0, "vram_used_gib": 0.0,
                     "ram_total_gib": 167.0, "disk_total_gib": 235.62, "disk_free_gib": 230.04,
                     "agent_deployment_id": None, "leftovers": [], "refusal": None},
                )
                self.assertEqual(view.expires_at - view.inspected_at, 600.0)

                st, raw = self._req(p, "POST", "/api/unmanaged/takeover/check", body=order)
                self.assertEqual(st, 200)
                fit = FitView.model_validate_json(raw)
                self.assertTrue(fit.ok, fit.reasons)  # 65 GB on the measured 80 (the catalog's A100 has 40)

                st, raw = self._req(p, "POST", "/api/unmanaged/takeover", body=order)
                self.assertEqual(st, 200)
                taken = DeployResponse.model_validate_json(raw)
                self.assertEqual(taken.preset_id, None)
                [mid] = taken.machine_ids

                state = StateView.model_validate_json(self._req(p, "GET", "/api/state")[1])
                [machine] = state.machines
                self.assertEqual((machine.id, machine.phase, machine.preset_id), (mid, MachinePhase.deploying, None))
                self.assertEqual((machine.takeover.gpu_name, machine.takeover.vram_gib), ("NVIDIA A100-SXM4-80GB", 80.0))
                self.assertEqual([u.endpoint for u in state.unmanaged], ["m-s-web-cpu"])

                st, raw = self._req(p, "POST", "/api/unmanaged/takeover", body=order)
                self.assertEqual((st, self._error(raw)[0]), (409, "not_unmanaged"))
            finally:
                srv.stop()

    def test_switch_routes_answer_with_the_switch_rule_and_the_request_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            srv.start()
            try:
                p = srv.bound_port
                _seed_account(app, "a1@example.test")
                draft = {"name": "日常对话", "idle_minutes": 30,
                         "machines": [{"account": "a1@example.test", "gpu": "G4", "models": ["qwen3-8b-fp8"]}]}
                pid = json.loads(self._req(p, "POST", "/api/presets", body=draft)[1])["id"]
                mid = json.loads(self._req(p, "POST", f"/api/presets/{pid}/deploy", body={})[1])["machine_ids"][0]
                state = StateView.model_validate_json(self._req(p, "GET", "/api/state")[1])
                self.assertEqual(state.machines[0].switch.model_dump(), {"allowed": False, "reason": "部署中，完成后才能更换模型"})

                order = {"name": "生图", "idle_minutes": 15, "models": ["qwen-image-2.1-uc"]}
                for path in (f"/api/machines/{mid}/switch/check", f"/api/machines/{mid}/switch"):
                    with self.subTest(path):
                        st, raw = self._req(p, "POST", path, body=order)
                        self.assertEqual((st, *self._error(raw)), (409, "not_running", "部署中，完成后才能更换模型"))
                        st, raw = self._req(p, "POST", path.replace(mid, "ghost"), body=order)
                        self.assertEqual((st, self._error(raw)[0]), (404, "not_found"))
                        st, raw = self._req(p, "POST", path, body={**order, "models": []})
                        self.assertEqual((st, self._error(raw)[0]), (400, "invalid_request"))
                        st, raw = self._req(p, "POST", path, body=json.dumps(order).encode(), json_header=False,
                                            headers={"Content-Type": "text/plain"})
                        self.assertEqual((st, self._error(raw)[0]), (415, "unsupported_media_type"))
                        st, raw = self._req(p, "POST", path, body=order, headers={"Origin": "http://evil.example"})
                        self.assertEqual((st, self._error(raw)[0]), (403, "forbidden_origin"))

                # A failed switch's kept machine is a to-do until the user acts.
                with app.deploy._lock:
                    m = app.deploy._machines[mid]
                    m.phase = MachinePhase.failed
                    m.failure = {"message": "更换失败的原因", "deterministic": False, "auto_release_at": None}
                    m.switch = SwitchState(
                        from_deployment_id="dep-old", from_phase=MachinePhase.running, from_failed_switch=False,
                        from_models=(), to_models=(), deployment_id=m.deployment_id, plan={},
                        instances=tuple(m.instances), name="生图", idle_minutes=15, step="failed", started_at=0.0,
                    )
                state = StateView.model_validate_json(self._req(p, "GET", "/api/state")[1])
                failure = state.machines[0].failure
                self.assertEqual((failure.kind, failure.kept_billing), (FailureKind.switch, True))
                # what a retry starts from: the failed switch's own request
                self.assertEqual(state.machines[0].switch_defaults.model_dump(),
                                 {"name": "生图", "idle_minutes": 15, "models": ["qwen3-8b-fp8"]})
                self.assertIn(TodoView(kind=TodoKind.switch_failed, message="机器 1 更换模型失败：更换失败的原因",
                                       anchor=f"#m-{mid}"), state.todo)
                self.assertNotIn(TodoKind.deploy_failed, [t.kind for t in state.todo])
            finally:
                srv.stop()

    def test_takeover_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            expired = [False]

            def list_fn(_c: Path) -> list[ServerAssignment]:
                if expired[0]:
                    raise AuthExpiredError("刷新 Google 凭据失败：invalid_grant")
                return [self.WEB_A100, self.WEB_CPU]

            app, srv, _ = self._takeover_app(td, list_fn=list_fn)
            srv.start()
            try:
                p = srv.bound_port
                cases = [
                    ({"account": "ghost@example.test", "endpoint": "m-s-web-a100"}, 404, "not_found"),
                    ({"account": "a1@example.test", "endpoint": "m-s-web-cpu"}, 409, "not_offered"),
                    ({"account": "a1@example.test", "endpoint": "m-s-gone"}, 409, "not_unmanaged"),
                ]
                for body, status, code in cases:
                    with self.subTest(code=code):
                        st, raw = self._req(p, "POST", "/api/unmanaged/inspect", body=body)
                        self.assertEqual((st, self._error(raw)[0]), (status, code))
                expired[0] = True
                st, raw = self._req(p, "POST", "/api/unmanaged/inspect",
                                    body={"account": "a1@example.test", "endpoint": "m-s-web-a100"})
                self.assertEqual((st, self._error(raw)[0]), (409, "reauth_required"))
                self.assertEqual(app.accounts.get_facts("a1@example.test").auth, AuthStatus.reauth_required)
            finally:
                srv.stop()

    def test_a_machine_being_released_is_refused_to_a_take_over_and_a_second_release(self) -> None:
        ref = {"account": "a1@example.test", "endpoint": "m-s-web-a100"}
        order = {**ref, "name": "网页 A100", "idle_minutes": 30, "models": ["qwen3-8b-fp8"]}
        inside, release = threading.Event(), threading.Event()

        def unassign(_c: Path, _ep: str) -> None:
            inside.set()
            self.assertTrue(release.wait(timeout=10))

        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = self._takeover_app(td, unassign_fn=unassign)
            srv.start()
            try:
                p = srv.bound_port
                answers: list[int] = []
                releasing = threading.Thread(
                    target=lambda: answers.append(self._req(p, "POST", "/api/unmanaged/release", body=ref)[0])
                )
                releasing.start()
                self.assertTrue(inside.wait(timeout=10))
                for path, body in (("/api/unmanaged/takeover", order), ("/api/unmanaged/inspect", ref),
                                   ("/api/unmanaged/release", ref)):
                    with self.subTest(path=path):
                        st, raw = self._req(p, "POST", path, body=body)
                        self.assertEqual((st, self._error(raw)), (409, ("not_unmanaged", "这台机器正在释放：m-s-web-a100")))
                release.set()
                releasing.join(timeout=10)
                self.assertEqual(len(answers), 1)  # the release itself went on to its own answer
                self.assertFalse(app.deploy.is_being_released("a1@example.test", "m-s-web-a100"))
            finally:
                release.set()
                srv.stop()

    def test_startup_sweeps_what_an_interrupted_inspection_left(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, _srv, _ = self._takeover_app(td)
            ssh_dir = app.config.ssh_dir
            ssh_dir.mkdir(parents=True, exist_ok=True)
            (ssh_dir / "insp-0badf00d.sock").write_bytes(b"")
            sessions = app.config.account_sessions_path("a1@example.test")
            colab_lib.adopt_session(sessions, "cm-insp-0badf00d", self.WEB_A100)
            app.startup(start_gateway=False, start_monitor=False)
            try:
                self.assertEqual(list(ssh_dir.iterdir()), [])
                self.assertIsNone(colab_lib.get_local_session(sessions, "cm-insp-0badf00d"))
            finally:
                app.shutdown()

    def test_an_inspection_longer_than_the_socket_timeout_is_still_answered(self) -> None:
        ref = {"account": "a1@example.test", "endpoint": "m-s-web-a100"}
        with tempfile.TemporaryDirectory() as td:
            app, srv, runner = self._takeover_app(td)

            def slow_open(call: Any) -> CommandResult:
                if "-M" in call.argv:
                    time.sleep(1.0)  # the master's 37 s, scaled to the shortened timeout below
                return self._web_vm(call)

            runner._handler = slow_open
            srv._handler_cls.timeout = 0.3
            srv.start()
            try:
                st, raw = self._req(srv.bound_port, "POST", "/api/unmanaged/inspect", body=ref)
                self.assertEqual(st, 200)
                self.assertIsNone(InspectionView.model_validate_json(raw).refusal)
            finally:
                srv.stop()

    def test_gateway_test_not_running_409_and_midstream_drop_502_nb4(self) -> None:
        drop_midstream = [True]

        class _TestUpstream(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a):
                return

            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                chunk = b'data: {"choices":[{"delta":{"content":"\xe6\x8e\xa5\xe5\x8f\xa3\xe6\xad\xa3\xe5\xb8\xb8"}}]}\n\n'
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                if drop_midstream[0]:
                    # Emit partial frame then abruptly close without terminating chunk (NB-4).
                    self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk[:10])
                    self.wfile.flush()
                    self.close_connection = True
                    return
                self.wfile.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n0\r\n\r\n")
                self.wfile.flush()

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            app, srv, _ = _build_app(base, gateway_port=0)
            _seed_account(app, "a1@example.test")
            app.gateway.start()
            srv.start()
            up = None
            try:
                p = srv.bound_port
                # Model not running -> 409 not_running
                st409, b409 = self._req(
                    p, "POST", "/api/gateway/test", body={"served_name": "qwen3-8b"}
                )
                self.assertEqual(st409, 409)
                self.assertEqual(ErrorResponse.model_validate_json(b409).error.code, "not_running")

                # Start preset, apply allocation + ready probe via DeployManager single writer
                pid = app.presets.create(
                    PresetDraft.model_validate(
                        {
                            "name": "测试",
                            "idle_minutes": 30,
                            "machines": [
                                {"account": "a1@example.test", "gpu": "G4", "models": ["qwen3-8b-fp8"]}
                            ],
                        }
                    )
                )
                mid = app.deploy.start_preset(pid)[0]
                rec = app.deploy.get_record(mid)
                assigned = _mk_assign("m-s-testllm", "G4")
                app.deploy.apply_allocation_result(
                    mid,
                    AllocationResult(ok=True, assignment=assigned, assignments_after=(assigned,)),
                )
                app.deploy.observe_probe(
                    mid,
                    VmStatus(
                        deployment_id=rec.deployment_id,
                        updated_at=time.time(),
                        phase="ready",
                        steps=(),
                        instances=(
                            {
                                "entry_id": "qwen3-8b-fp8",
                                "port": 8001,
                                "state": "ready",
                                "error": None,
                                "busy": False,
                                "activity": None,
                                "view": None,
                            },
                        ),
                        resources=None,
                        idle=None,
                        error=None,
                        deterministic=False,
                        release_reason=None,
                        release_error=None,
                    ),
                )
                sock = app.config.forward_socket(mid, 0)
                sock.parent.mkdir(parents=True, exist_ok=True)
                up = start_unix_http_server(sock, _TestUpstream)

                # Mid-stream drop -> NB-4 converts IncompleteRead/OSError to ApiTestError -> 502 upstream (NOT 500!)
                drop_midstream[0] = True
                st502, b502 = self._req(
                    p, "POST", "/api/gateway/test", body={"served_name": "qwen3-8b"}
                )
                self.assertEqual(st502, 502)
                err502 = ErrorResponse.model_validate_json(b502).error
                self.assertEqual(err502.code, "upstream")
                self.assertIn("流式读取中断", err502.message)

                # Healthy streaming response -> 200 LlmTestResult
                drop_midstream[0] = False
                st200, b200 = self._req(
                    p, "POST", "/api/gateway/test", body={"served_name": "qwen3-8b"}
                )
                self.assertEqual(st200, 200)
                res = LlmTestResult.model_validate_json(b200)
                self.assertEqual(res.reply, "接口正常")
            finally:
                srv.stop()
                app.gateway.stop()
                if up is not None:
                    up.close()

    def test_catalog_edit_routes_and_their_status_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            srv.start()
            try:
                p = srv.bound_port
                st, raw = self._req(p, "GET", "/api/catalog/options")
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(raw)["runtimes"][0]["name"], "comfyui-cu130")
                st, raw = self._req(p, "GET", "/api/catalog/models/qwen3-8b-fp8")
                self.assertEqual(st, 200)
                detail = json.loads(raw)
                self.assertEqual(set(detail), {"id", "draft", "files", "convert", "locked_file_indexes"})
                st, _ = self._req(p, "GET", "/api/catalog/models/no-such-model")
                self.assertEqual(st, 404)

                st, raw = self._req(p, "POST", "/api/catalog/check", body={"draft": "not an object"})
                self.assertEqual((st, json.loads(raw)["error"]["code"]), (400, "invalid_request"))
                st, raw = self._req(p, "POST", "/api/catalog/check", body={"draft": {}, "editing_id": None})
                check = json.loads(raw)
                self.assertEqual(st, 200)  # an empty draft is reasons, not a 400
                self.assertFalse(check["ok"])
                self.assertEqual(check["fingerprint"], app.catalog_store.fingerprint)
                st, raw = self._req(p, "POST", "/api/catalog/check", body={"draft": detail["draft"], "editing_id": "qwen3-8b-fp8"})
                self.assertTrue(json.loads(raw)["ok"])

                fp = check["fingerprint"]
                st, raw = self._req(p, "PUT", "/api/catalog/models/qwen3-8b-fp8", body={"draft": detail["draft"], "fingerprint": fp})
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(raw)["fingerprint"], fp)  # unchanged entry: unchanged file
                st, raw = self._req(p, "POST", "/api/catalog/models", body={"draft": {"id": "x"}, "fingerprint": fp})
                err = json.loads(raw)["error"]
                self.assertEqual((st, err["code"]), (422, "catalog_invalid"))
                self.assertTrue(err["details"]["reasons"])
                st, raw = self._req(p, "DELETE", "/api/catalog/models/qwen3-8b-fp8", body={"fingerprint": "0" * 64})
                self.assertEqual((st, json.loads(raw)["error"]["code"]), (409, "catalog_changed"))
                st, raw = self._req(p, "DELETE", "/api/catalog/models/qwen3-8b-fp8", body={"fingerprint": fp})
                self.assertEqual(st, 200)
                self.assertNotIn("qwen3-8b-fp8", [m["id"] for m in json.loads(raw)["models"]])
            finally:
                srv.stop()

    def test_generate_routes_streams_and_their_header_rules(self) -> None:
        seen: list[tuple[str, str, dict[str, str], bytes]] = []
        router_info = {"input": NODE_CLASS_MAPPINGS["QwenImageRouter"].INPUT_TYPES()}

        class _Instance(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a: Any) -> None:
                return

            def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                seen.append(("GET", self.path, dict(self.headers), b""))
                if self.path == "/object_info/QwenImageRouter":
                    self._send(200, json.dumps({"QwenImageRouter": router_info}).encode())
                elif self.path.startswith("/api/jobs"):
                    jobs = [{"id": "j1", "status": "completed", "preview_output": {"filename": "a b.png", "subfolder": "", "type": "output"}}]
                    self._send(200, json.dumps({"jobs": jobs}).encode())
                elif self.path.startswith("/view?"):
                    self._send(200, b"PNGDATA", "image/png")
                elif self.path.startswith("/ws?"):
                    self.send_response(101)
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.end_headers()
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    self._send(404, b"{}")

            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                seen.append(("POST", self.path, dict(self.headers), body))
                if self.path == "/prompt":
                    self._send(200, json.dumps({"prompt_id": "p-1", "number": 3}).encode())
                elif self.path == "/upload/image":
                    self._send(200, json.dumps({"name": "x.png", "subfolder": "", "type": "input"}).encode())
                else:
                    self._send(404, b"{}")

        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            fake = start_unix_http_server(Path(td) / "inst.sock", _Instance)
            mid = _running_image_instance(app, fake.sock_path)
            srv.start()
            try:
                p = srv.bound_port
                base = f"/api/generate/{mid}/qwen-image-2.1-uc"
                origin = {"Origin": f"http://127.0.0.1:{p}"}
                state = StateView.model_validate_json(self._req(p, "GET", "/api/state")[1])
                inst = state.machines[0].instances[0]
                self.assertTrue(inst.generate.allowed)
                self.assertEqual(state.machines[0].label, "机器 1 · G4 · a***")
                self.assertTrue(inst.comfy_ui.allowed)
                lp = inst.comfy_ui.port
                st, raw = self._req(lp, "GET", "/object_info/QwenImageRouter", host=f"localhost:{lp}")
                self.assertEqual((st, list(json.loads(raw))), (200, ["QwenImageRouter"]))  # the native interface, at root

                st, raw = self._req(p, "GET", base + "/schema")
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(raw)["entry_class"], "QwenImageRouter")
                params = {x["name"]: ([] if x["type"] == "media" else x["default"]) for x in json.loads(raw)["params"]}
                st, raw = self._req(p, "POST", base + "/jobs", body={"client_id": "tab-1", "params": params})
                self.assertEqual((st, json.loads(raw)), (200, {"prompt_id": "p-1", "number": 3}))
                st, _ = self._req(p, "POST", base + "/jobs", body={"client_id": "bad id!", "params": params})
                self.assertEqual(st, 400)
                st, raw = self._req(p, "GET", base + "/jobs")
                self.assertEqual(json.loads(raw)["jobs"][0]["media"]["url"], f"{base}/media?filename=a+b.png&subfolder=&type=output")

                # Upload: streams the multipart body unchanged; Origin required.
                body = b"--B\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\n\r\nPNG\r\n--B--\r\n"
                mp = {"Content-Type": "multipart/form-data; boundary=B"}
                st, _ = self._req(p, "POST", base + "/upload", body=body, headers=mp, json_header=False)
                self.assertEqual(st, 403)
                st, raw = self._req(p, "POST", base + "/upload", body=body, headers={**mp, **origin}, json_header=False)
                self.assertEqual((st, json.loads(raw)["name"]), (200, "x.png"))
                upload = [x for x in seen if x[1] == "/upload/image"][-1]
                self.assertEqual(upload[3], body)
                self.assertEqual((upload[2]["Host"], upload[2]["Origin"]), (f"127.0.0.1:{p}", origin["Origin"]))

                # Media: cross-site refused; same-origin and non-browser requests stream through.
                st, _ = self._req(p, "GET", base + "/media?filename=a.png&type=output", headers={"Sec-Fetch-Site": "cross-site"})
                self.assertEqual(st, 403)
                st, raw = self._req(p, "GET", base + "/media?filename=a.png&type=output", headers={"Sec-Fetch-Site": "same-origin"})
                self.assertEqual((st, raw), (200, b"PNGDATA"))
                self.assertEqual([x[1] for x in seen if x[1].startswith("/view")][-1], "/view?filename=a.png&type=output")

                # Event stream: needs the Origin; the handshake reaches the instance with the stream id.
                st, _ = self._req(p, "GET", base + "/ws?clientId=tab-1", headers={"Upgrade": "websocket", "Connection": "Upgrade"})
                self.assertEqual(st, 403)
                with socket.create_connection(("127.0.0.1", p), timeout=5) as raw_sock:
                    raw_sock.sendall(
                        (
                            f"GET {base}/ws?clientId=tab-1 HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nOrigin: http://127.0.0.1:{p}\r\n"
                            "Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                            "Sec-WebSocket-Version: 13\r\n\r\n"
                        ).encode()
                    )
                    self.assertTrue(raw_sock.recv(4096).startswith(b"HTTP/1.1 101"))
                self.assertIn("/ws?clientId=tab-1", [x[1] for x in seen])

                # Not offered: 409 with the reason; unknown instance: 404.
                with app.deploy._lock:
                    app.deploy._machines[mid].workflow_sha256 = None
                st, raw = self._req(p, "GET", base + "/schema")
                self.assertEqual((st, json.loads(raw)["error"]["message"]), (409, "由旧版本部署，重新部署后可用"))
                st, _ = self._req(p, "GET", f"/api/generate/{mid}/nope/schema")
                self.assertEqual(st, 404)
            finally:
                srv.stop()
                app.listeners.stop()
                fake.server.shutdown()
                fake.server.server_close()

    def test_the_local_comfyui_is_set_up_and_generated_on_through_the_same_endpoints(self) -> None:
        pc, instance, seen = LocalPc(USER_PC_FILES), FakeInstance(), []
        qwen_graph = {"router": {"class_type": "QwenImageRouter", "inputs": {"prompt": "旧的", "images": "", "ref_mode": "edit", "mask": "", "aspect_ratio": "16:9", "upscale_4k": False, "enhance": False, "steps": 0, "seed": -1}}}
        instance.add(
            {"id": "job-1", "status": "completed", "priority": 1, "preview_output": {"filename": "t2i_00001_.png", "subfolder": "QwenImage", "type": "output"}},
            prompt=qwen_graph, extra_data={"colab_page": True, "colab_source": "job-0"},
            outputs={"router": {"qwen_image_route": [{"mode": "t2i", "seed": 7, "width": 2720, "height": 1536}]}},
        )
        instance.add({"id": "job-2", "status": "completed", "priority": 1}, prompt=qwen_graph, extra_data={}, outputs={})
        comfy = start_tcp_http_server(comfy_handler(pc, instance, seen))
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            srv.start()
            try:
                p = srv.bound_port
                page = {"Origin": f"http://127.0.0.1:{p}"}
                base = "/api/generate/local/qwen-image-2.1-uc"
                settings = {"enabled": True, "url": comfy.upstream.url, "weights": USER_PC_CHOICES}

                # Settings: off until saved; a test stores nothing; a save looks at the ComfyUI before it answers.
                st, raw = self._req(p, "GET", "/api/local-comfy")
                self.assertEqual((st, json.loads(raw)["status"]), (200, "disabled"))
                st, raw = self._req(p, "POST", "/api/local-comfy/test", body={"url": comfy.upstream.url})
                self.assertEqual((st, json.loads(raw)), (200, {"ok": True, "reason": None, "gpu": "NVIDIA GeForce RTX 3090", "vram_gib": 24.0}))
                self.assertFalse(app.config.local_comfy_path.exists())
                st, raw = self._req(p, "PUT", "/api/local-comfy", body=settings)
                view = json.loads(raw)
                self.assertEqual((st, view["status"], view["url"], view["gpu"]), (200, "connected", comfy.upstream.url, "NVIDIA GeForce RTX 3090"))
                self.assertEqual([(m["entry_id"], m["generate"]["allowed"]) for m in view["models"]], [("qwen-image-2.1-uc", True), ("minimax-h3", False)])
                self.assertEqual(json.loads(app.config.local_comfy_path.read_text(encoding="utf-8"))["weights"], USER_PC_CHOICES)
                state = StateView.model_validate_json(self._req(p, "GET", "/api/state")[1])
                self.assertEqual(state.local_comfy.model_dump(mode="json"), view)  # the state carries the same view
                st, raw = self._req(p, "PUT", "/api/local-comfy", body={**settings, "url": "http://8.8.8.8:8188"})
                self.assertEqual((st, json.loads(raw)["error"]["code"]), (400, "invalid_request"))
                st, _ = self._req(p, "PUT", "/api/local-comfy", body={"enabled": "yes", "url": comfy.upstream.url})
                self.assertEqual(st, 400)  # enabled is a boolean, and nothing else

                # The endpoints of a model on the local ComfyUI.
                st, raw = self._req(p, "GET", base + "/schema")
                schema = json.loads(raw)
                self.assertEqual((st, schema["entry_class"], schema["max_upload_bytes"]), (200, "QwenImageRouter", None))
                params = {x["name"]: ([] if x["type"] == "media" else x["default"]) for x in schema["params"]}
                st, raw = self._req(p, "POST", base + "/preview", body={"params": {**params, "images": ["a.png"], "mask": ["m.png"]}, "media_sizes": {"images": [[1664, 1248]]}})
                self.assertEqual((st, json.loads(raw)["summary"]), (200, "局部重绘 · 画面 2368×1760 跟随图1"))
                st, raw = self._req(p, "POST", base + "/preview", body={"params": {**params, "images": ["a.png"], "ref_mode": "reference", "mask": ["m.png"]}})
                self.assertEqual((st, json.loads(raw)["mode"], json.loads(raw)["ignored"]), (200, "reference", ["mask"]))  # dropped, not refused
                st, raw = self._req(p, "POST", base + "/preview", body={"params": {**params, "images": ["a.png"], "mask": ["m.png", "n.png"]}})
                self.assertEqual((st, json.loads(raw)["error"]["code"]), (400, "invalid_request"))
                st, raw = self._req(p, "POST", base + "/jobs", body={"client_id": "tab-1", "params": {**params, "enhance": True}})
                self.assertEqual(st, 400)  # the enhancer files are not on this PC
                self.assertIn("本机缺少权重", json.loads(raw)["error"]["message"])
                st, raw = self._req(p, "POST", base + "/jobs", body={"client_id": "tab-1", "params": params, "source_id": "job-1"})
                self.assertEqual((st, json.loads(raw)), (200, {"prompt_id": "p-9", "number": 4}))
                graph, client_id, extra = instance.submitted[-1]
                self.assertEqual((client_id, extra), ("tab-1", {"colab_page": True, "colab_source": "job-1"}))
                self.assertEqual(graph["unet"]["inputs"]["unet_name"], "qwen-image-2.1-UC-int8_convrot.safetensors")  # the user's file, in the graph the ComfyUI got
                st, _ = self._req(p, "POST", base + "/jobs", body={"client_id": "tab-1", "params": params, "source_id": "has space"})
                self.assertEqual(st, 400)

                st, raw = self._req(p, "GET", base + "/jobs")
                self.assertEqual([(j["id"], j["mode"], j["source_id"]) for j in json.loads(raw)["jobs"]], [("job-1", "t2i", "job-0"), ("job-2", "t2i", None)])
                st, raw = self._req(p, "GET", base + "/jobs/job-1")
                detail = json.loads(raw)
                self.assertEqual((st, detail["seed"], detail["submitter"], detail["reusable"]["allowed"], detail["output"]["spec"]), (200, 7, "page", True, "QwenImage/t2i_00001_.png [output]"))
                st, raw = self._req(p, "GET", base + "/jobs/nope")
                self.assertEqual((st, json.loads(raw)["error"]["code"]), (404, "not_found"))
                st, raw = self._req(p, "POST", base + "/jobs/job-1/cancel", body={})
                self.assertEqual((st, json.loads(raw)), (200, {"cancelled": True}))
                st, raw = self._req(p, "POST", base + "/jobs/delete", body={"ids": ["job-2"]})
                self.assertEqual((st, json.loads(raw), instance.deleted), (200, {"deleted": 1, "files_deleted": 0, "records_only": False, "reason": None}, ["job-2"]))
                self.assertEqual([x[3] for x in seen if x[1] == "/colab/history/delete"], [b'{"ids": ["job-2"]}'])  # through the ComfyUI's route
                for bad in ({"ids": []}, {"ids": ["bad id"]}, {"ids": ["a"] * 201}, {}):
                    st, raw = self._req(p, "POST", base + "/jobs/delete", body=bad)
                    self.assertEqual((st, json.loads(raw)["error"]["code"]), (400, "invalid_request"), bad)
                instance.files_route = False  # a local ComfyUI not restarted since its colab_routers got the routes
                st, raw = self._req(p, "POST", base + "/jobs/clear", body={})
                self.assertEqual((st, json.loads(raw)["records_only"], instance.calls[-2:]), (200, True, ["clear_with_outputs", "clear_history"]))
                st, raw = self._req(p, "GET", "/api/generate/local/qwen3-8b-fp8/schema")
                self.assertEqual((st, json.loads(raw)["error"]["code"]), (404, "not_found"))

                # The project's runtime is not set up here: a start or a stop is refused with why; freeing the memory
                # reaches the ComfyUI at the address.
                for action in ("start", "stop"):
                    st, raw = self._req(p, "POST", f"/api/local-comfy/{action}", body={})
                    self.assertEqual((st, json.loads(raw)["error"]["message"]), (409, "本机运行时未安装：先运行 python3 scripts/local_comfy.py setup"))
                st, raw = self._req(p, "POST", "/api/local-comfy/free", body={})
                self.assertEqual((st, raw), (204, b""))
                self.assertEqual([x[3] for x in seen if x[1] == "/free"], [b'{"unload_models": true, "free_memory": true}'])

                # Upload, media, and the event stream reach the ComfyUI with the page's own Host and Origin.
                body = b"--B\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.png\"\r\n\r\nPNG\r\n--B--\r\n"
                mp = {"Content-Type": "multipart/form-data; boundary=B"}
                st, _ = self._req(p, "POST", base + "/upload", body=body, headers=mp, json_header=False)
                self.assertEqual(st, 403)  # a page request: Origin is required
                st, raw = self._req(p, "POST", base + "/upload", body=body, headers={**mp, **page}, json_header=False)
                self.assertEqual((st, json.loads(raw)["name"]), (200, "x.png"))
                upload = [x for x in seen if x[1] == "/upload/image"][-1]
                self.assertEqual((upload[3], upload[2]["Host"], upload[2]["Origin"]), (body, f"127.0.0.1:{p}", page["Origin"]))
                st, raw = self._req(p, "GET", base + "/media?filename=t2i_00001_.png&subfolder=QwenImage&type=output", headers={"Sec-Fetch-Site": "same-origin"})
                self.assertEqual((st, raw), (200, b"PNGDATA"))
                self.assertEqual([x[1] for x in seen if x[1].startswith("/view")][-1], "/view?filename=t2i_00001_.png&subfolder=QwenImage&type=output")
                with socket.create_connection(("127.0.0.1", p), timeout=5) as raw_sock:
                    raw_sock.sendall(
                        (
                            f"GET {base}/ws?clientId=tab-1 HTTP/1.1\r\nHost: 127.0.0.1:{p}\r\nOrigin: http://127.0.0.1:{p}\r\n"
                            "Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                            "Sec-WebSocket-Version: 13\r\n\r\n"
                        ).encode()
                    )
                    self.assertTrue(raw_sock.recv(4096).startswith(b"HTTP/1.1 101"))

                # The write routes keep the request rule: a page from another origin is refused, a matching one
                # (or no Origin at all) is served, and a body that is not JSON is refused before anything is read.
                foreign = {"Origin": "http://evil.example"}
                for method, path, body in (
                    ("PUT", "/api/local-comfy", settings),
                    ("POST", "/api/local-comfy/test", {"url": comfy.upstream.url}),
                    ("POST", base + "/preview", {"params": params}),
                    ("POST", base + "/jobs", {"client_id": "tab-1", "params": params}),
                    ("POST", base + "/jobs/job-1/cancel", {}),
                    ("POST", base + "/jobs/delete", {"ids": ["job-1"]}),
                    ("POST", base + "/jobs/clear", {}),
                ):
                    with self.subTest(route=f"{method} {path}"):
                        st, raw = self._req(p, method, path, body=body, headers=foreign)
                        self.assertEqual((st, json.loads(raw)["error"]["code"]), (403, "forbidden_origin"))
                        st, _ = self._req(p, method, path, body=body, headers=page)
                        self.assertEqual(st, 200)
                for action in ("start", "stop", "free"):
                    st, raw = self._req(p, "POST", f"/api/local-comfy/{action}", body={}, headers=foreign)
                    self.assertEqual((st, json.loads(raw)["error"]["code"]), (403, "forbidden_origin"), action)
                st, raw = self._req(p, "POST", base + "/jobs/clear", body=b"{}", json_header=False, headers={"Content-Type": "text/plain"})
                self.assertEqual((st, json.loads(raw)["error"]["code"]), (415, "unsupported_media_type"))
            finally:
                srv.stop()
                app.local_comfy.stop()
                comfy.close()

    def test_update_idle_and_catalog_reload_error_todo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            runner = FakeRunner(handler=fresh_vm_answer)  # the guarded idle write is done
            app, srv, _ = _build_app(base, runner=runner)
            _seed_account(app, "a1@example.test")
            from manager.contract import PresetDraft
            pid = app.presets.create(
                PresetDraft.model_validate(
                    {
                        "name": "测试",
                        "idle_minutes": 30,
                        "machines": [
                            {"account": "a1@example.test", "gpu": "G4", "models": ["qwen3-8b-fp8"]}
                        ],
                    }
                )
            )
            mid = app.deploy.start_preset(pid)[0]
            assigned = _mk_assign("m-s-idle1", "G4")
            app.deploy.apply_allocation_result(
                mid,
                AllocationResult(ok=True, assignment=assigned, assignments_after=(assigned,)),
            )
            srv.start()
            try:
                p = srv.bound_port
                # Idle update succeeds (200)
                st200, _ = self._req(p, "PUT", f"/api/machines/{mid}/idle", body={"idle_minutes": 60})
                self.assertEqual(st200, 200)
                self.assertEqual(app.deploy.get_record(mid).idle_minutes, 60)

                # Corrupt models.json & reload -> keeps last valid models + adds catalog_error todo
                app.config.catalog_path.write_text("{corrupt", encoding="utf-8")
                st_cat, b_cat = self._req(p, "POST", "/api/catalog/reload", body={})
                self.assertEqual(st_cat, 200)
                cat_json = json.loads(b_cat)
                self.assertIsNotNone(cat_json["error"])
                self.assertGreater(len(cat_json["models"]), 0)

                _, b_state = self._req(p, "GET", "/api/state")
                state = StateView.model_validate_json(b_state)
                self.assertTrue(any(t.kind == TodoKind.catalog_error for t in state.todo))
            finally:
                srv.stop()

    def test_cli_entry_key_single_instance_and_port_in_use_exit_1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg = _make_config(base, manager_port=0, gateway_port=0)

            # 1. `python -m manager key` prints current key and exits 0.
            out_key = io.StringIO()
            rc_key = cli_main.main(["key"], config=cfg, stdout=out_key, install_signals=False)
            self.assertEqual(rc_key, 0)
            self.assertTrue(out_key.getvalue().strip().startswith("sk-colab-"))

            # 2. `--print-url` starts once, writes pid file, blocks duplicate instance cleanly.
            stop_ev = threading.Event()
            out_srv = io.StringIO()
            err_srv = io.StringIO()
            started = threading.Event()

            def _app_factory(c: Config) -> ManagerApp:
                app, _, _ = _build_app(base / "run1", gateway_port=0)
                return app

            def _srv_factory(a: ManagerApp) -> ManagerServer:
                srv = ManagerServer(a, port=0)
                orig_start = srv.start

                def _wrapped_start() -> None:
                    orig_start()
                    started.set()

                srv.start = _wrapped_start  # type: ignore[method-assign]
                return srv

            t = threading.Thread(
                target=cli_main.main,
                args=(["--print-url"],),
                kwargs={
                    "config": cfg,
                    "app_factory": _app_factory,
                    "server_factory": _srv_factory,
                    "stop_event": stop_ev,
                    "stdout": out_srv,
                    "stderr": err_srv,
                    "install_signals": False,
                },
                daemon=True,
            )
            t.start()
            self.assertTrue(started.wait(timeout=3.0), "manager server did not start")
            self.assertTrue(cfg.pid_path.is_file())
            self.assertEqual(int(cfg.pid_path.read_text().strip()), os.getpid())

            # Second invocation sees flock held -> returns 0 immediately without starting a second server.
            out_dup = io.StringIO()
            called_second = []
            dup_stop = threading.Event()
            dup_stop.set()
            rc_dup = cli_main.main(
                ["--print-url"],
                config=cfg,
                app_factory=lambda _c: (called_second.append(1), _app_factory(_c))[1],
                stop_event=dup_stop,
                stdout=out_dup,
                install_signals=False,
            )
            self.assertEqual(rc_dup, 0)
            self.assertEqual(called_second, [])
            self.assertIn("http://127.0.0.1:", out_dup.getvalue())

            stop_ev.set()
            t.join(timeout=3.0)
            self.assertIn("http://127.0.0.1:", out_srv.getvalue())

            # 3. Port in use on manager port -> exits 1 and prints port holder to stderr.
            blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            blocker.bind(("127.0.0.1", 0))
            blocker.listen(1)
            busy_port = blocker.getsockname()[1]
            try:
                cfg_busy = _make_config(base / "busy", manager_port=busy_port, gateway_port=0)
                err_busy = io.StringIO()
                rc_busy = cli_main.main(
                    [],
                    config=cfg_busy,
                    app_factory=lambda _c: _build_app(base / "busy_app", gateway_port=0)[0],
                    server_factory=lambda a: ManagerServer(
                        a,
                        port=busy_port,
                        port_holder_fn=lambda p, **_kw: PortHolder(
                            pid=4321, cmdline="python old.py", description="pid 4321 python old.py"
                        ),
                    ),
                    stderr=err_busy,
                    install_signals=False,
                )
                self.assertEqual(rc_busy, 1)
                self.assertIn("pid 4321 python old.py", err_busy.getvalue())
            finally:
                blocker.close()

    def test_phase2_gateway_test_image_dispatch_cleanup_finally_and_nb4_public_imports(self) -> None:
        from manager.apitest import ApiTestError
        from manager.contract import (
            ImageTestResult,
            InstanceState,
            MachinePhase,
            PresetDraft,
            PresetMachineDraft,
        )
        from manager.gateway import ThreadingHTTPServer
        from manager.oauth import fetch_user_email

        self.assertTrue(callable(fetch_user_email))
        self.assertTrue(issubclass(ThreadingHTTPServer, http.server.HTTPServer))

        cleanup_calls: list[tuple[str, str, str]] = []
        fail_mode = [False]

        def _fake_test_image(**kwargs: Any) -> ImageTestResult:
            self.assertEqual(kwargs["served_name"], "qwen-image-2.1")
            self.assertTrue(str(kwargs["prefix"]).startswith("consolesmoke_"))
            if fail_mode[0]:
                raise ApiTestError("simulated comfy failure")
            return ImageTestResult(kind="image", width=64, height=48, elapsed_s=0.42)

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            app = _build_app(base, gateway_port=0)[0]
            app._test_image_fn = _fake_test_image
            app.deploy.cleanup_smoke_outputs = (
                lambda mid, sn, pref: cleanup_calls.append((mid, sn, pref))
            )
            email = "a1@example.test"
            _seed_account(app, email, balance=80.0)
            pid = app.presets.create(
                PresetDraft(
                    name="生图",
                    idle_minutes=30,
                    machines=[
                        PresetMachineDraft(account=email, gpu="G4", models=["qwen-image-2.1-uc"])
                    ],
                )
            )
            mid = app.deploy.start_preset(pid)[0]
            with app.deploy._lock:
                rec = app.deploy._machines[mid]
                rec.phase = MachinePhase.running
                rec.instances[0].state = InstanceState.ready
                rec.instances[0].forward_ready = True
                rec.instances[0].sock_path = str(base / "img.sock")
                app.deploy._persist_locked()
                app.deploy._republish_routes()

            srv = ManagerServer(app, port=0)
            srv.start()
            try:
                p = srv.bound_port
                # 1. Happy path -> 200 ImageTestResult + cleanup called.
                st1, b1 = self._req(
                    p, "POST", "/api/gateway/test", body={"served_name": "qwen-image-2.1"}
                )
                self.assertEqual(st1, 200, b1)
                self.assertEqual(
                    json.loads(b1),
                    {"kind": "image", "width": 64, "height": 48, "elapsed_s": 0.42},
                )
                self.assertEqual(len(cleanup_calls), 1)
                self.assertEqual(cleanup_calls[0][:2], (mid, "qwen-image-2.1"))
                self.assertTrue(cleanup_calls[0][2].startswith("consolesmoke_"))

                # 2. Failure path -> 502 upstream + cleanup STILL called in finally!
                fail_mode[0] = True
                st2, b2 = self._req(
                    p, "POST", "/api/gateway/test", body={"served_name": "qwen-image-2.1"}
                )
                self.assertEqual(st2, 502)
                self.assertEqual(json.loads(b2)["error"]["code"], "upstream")
                self.assertEqual(len(cleanup_calls), 2)
            finally:
                srv.stop()

    def test_phase3_gateway_test_video_dispatch_and_cleanup_finally(self) -> None:
        from manager.apitest import ApiTestError
        from manager.contract import (
            InstanceState,
            MachinePhase,
            PresetDraft,
            PresetMachineDraft,
            VideoTestResult,
        )

        cleanup_calls: list[tuple[str, str, str]] = []
        fail_mode = [False]

        def _fake_test_video(**kwargs: Any) -> VideoTestResult:
            self.assertEqual(kwargs["served_name"], "minimax-h3")
            self.assertTrue(str(kwargs["prefix"]).startswith("consolesmoke_"))
            if fail_mode[0]:
                raise ApiTestError("simulated video comfy failure")
            return VideoTestResult(
                kind="video", width=64, height=48, bytes_size=2048, elapsed_s=0.65
            )

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            app = _build_app(base, gateway_port=0)[0]
            app._test_video_fn = _fake_test_video
            app.deploy.cleanup_smoke_outputs = (
                lambda mid, sn, pref: cleanup_calls.append((mid, sn, pref))
            )
            email = "a1@example.test"
            _seed_account(app, email, balance=100.0)
            pid = app.presets.create(
                PresetDraft(
                    name="视频",
                    idle_minutes=30,
                    machines=[
                        PresetMachineDraft(account=email, gpu="G4", models=["minimax-h3"])
                    ],
                )
            )
            mid = app.deploy.start_preset(pid)[0]
            with app.deploy._lock:
                rec = app.deploy._machines[mid]
                rec.phase = MachinePhase.running
                rec.instances[0].state = InstanceState.ready
                rec.instances[0].forward_ready = True
                rec.instances[0].sock_path = str(base / "vid.sock")
                app.deploy._persist_locked()
                app.deploy._republish_routes()

            srv = ManagerServer(app, port=0)
            srv.start()
            try:
                p = srv.bound_port
                st1, b1 = self._req(
                    p, "POST", "/api/gateway/test", body={"served_name": "minimax-h3"}
                )
                self.assertEqual(st1, 200, b1)
                self.assertEqual(
                    json.loads(b1),
                    {
                        "kind": "video",
                        "width": 64,
                        "height": 48,
                        "bytes_size": 2048,
                        "elapsed_s": 0.65,
                    },
                )
                self.assertEqual(len(cleanup_calls), 1)
                self.assertEqual(cleanup_calls[0][:2], (mid, "minimax-h3"))
                self.assertTrue(cleanup_calls[0][2].startswith("consolesmoke_"))

                fail_mode[0] = True
                st2, b2 = self._req(
                    p, "POST", "/api/gateway/test", body={"served_name": "minimax-h3"}
                )
                self.assertEqual(st2, 502)
                self.assertEqual(json.loads(b2)["error"]["code"], "upstream")
                self.assertEqual(len(cleanup_calls), 2)
            finally:
                srv.stop()

    def _page_access(self, port: int, body: Any, *, host: str | None = None, json_header: bool = True) -> tuple[int, Any]:
        st, raw = self._req(port, "PUT", "/api/page-access", body=body, host=host, json_header=json_header)
        return st, json.loads(raw)

    def test_page_access_route_and_its_one_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            srv.start()
            try:
                p = srv.bound_port
                self.assertEqual(self._page_access(p, {"lan_enabled": True}), (200, {"lan_enabled": True, "lan_url": f"http://{LAN_IP}:{p}"}))
                state = StateView.model_validate_json(self._req(p, "GET", "/api/state")[1])
                ping = json.loads(self._req(p, "GET", "/api/ping")[1])
                self.assertEqual(state.page_access.model_dump(), {"lan_enabled": True, "lan_url": f"http://{LAN_IP}:{p}"})
                self.assertEqual(ping["lan_url"], state.page_access.lan_url)
                for bad in ({"lan_enabled": "true"}, {"lan_enabled": 1}, {"lan_enabled": True, "x": 1}, {}):
                    st, doc = self._page_access(p, bad)
                    self.assertEqual((st, doc["error"]["code"]), (400, "invalid_request"), bad)
                st, doc = self._page_access(p, {"lan_enabled": False}, json_header=False)
                self.assertEqual((st, doc["error"]["code"]), (415, "unsupported_media_type"))
                self.assertEqual(self._page_access(p, {"lan_enabled": False}), (200, {"lan_enabled": False, "lan_url": None}))
                self.assertIsNone(json.loads(self._req(p, "GET", "/api/ping")[1])["lan_url"])
            finally:
                srv.stop()

    def test_switching_off_from_a_lan_client_answers_it_then_closes_every_lan_connection(self) -> None:
        ip = private_ip()
        upstream_eof = threading.Event()

        class _Instance(http.server.BaseHTTPRequestHandler):
            """The native interface's and the 生成 stream's other end: holds a WebSocket open until EOF."""

            protocol_version = "HTTP/1.1"

            def log_message(self, *_a: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path.startswith("/ws?"):
                    self.send_response(101)
                    self.send_header("Upgrade", "websocket")
                    self.send_header("Connection", "Upgrade")
                    self.end_headers()
                    while self.connection.recv(4096):
                        pass
                    upstream_eof.set()
                    self.close_connection = True
                    return
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            fake = start_unix_http_server(Path(td) / "inst.sock", _Instance)
            self.addCleanup(fake.close)
            mid = _running_image_instance(app, fake.sock_path)
            self.addCleanup(app.listeners.stop)
            srv.start()
            self.addCleanup(srv.stop)
            p = srv.bound_port
            lp = StateView.model_validate_json(self._req(p, "GET", "/api/state")[1]).machines[0].instances[0].comfy_ui.port
            assert lp is not None
            self.assertEqual(self._page_access(p, {"lan_enabled": True})[0], 200)

            def lan(port: int) -> RawClient:
                c = RawClient(ip, port)
                self.addCleanup(c.close)
                return c

            page = lan(p)
            self.assertEqual(page.get("/api/ping")[0], 200)  # type: ignore[index]
            stream = lan(p)
            ws = f"/api/generate/{mid}/qwen-image-2.1-uc/ws?clientId=tab-lan"
            self.assertEqual(stream.get(ws, headers=f"{WS_HEADERS}Origin: http://{stream.host}\r\n"), (101, b""))
            native = lan(lp)
            self.assertEqual(native.get("/"), (200, b"ok"))
            caller = lan(p)
            answer = caller.request(
                "PUT", "/api/page-access", headers="Content-Type: application/json\r\n", body=b'{"lan_enabled": false}'
            )
            assert answer is not None
            self.assertEqual((answer[0], json.loads(answer[1])), (200, {"lan_enabled": False, "lan_url": None}))
            self.assertTrue(caller.ended_by_server())
            self.assertTrue(page.ended_by_server())
            self.assertTrue(stream.ended_by_server())
            self.assertTrue(upstream_eof.wait(5), "the 生成 stream's bridge kept the instance side open")
            self.assertTrue(native.ended_by_server())
            self.assertIsNone(lan(p).get("/api/ping"))
            self.assertIsNone(lan(lp).get("/"))
            self.assertEqual(self._req(p, "GET", "/api/ping")[0], 200)  # loopback as before

    def test_a_setting_that_cannot_be_saved(self) -> None:
        ip = private_ip()
        with tempfile.TemporaryDirectory() as td:
            app, srv, _ = _build_app(Path(td))
            srv.start()
            self.addCleanup(srv.stop)
            p = srv.bound_port
            self.assertEqual(self._page_access(p, {"lan_enabled": True})[0], 200)
            page = RawClient(ip, p)
            self.addCleanup(page.close)
            self.assertEqual(page.get("/api/ping")[0], 200)  # type: ignore[index]
            with mock.patch.object(app.store, "update", side_effect=OSError(28, "No space left on device")):
                st, doc = self._page_access(p, {"lan_enabled": False})
                self.assertEqual((st, doc["error"]["code"]), (500, "internal"))
                self.assertIn("设置未能保存，当前生效：关闭（仅本次运行有效，管理器重启后会恢复为开启）", doc["error"]["message"])
                self.assertTrue(page.ended_by_server())  # off took effect although it was not saved
                st, doc = self._page_access(p, {"lan_enabled": True})
                self.assertEqual((st, doc["error"]["code"]), (500, "internal"))
                self.assertIn("当前生效：关闭。原因：", doc["error"]["message"])
            state = StateView.model_validate_json(self._req(p, "GET", "/api/state")[1])
            self.assertFalse(state.page_access.lan_enabled)
            self.assertIsNone(RawClient(ip, p).get("/api/ping"))

    def test_cli_entry_refuses_a_stored_setting_that_is_not_true_or_false(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            app = _build_app(base / "app")[0]
            app.config.state_path.parent.mkdir(parents=True, exist_ok=True)
            app.config.state_path.write_text(json.dumps({"lan_access": "yes"}), encoding="utf-8")
            err = io.StringIO()
            rc = cli_main.main(
                [],
                config=_make_config(base / "cli"),
                app_factory=lambda _c: app,
                server_factory=lambda a: ManagerServer(a, port=0),
                stderr=err,
                install_signals=False,
            )
            self.assertEqual(rc, 1)
            self.assertTrue(err.getvalue().startswith("启动失败："), err.getvalue())
            self.assertIn("lan_access", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())

    def test_cli_entry_names_a_machine_record_that_cannot_be_read(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            state = _make_config(base / "app").state_path
            state.parent.mkdir(parents=True, exist_ok=True)
            record = {"id": "m-unreadable", "allocating": {"attempt": 1, "next_retry_at": 5.0, "deadline_at": 9.0, "wait_reason": "rain"}}
            state.write_text(json.dumps({"machines": {"m-unreadable": record}}), encoding="utf-8")
            err = io.StringIO()
            rc = cli_main.main(
                [],
                config=_make_config(base / "cli"),
                app_factory=lambda _c: _build_app(base / "app")[0],  # reads the state file
                server_factory=lambda a: ManagerServer(a, port=0),
                stderr=err,
                install_signals=False,
            )
            self.assertEqual(rc, 1)
            self.assertTrue(err.getvalue().startswith("启动失败："), err.getvalue())
            self.assertIn(f"{state} 中的机器记录 m-unreadable 无法读取：", err.getvalue())
            self.assertNotIn("Traceback", err.getvalue())


if __name__ == "__main__":
    unittest.main()
