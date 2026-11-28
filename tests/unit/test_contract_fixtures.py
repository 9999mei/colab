"""Contract consistency of the UI fixtures (state, catalog editing, 生成) and agent.protocol, and the
fixture server's catalog / 生成 endpoints the page is checked against."""

from __future__ import annotations

import http.client
import json
import socket
import tempfile
import unittest
from pathlib import Path
from typing import Any

from agent import protocol
from agent.status import StatusStore
from manager import vm
from manager.contract import (
    ActionView,
    CatalogCheckView,
    CatalogModelDetailView,
    CatalogOptionsView,
    ERROR_STATUS,
    DeployResponse,
    ErrorResponse,
    FitView,
    InspectionView,
    GenerateCancelView,
    GenerateDeleteView,
    GenerateJobDetailView,
    GenerateJobsView,
    GeneratePreviewView,
    GenerateSubmitView,
    IdleView,
    InstanceState,
    LocalComfyTestView,
    MachineAlert,
    MachinePhase,
    PresetStatus,
    ResourcesView,
    StateView,
    StepState,
    TodoKind,
    WorkflowSchemaView,
)
from scripts.gate.ui_shots import _FixtureServer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "states"


FIXTURE_MODELS = {
    "options": CatalogOptionsView, "model_": CatalogModelDetailView, "check_": CatalogCheckView,
    "error_": ErrorResponse, "schema_": WorkflowSchemaView, "jobs_": GenerateJobsView, "submit": GenerateSubmitView,
    "job_": GenerateJobDetailView, "preview_": GeneratePreviewView, "cancel": GenerateCancelView, "local_test": LocalComfyTestView,
    "delete": GenerateDeleteView, "clear": GenerateDeleteView,
}


class TestContractFixtures(unittest.TestCase):
    def test_catalog_and_generate_fixtures_validate_against_the_contract(self) -> None:
        checked = 0
        for folder in ("catalog", "generate"):
            for path in sorted((PROJECT_ROOT / "tests" / "fixtures" / folder).glob("*.json")):
                model = next((m for prefix, m in FIXTURE_MODELS.items() if path.stem.startswith(prefix)), None)
                if model is None:
                    continue  # upload / ws_*: the instance's own shapes, passed through unchanged
                with self.subTest(fixture=f"{folder}/{path.name}"):
                    model.model_validate_json(path.read_text(encoding="utf-8"))
                    checked += 1
        self.assertGreaterEqual(checked, 40)

    def test_takeover_and_switch_fixtures_validate_against_the_contract_with_the_managers_status(self) -> None:
        folders = {
            "takeover": {"inspect_": InspectionView, "fit_": FitView, "taken": DeployResponse},
            "switch": {"switch_fit_": FitView},
        }
        stems = []
        for folder, models in folders.items():
            for path in sorted((PROJECT_ROOT / "tests" / "fixtures" / folder).glob("*.json")):
                doc = json.loads(path.read_text(encoding="utf-8"))
                stems.append(path.stem)
                with self.subTest(fixture=f"{folder}/{path.name}"):
                    if path.stem.startswith("error_"):
                        error = ErrorResponse.model_validate(doc["body"]).error
                        self.assertEqual(doc["status"], ERROR_STATUS[error.code])
                        continue
                    model = next(m for prefix, m in models.items() if path.stem.startswith(prefix))
                    model.model_validate(doc["body"])
                    self.assertEqual(doc["status"], 200)
        self.assertIn("inspect_ok", stems)
        self.assertIn("error_inspection_required", stems)
        self.assertIn("switch_fit_ok", stems)
        self.assertIn("error_switch_refused", stems)

    def test_fixture_server_catalog_and_generate_endpoints(self) -> None:
        states = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in STATES_DIR.glob("*.json")}
        srv = _FixtureServer(PROJECT_ROOT / "manager" / "web", states)  # the screenshot tool's own server
        srv.current_name = "gen_reasons"
        port = srv.start()

        def call(method: str, path: str, body: Any = None, headers: dict[str, str] | None = None) -> tuple[int, Any]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                raw = json.dumps(body).encode() if body is not None else None
                conn.request(method, path, body=raw, headers={"Content-Type": "application/json", **(headers or {})})
                resp = conn.getresponse()
                data = resp.read()
                return resp.status, json.loads(data) if data and "json" in (resp.getheader("Content-Type") or "") else data
            finally:
                conn.close()

        try:
            fp = states["gen_reasons"]["catalog"]["fingerprint"]
            self.assertEqual(call("GET", "/api/catalog/options")[0], 200)
            self.assertEqual(call("GET", "/api/catalog/models/minimax-h3")[0], 200)
            self.assertEqual(call("GET", "/api/catalog/models/nope")[0], 404)
            good = {"name": "x", "comfyui": {"files": [{"repo": "r", "path": "p", "folder": "vae"}]}}
            st, check = call("POST", "/api/catalog/check", {"draft": good, "editing_id": None})
            self.assertEqual((st, check["ok"], check["fingerprint"]), (200, True, fp))
            self.assertFalse(call("POST", "/api/catalog/check", {"draft": {"name": ""}})[1]["ok"])
            self.assertEqual(call("POST", "/api/catalog/models", {"draft": good, "fingerprint": "stale"})[0], 409)
            self.assertEqual(call("POST", "/api/catalog/models", {"draft": {}, "fingerprint": fp})[0], 422)
            self.assertEqual(call("POST", "/api/catalog/models", {"draft": good, "fingerprint": fp})[0], 201)
            self.assertEqual(call("PUT", "/api/catalog/models/qwen3-8b-fp8", {"draft": good, "fingerprint": fp})[1]["error"]["code"], "model_in_use")
            self.assertEqual(call("DELETE", "/api/catalog/models/minimax-h3", {"fingerprint": fp})[0], 200)

            st, err = call("GET", "/api/generate/p-img-m1/qwen-image-2.1-uc/schema")
            self.assertEqual((st, err["error"]["message"]), (409, "由旧版本部署，重新部署后可用"))
            srv.current_name = "gen_ready"
            base = "/api/generate/p-img-m1/qwen-image-2.1-uc"
            st, schema = call("GET", base + "/schema")
            self.assertEqual((st, schema["entry_class"]), (200, "QwenImageRouter"))
            self.assertEqual(call("POST", base + "/jobs", {"client_id": "t1", "params": {"steps": 120}})[0], 422)
            self.assertEqual(call("GET", base + "/jobs")[1]["jobs"][0]["id"], "job-4")
            self.assertEqual(call("POST", base + "/upload", None)[0], 403)
            st, png = call("GET", base + "/media?filename=a.png&type=output")
            self.assertTrue(png.startswith(b"\x89PNG"))

            with socket.create_connection(("127.0.0.1", port), timeout=5) as ws:
                ws.sendall(
                    (f"GET {base}/ws?clientId=t1 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: http://127.0.0.1:{port}\r\n"
                     "Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                     "Sec-WebSocket-Version: 13\r\n\r\n").encode()
                )
                head = b""
                while b"\r\n\r\n" not in head:
                    head += ws.recv(1)
                self.assertIn(b"Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", head)
                self.assertEqual(call("POST", base + "/jobs", {"client_id": "t1", "params": {"steps": 0}})[1]["prompt_id"], "6a1f0c2e-fixture")

                def own() -> dict[str, Any]:
                    return next(j for j in call("GET", base + "/jobs")[1]["jobs"] if j["id"] == "6a1f0c2e-fixture")

                self.assertEqual(own()["status"], "pending")  # listed right after the submit
                self.assertEqual(call("POST", "/__fixture/ws", {"client_id": "t1", "count": 2})[1], {"sent": 2})
                first = _read_ws_text(ws)
                self.assertEqual(json.loads(first)["type"], "status")
                self.assertEqual(json.loads(_read_ws_text(ws))["type"], "execution_start")
                self.assertEqual(own()["status"], "in_progress")
                self.assertEqual(call("POST", "/__fixture/ws", {"client_id": "t1", "count": None})[1], {"sent": 23})
                done = own()
                self.assertEqual(done["status"], "completed")
                self.assertTrue(done["media"]["url"].startswith(base + "/media?"))
                self.assertEqual(call("GET", "/api/generate/p-vid-m1/minimax-h3/jobs")[1]["jobs"][0]["id"], "job-4")  # per instance
        finally:
            srv.stop()

    def test_fixture_server_local_connection_and_the_new_generate_endpoints(self) -> None:
        states = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in STATES_DIR.glob("*.json")}
        srv = _FixtureServer(PROJECT_ROOT / "manager" / "web", states)
        port = srv.start()
        local = "/api/generate/local/qwen-image-2.1-uc"

        def call(method: str, path: str, body: Any = None) -> tuple[int, Any]:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                conn.request(method, path, body=json.dumps(body).encode() if body is not None else None, headers={"Content-Type": "application/json"})
                resp = conn.getresponse()
                data = resp.read()
                return resp.status, json.loads(data) if data and "json" in (resp.getheader("Content-Type") or "") else data
            finally:
                conn.close()

        def requires(schema: dict[str, Any]) -> dict[str, list[Any]]:
            return {p["name"]: [r["reason"] for r in p["requires"]] for p in schema["params"] if p["requires"]}

        try:
            srv.current_name = "local_ready"
            self.assertEqual(call("GET", "/api/local-comfy"), (200, states["local_ready"]["local_comfy"]))
            self.assertEqual(call("PUT", "/api/local-comfy", {"enabled": True, "url": "http://127.0.0.1:8188", "weights": {}}), (200, states["local_ready"]["local_comfy"]))
            for bad in ("http://8.8.8.8:8188", "https://nope", "http://172.32.0.1:8188"):
                st, err = call("PUT", "/api/local-comfy", {"enabled": True, "url": bad, "weights": {}})
                self.assertEqual((st, err["error"]["code"]), (400, "invalid_request"), bad)
            self.assertEqual(call("POST", "/api/local-comfy/test", {"url": "http://192.168.1.2:8188"})[1]["gpu"], "NVIDIA GeForce RTX 3090")
            self.assertEqual(call("POST", "/api/local-comfy/test", {"url": "http://example.com"})[0], 400)

            # the user's PC: the model is offered, its enhancer and 4K are not, and the schema says why
            st, schema = call("GET", local + "/schema")
            self.assertEqual(st, 200)
            self.assertEqual(sorted(k for k, v in requires(schema).items() if any(v)), ["enhance", "upscale_4k"])
            self.assertEqual(call("POST", local + "/jobs", {"client_id": "t2", "params": {"upscale_4k": True, "images": []}})[0], 400)
            self.assertEqual(call("POST", local + "/jobs", {"client_id": "t2", "params": {"enhance": True, "images": ["a.png"]}})[0], 400)
            self.assertEqual(call("POST", local + "/jobs", {"client_id": "t2", "params": {"upscale_4k": False, "images": []}})[1]["prompt_id"], "6a1f0c2e-fixture")
            self.assertEqual(call("GET", local + "/jobs")[1]["jobs"][0]["status"], "pending")  # the list follows the scripted run, as on an instance
            srv.api.reset()
            jobs = call("GET", local + "/jobs")[1]["jobs"]
            self.assertEqual([(j["status"], j["mode"]) for j in jobs[:4]], [("in_progress", None), ("pending", None), ("completed", "inpaint"), ("failed", "edit")])

            # previews, by what the params hold
            def preview(params: dict[str, Any], sizes: dict[str, Any] | None = None) -> tuple[int, Any]:
                return call("POST", local + "/preview", {"params": params, "media_sizes": sizes or {}})

            self.assertEqual(preview({"images": []})[1]["mode"], "t2i")
            self.assertEqual(preview({"images": ["a.png"]})[1]["width"], None)
            self.assertEqual(preview({"images": ["a.png"]}, {"images": [[1664, 1248]]})[1]["mode"], "edit")
            self.assertEqual(preview({"images": ["a.png"], "mask": ["m.png"]}, {"images": [[1664, 1248]]})[1]["mode"], "inpaint")
            self.assertEqual(preview({"images": ["a.png"], "ref_mode": "reference", "mask": ["m.png"]})[1]["ignored"], ["mask"])
            self.assertEqual(preview({"images": ["a.png"], "mask": ["m.png", "n.png"]})[0], 400)

            # records
            running, finished = "6a1f0c2e-0000-4000-8000-000000000010", "6a1f0c2e-0000-4000-8000-000000000012"
            st, detail = call("GET", f"{local}/jobs/{finished}")
            self.assertEqual((st, detail["job"]["mode"], detail["reusable"]["allowed"], detail["params"]["mask"][0]["spec"]), (200, "inpaint", True, "mask-6a1f0c2e.png"))
            self.assertEqual(call("GET", f"{local}/jobs/6a1f0c2e-0000-4000-8000-0000000000ff")[0], 404)
            self.assertEqual(call("GET", f"{local}/jobs/bad%20id")[0], 400)
            self.assertEqual(call("POST", f"{local}/jobs/{running}/cancel", {})[1], {"cancelled": True})
            self.assertEqual(call("POST", f"{local}/jobs/{finished}/cancel", {})[1], {"cancelled": False})
            # deleted with the files the records saved on the local ComfyUI; the records only on a cloud fixture instance
            self.assertEqual(call("POST", f"{local}/jobs/delete", {"ids": [finished]}), (200, {"deleted": 2, "files_deleted": 2, "records_only": False, "reason": None}))
            self.assertEqual(call("POST", f"{local}/jobs/delete", {"ids": []})[0], 400)
            self.assertEqual(call("POST", f"{local}/jobs/clear", {})[1]["deleted"], 6)  # the other finished ones, smoke test included
            st, view = call("POST", "/api/generate/p-img-m1/qwen-image-2.1-uc/jobs/clear", {})
            self.assertEqual((st, view["records_only"], view["deleted"]), (200, True, None))

            # every other state of the connection
            srv.current_name = "local_full"
            self.assertEqual(any(any(v) for v in requires(call("GET", local + "/schema")[1]).values()), False)  # nothing is missing
            srv.current_name = "local_missing"
            st, err = call("GET", local + "/schema")
            self.assertEqual((st, err["error"]["code"]), (409, "not_offered"))
            self.assertIn("VAE需要", err["error"]["message"])
            self.assertEqual(call("GET", local + "/jobs")[0], 200)  # its history can still be read
            srv.current_name = "local_unreachable"
            self.assertEqual(call("POST", "/api/local-comfy/test", {"url": "http://127.0.0.1:8188"})[1]["ok"], False)
            st, err = call("GET", local + "/jobs")
            self.assertEqual((st, err["error"]["code"]), (409, "not_offered"))
            self.assertIn("无法连接", err["error"]["message"])
            srv.current_name = "local_connecting"
            self.assertEqual(call("GET", local + "/schema")[0], 409)
            srv.current_name = "local_disabled"
            self.assertEqual(call("GET", local + "/schema")[1]["error"]["message"], "本机 ComfyUI 未启用")
            srv.current_name = "local_ready"
            self.assertEqual(call("GET", "/api/generate/local/nope/schema")[0], 404)
        finally:
            srv.stop()

    def test_all_ui_state_fixtures_validate_against_state_view_and_cover_contract_enums(
        self,
    ) -> None:
        fixture_files = sorted(STATES_DIR.glob("*.json"))
        self.assertGreaterEqual(len(fixture_files), 13)

        seen_phases: set[MachinePhase] = set()
        seen_alerts: set[MachineAlert] = set()
        seen_todos: set[TodoKind] = set()
        seen_preset_statuses: set[PresetStatus] = set()

        for path in fixture_files:
            view = StateView.model_validate_json(path.read_text(encoding="utf-8"))
            for m in view.machines:
                seen_phases.add(m.phase)
                if m.alert is not None:
                    seen_alerts.add(m.alert.kind)
            for t in view.todo:
                seen_todos.add(t.kind)
            for p in view.presets:
                seen_preset_statuses.add(p.status)

        self.assertEqual(seen_phases, set(MachinePhase))
        self.assertEqual(seen_alerts, set(MachineAlert))
        self.assertEqual(seen_todos, set(TodoKind))
        self.assertEqual(seen_preset_statuses, set(PresetStatus))

    def test_an_allocation_names_its_wait_reason_exactly_while_it_waits(self) -> None:
        from pydantic import ValidationError

        from manager.contract import AllocatingView, AllocationWaitReason

        AllocatingView(attempt=1, deadline_at=1.0)  # an attempt in flight
        AllocatingView(attempt=1, next_retry_at=2.0, deadline_at=9.0, wait_reason=AllocationWaitReason.network)
        for bad in ({"next_retry_at": 2.0}, {"wait_reason": AllocationWaitReason.no_capacity}):
            with self.subTest(bad), self.assertRaises(ValidationError):
                AllocatingView(attempt=1, deadline_at=9.0, **bad)

    def test_vm_protocol_keys_and_enums_align_with_contract(self) -> None:
        keys = vm.protocol_keys()
        self.assertEqual(keys["status"], protocol.STATUS_KEYS)
        self.assertEqual(keys["step"], protocol.STEP_KEYS)
        self.assertEqual(keys["instance"], protocol.INSTANCE_KEYS)
        self.assertEqual(keys["resources"], protocol.RESOURCES_KEYS)
        self.assertEqual(keys["idle"], protocol.IDLE_KEYS)

        # ResourcesView matches agent.protocol.RESOURCES_KEYS 1:1.
        self.assertEqual(set(ResourcesView.model_fields.keys()), set(protocol.RESOURCES_KEYS))
        # Idle protocol keys provide the inputs translated into IdleView by deploy.build_machine_views.
        self.assertTrue({"minutes", "idle_seconds"}.issubset(set(protocol.IDLE_KEYS)))
        self.assertTrue({"minutes", "idle_seconds"}.issubset(set(IdleView.model_fields.keys())))
        self.assertEqual(protocol.IDLE_KEYS, frozenset({"minutes", "idle_seconds", "kind", "since"}))

        # Step states and instance states reported by agent must be subsets of contract enums.
        self.assertTrue(set(protocol.STEP_STATES).issubset({s.value for s in StepState}))
        self.assertTrue(set(protocol.INSTANCE_STATES).issubset({s.value for s in InstanceState}))

        # End-to-end check: a real StatusStore document parses cleanly via vm.parse_status().
        with tempfile.TemporaryDirectory() as td:
            store = StatusStore(
                Path(td) / "status.json",
                deployment_id="dep-check",
                steps=[{"key": "install:vllm", "state": "done", "progress": None}],
                instances=[
                    {
                        "entry_id": "qwen3-8b-fp8",
                        "port": 8001,
                        "state": "ready",
                        "error": None,
                        "busy": False,
                        "activity": None,
                        "view": None,
                    }
                ],
                idle_minutes=30,
            )
            store.heartbeat(
                resources={
                    "vram_used_gib": 18.0,
                    "vram_total_gib": 96.0,
                    "ram_used_gib": 12.0,
                    "ram_total_gib": 64.0,
                    "disk_used_gib": 20.0,
                    "disk_total_gib": 235.0,
                    "at": 1_700_000_000.0,
                },
                idle={"minutes": 30, "idle_seconds": 10.0, "kind": "serving_idle", "since": 1_699_999_990.0},
            )
            parsed = vm.parse_status(json.dumps(store.snapshot()))
            self.assertEqual(parsed.deployment_id, "dep-check")
            ResourcesView.model_validate(parsed.resources)

    def test_image_test_result_union_and_instance_view_optional_fields(self) -> None:
        from pydantic import TypeAdapter, ValidationError
        from manager.contract import (
            ImageTestResult,
            InstanceView,
            LlmTestResult,
            ModelKind,
            TestResult,
            VideoTestResult,
        )

        adapter = TypeAdapter(TestResult)
        llm_res = adapter.validate_python(
            {"kind": "llm", "reply": "接口正常", "ttft_s": 0.5, "tok_per_s": 40.0}
        )
        self.assertIsInstance(llm_res, LlmTestResult)
        img_res = adapter.validate_python(
            {"kind": "image", "width": 64, "height": 48, "elapsed_s": 1.25}
        )
        self.assertIsInstance(img_res, ImageTestResult)
        self.assertEqual((img_res.width, img_res.height), (64, 48))

        vid_res = adapter.validate_python(
            {"kind": "video", "width": 64, "height": 48, "bytes_size": 2048, "elapsed_s": 0.9}
        )
        self.assertIsInstance(vid_res, VideoTestResult)
        self.assertEqual((vid_res.width, vid_res.height, vid_res.bytes_size), (64, 48, 2048))

        with self.assertRaises(ValidationError):
            adapter.validate_python({"kind": "image", "width": 0, "height": 48, "elapsed_s": 1.0})
        with self.assertRaises(ValidationError):
            adapter.validate_python(
                {"kind": "video", "width": 64, "height": 48, "bytes_size": 0, "elapsed_s": 1.0}
            )

        inst = InstanceView(
            entry_id="qwen-image-2.1-uc",
            name="Qwen Image",
            kind=ModelKind.image,
            served_name="qwen-image-2.1",
            state=InstanceState.ready,
            compute_backend="cuda",
            images_done=3,
        )
        dumped = inst.model_dump(mode="json")
        self.assertEqual(dumped["compute_backend"], "cuda")
        self.assertEqual(dumped["images_done"], 3)

    def test_uiv2_contract_models_and_resources_bounds(self) -> None:
        from pydantic import ValidationError
        from manager.contract import (
            ClearEndedResponse,
            DeployRequest,
            DeployResponse,
            MachineView,
            PresetCheckRequest,
            PresetDraft,
            PresetMachineDraft,
        )

        # ResourcesView validates legacy 7-key and new 9-key dicts and enforces bounds.
        base_res = {
            "vram_used_gib": 10.0,
            "vram_total_gib": 40.0,
            "ram_used_gib": 12.0,
            "ram_total_gib": 80.0,
            "disk_used_gib": 30.0,
            "disk_total_gib": 235.0,
            "at": 1_700_000_000.0,
        }
        r_leg = ResourcesView.model_validate(base_res)
        self.assertIsNone(r_leg.cpu_percent)
        self.assertIsNone(r_leg.cpu_cores)

        r_full = ResourcesView.model_validate({**base_res, "cpu_percent": 55.5, "cpu_cores": 12})
        self.assertEqual((r_full.cpu_percent, r_full.cpu_cores), (55.5, 12))

        for bad in ({"cpu_percent": -1.0}, {"cpu_percent": 100.1}, {"cpu_percent": float("nan")}, {"cpu_cores": 0}):
            with self.assertRaises(ValidationError):
                ResourcesView.model_validate({**base_res, **bad})

        # PresetCheckRequest.to_draft() returns a pure PresetDraft.
        chk = PresetCheckRequest(
            name="临时测试",
            idle_minutes=30,
            machines=[PresetMachineDraft(account="a@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
            source_preset_id="p-1",
            update_preset=False,
        )
        pure = chk.to_draft()
        self.assertIs(type(pure), PresetDraft)
        self.assertEqual(pure.name, "临时测试")

        dep_req = DeployRequest(draft=pure, source_preset_id="p-1", update_preset=True)
        self.assertTrue(dep_req.update_preset)
        self.assertEqual(DeployResponse(machine_ids=["m1"]).preset_id, None)
        self.assertEqual(ClearEndedResponse(cleared=2).cleared, 2)

        mv = MachineView(
            id="adhoc-m1-abcd",
            label="机器 1 · G4 · a***",
            preset_id=None,
            preset_name="临时测试",
            index=0,
            account="a@example.test",
            gpu="G4",
            session_name="cm-adhoc-m1-abcd1234",
            phase=MachinePhase.ended,
            ended_at=1_700_000_123.0,
            switch=ActionView(allowed=False, reason="机器已结束"),
        )
        self.assertIsNone(mv.preset_id)
        self.assertEqual(mv.ended_at, 1_700_000_123.0)



def _read_ws_text(sock: socket.socket) -> str:
    """One unmasked server text frame."""
    def read(n: int) -> bytes:
        out = b""
        while len(out) < n:
            out += sock.recv(n - len(out))
        return out

    _op, length = read(2)
    if length == 126:
        length = int.from_bytes(read(2), "big")
    elif length == 127:
        length = int.from_bytes(read(8), "big")
    return read(length).decode("utf-8")


if __name__ == "__main__":
    unittest.main()
