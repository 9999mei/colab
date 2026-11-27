"""Shared helpers for real Colab verification chains (R0-R3; NOT run by scripts/gate.py)."""

from __future__ import annotations

import copy
import json
import shutil
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, NoReturn

from manager import colab_lib, vm
from manager.accounts import AccountManager, mask_email
from manager.app import ManagerApp
from manager.catalog import CatalogStore
from manager.colab_lib import CcuSnapshot, ServerAssignment
from manager.config import Config
from manager.contract import AuthStatus, InstanceState, MachinePhase, PresetDraft, PresetMachineDraft
from manager.deploy import DeployManager
from manager.gateway import GatewayKeyStore, GatewayServer
from manager.monitor import Monitor
from manager.oauth import OAuthManager, write_credentials_atomic
from manager.presets import PresetManager
from manager.server import ManagerServer
from manager.ssh_link import CommandRunner, SshLink
from manager.store import JsonStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REAL_TMP_BASE = PROJECT_ROOT / ".pp" / "tmp" / "real-test"


@contextmanager
def isolated_real_dir(name: str) -> Iterator[Path]:
    """Create a fresh isolated directory under .pp/tmp/real-test/<name> and clean it up on exit."""
    REAL_TMP_BASE.mkdir(parents=True, exist_ok=True)
    # Keep path short so Unix forward sockets stay well under 100 bytes.
    run_dir = REAL_TMP_BASE / name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        yield run_dir
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def make_isolated_config(run_dir: Path, *, manager_port: int = 0, gateway_port: int = 0) -> Config:
    base = Config.from_env(project_root=PROJECT_ROOT)
    return Config(
        project_root=PROJECT_ROOT,
        catalog_path=PROJECT_ROOT / "models.json",
        config_dir=run_dir / "cfg",
        cache_dir=run_dir / "c",
        colab_bin=base.colab_bin,
        ssh_bin=base.ssh_bin,
        lsof_bin=base.lsof_bin,
        manager_port=manager_port,
        gateway_port=gateway_port,
    )


def run_only_catalog(run_dir: Path, edit: Callable[[dict[str, Any]], None], *, name: str) -> Path:
    """A copy of the repository's models.json for one run, inside its own directory, changed by `edit`.
    The run's Config points at it (catalog_path); the repository file is never written."""
    doc = copy.deepcopy(json.loads((PROJECT_ROOT / "models.json").read_text(encoding="utf-8")))
    edit(doc)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / name
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def seed_keyring_account(cfg: Config) -> tuple[str, Path]:
    """Export real keyring credentials into isolated cfg and return (email, cred_path)."""
    store = JsonStore(cfg.state_path)
    accounts = AccountManager(cfg, store, OAuthManager())
    email = accounts.import_keyring_once()
    if not email:
        raise RuntimeError("No real Colab keyring credentials available; run `colab` auth first.")
    return email, cfg.account_cred_path(email)


def _offline_colab(*_args: object, **_kwargs: object) -> NoReturn:
    raise RuntimeError("离线：这个测试不连接 Colab")


def build_real_app(
    cfg: Config,
    *,
    gateway_host: str = "127.0.0.1",
    spawn_workers: bool = False,
    async_stop: bool = False,
    notifications: list[tuple[str, str]] | None = None,
    offline: bool = False,
    account: Any = None,
    ssh_runner: CommandRunner | None = None,
    popen_fn: Callable[..., Any] | None = None,
) -> tuple[ManagerApp, ManagerServer]:
    """offline: no Colab, for zero-unit tests: every Colab call fails (the monitor skips the account), or,
    with `account`, is answered by that stand-in (tests/fixtures/fakes.py FakeColabAccount); the start
    self-check and the keyring import find nothing. ssh_runner: what runs the manager's SSH commands
    (SshLink's CommandRunner; a scripted one in zero-unit tests). popen_fn: what starts the processes the
    deployment starts (`colab exec`; a stand-in in zero-unit tests). The rest of the manager is real."""
    if offline:
        listing, unassign, ccu = (account.list_assignments, account.unassign, account.ccu_info) if account else (_offline_colab,) * 3
    colab = {"list_fn": listing, "unassign_fn": unassign} if offline else {}
    cat_store = CatalogStore(cfg.catalog_path, cfg.project_root)
    cat_store.reload()
    store = JsonStore(cfg.state_path)
    oauth = OAuthManager()
    accounts = AccountManager(cfg, store, oauth)
    presets = PresetManager(store)
    ssh = SshLink(ssh_runner)
    notifs = notifications if notifications is not None else []
    deploy = DeployManager(
        config=cfg,
        store=store,
        catalog_store=cat_store,
        accounts=accounts,
        presets=presets,
        ssh=ssh,
        on_notify=lambda t, b: notifs.append((t, b)),
        spawn_workers=spawn_workers,
        **colab,
        **({"popen_fn": popen_fn} if popen_fn is not None else {}),
    )
    key_store = GatewayKeyStore(cfg.gateway_key_path)
    gateway = GatewayServer(
        host=gateway_host,
        port=cfg.gateway_port,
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
        notify_fn=lambda t, b: notifs.append((t, b)),
        async_release=async_stop,
        **({"ccu_fn": ccu, "list_fn": listing} if offline else {}),
    )
    app = ManagerApp(
        config=cfg,
        catalog_store=cat_store,
        store=store,
        oauth=oauth,
        accounts=accounts,
        presets=presets,
        deploy=deploy,
        key_store=key_store,
        ssh=ssh,
        gateway=gateway,
        monitor=monitor,
        async_stop=async_stop,
        **({**colab, "self_check_fn": lambda: None, "export_keyring_fn": lambda: None} if offline else {}),
    )
    srv = ManagerServer(app, port=cfg.manager_port)
    return app, srv


def register_account(app: ManagerApp, account: str, assignments: list[ServerAssignment]) -> None:
    """An account added to the manager, with the facts the monitor's first fetches give it: authorized, 100
    units, G4 eligible, and `assignments` listed."""
    app.accounts._store.update(lambda d: d.setdefault("accounts", {}).__setitem__(account, {"threshold": 0.0, "action": "remind"}))
    app.accounts.record_facts(account, auth=AuthStatus.ok, assignments=list(assignments),
                              ccu=CcuSnapshot(100.0, 0.0, len(assignments), frozenset({"G4"}), frozenset()))


def persist_running_machine(
    app: ManagerApp, account: str, sockets: dict[str, Path], *, deployment_id: str | None = None, endpoint: str | None = None
) -> str:
    """A machine as a finished deployment leaves it, holding the models `sockets` names: running, each instance
    ready and forwarded to its socket, the bundled workflows' hashes recorded as the bootstrap records them,
    routes published (the app's listeners follow; before startup, startup publishes them again). The account's
    facts let the preset pass its check. `deployment_id` replaces the generated one when the instance's own
    folders were laid out for a given id (the ComfyUI identity check and self-test cleanup look there).
    `endpoint` gives it the session a real machine has: the manager then reaches its VM over SSH (scripted in
    zero-unit tests) and the account must list it."""
    register_account(app, account, [])
    pid = app.presets.create(PresetDraft(name="零成本", idle_minutes=30, machines=[
        PresetMachineDraft(account=account, gpu="G4", models=list(sockets))]))
    mid = app.deploy.start_preset(pid)[0]
    app.deploy._record_workflow_hashes(mid, vm.collect_comfy_bundle_files(PROJECT_ROOT, app.deploy.get_record(mid).plan))
    with app.deploy._lock:
        rec = app.deploy._machines[mid]
        rec.phase = MachinePhase.running
        if deployment_id is not None:
            rec.deployment_id = deployment_id
        if endpoint is not None:
            rec.endpoint = endpoint
        for inst in rec.instances:
            inst.state, inst.forward_ready, inst.sock_path = InstanceState.ready, True, str(sockets[inst.entry_id])
        app.deploy._persist_locked()
        app.deploy._republish_routes()
    return mid


def say(message: str) -> None:
    """Best-effort report: after a closed terminal (SIGHUP) or a dead pipe, printing raises; nothing that
    releases or proves a release may stop on that."""
    try:
        print(message, flush=True)
    except (OSError, ValueError):
        pass


def cleanup_all_assignments(cred_path: Path, *, label: str = "cleanup") -> list[ServerAssignment]:
    """Unassign every active server assignment on this account and verify list is empty."""
    remaining: list[ServerAssignment] = []
    for attempt in range(1, 7):
        try:
            current = colab_lib.list_assignments(cred_path)
        except Exception as exc:  # noqa: BLE001
            say(f"[{label}] attempt {attempt} list_assignments error: {exc}")
            time.sleep(3.0)
            continue
        if not current:
            return []
        for a in current:
            say(f"[{label}] unassigning {a.endpoint} ({a.accelerator})...")
            try:
                colab_lib.unassign(cred_path, a.endpoint)
            except Exception as exc:  # noqa: BLE001
                say(f"[{label}] unassign({a.endpoint}) error: {exc}")
        time.sleep(2.0)
        remaining = colab_lib.list_assignments(cred_path)
        if not remaining:
            return []
    return remaining


def format_ccu(snap: CcuSnapshot) -> str:
    return (
        f"balance={snap.balance:.4f} rate={snap.rate_hourly:.4f}/h "
        f"assignments={snap.assignments_count} "
        f"eligible={list(snap.eligible_gpus)} ineligible={list(snap.ineligible_gpus)}"
    )


def safe_account_label(email: str) -> str:
    return mask_email(email)


__all__ = [
    "PROJECT_ROOT",
    "REAL_TMP_BASE",
    "build_real_app",
    "cleanup_all_assignments",
    "format_ccu",
    "isolated_real_dir",
    "make_isolated_config",
    "run_only_catalog",
    "safe_account_label",
    "say",
    "seed_keyring_account",
    "write_credentials_atomic",
]
