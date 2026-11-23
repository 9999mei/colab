"""Deployment state machine — sole writer of machine state and sole publisher of RoutesSnapshot."""

from __future__ import annotations

import http.client
import json
import secrets
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from manager import allocation, colab_cmd, colab_lib, placement, release, vm
from manager.accounts import AccountManager, mask_email
from manager.catalog import Catalog, CatalogStore
from manager.colab_lib import AuthExpiredError, CcuSnapshot, ServerAssignment
from manager.config import Config
from manager.contract import (
    AllocatingView,
    ApiError,
    AuthStatus,
    EndedView,
    ErrorCode,
    FailureView,
    IdleMinutes,
    IdleView,
    InstanceState,
    InstanceView,
    LogSource,
    MachineAlert,
    MachineAlertView,
    MachinePhase,
    MachineView,
    ModelKind,
    ResourcesView,
    SpendView,
    StepState,
    StepView,
    TERMINAL_PHASES,
)
from manager.logbook import MachineLogBook
from manager.placement import ActiveMachineInfo
from manager.presets import PresetManager, PresetRecord
from manager.proxy import UnixHTTPConnection
from manager.routes import (
    InstanceRouteInput,
    MachineRouteInput,
    RoutesSnapshot,
    build_routes_snapshot,
)
from manager.ssh_link import (
    MachineSshTarget,
    MasterMissing,
    PrecheckProof,
    SshCommandError,
    SshLink,
)
from manager.store import JsonStore
from manager.vm import VmProtocolError, VmStatus

HEARTBEAT_STALE_S = 90.0


@dataclass
class MachineInstanceRecord:
    index: int
    entry_id: str
    name: str
    kind: ModelKind
    served_name: str
    port: int
    max_model_len: int | None = None
    state: InstanceState = InstanceState.pending
    progress: str | None = None
    error: str | None = None
    forward_ready: bool = False
    sock_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "entry_id": self.entry_id,
            "name": self.name,
            "kind": self.kind.value,
            "served_name": self.served_name,
            "port": self.port,
            "max_model_len": self.max_model_len,
            "state": self.state.value,
            "progress": self.progress,
            "error": self.error,
            "forward_ready": self.forward_ready,
            "sock_path": self.sock_path,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MachineInstanceRecord:
        return cls(
            index=int(raw["index"]),
            entry_id=str(raw["entry_id"]),
            name=str(raw["name"]),
            kind=ModelKind(raw["kind"]),
            served_name=str(raw["served_name"]),
            port=int(raw["port"]),
            max_model_len=raw.get("max_model_len"),
            state=InstanceState(raw.get("state", InstanceState.pending.value)),
            progress=raw.get("progress"),
            error=raw.get("error"),
            forward_ready=bool(raw.get("forward_ready", False)),
            sock_path=raw.get("sock_path"),
        )


@dataclass
class MachineRecord:
    id: str
    deployment_id: str
    preset_id: str
    preset_name: str
    index: int
    account: str
    gpu: str
    session_name: str
    idle_minutes: int
    phase: MachinePhase = MachinePhase.allocating
    endpoint: str | None = None
    exec_pid: int | None = None
    alloc_pid: int | None = None
    alloc_before_endpoints: list[str] = field(default_factory=list)
    alert: MachineAlertView | None = None
    allocating: AllocatingView | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    instances: list[MachineInstanceRecord] = field(default_factory=list)
    resources: dict[str, Any] | None = None
    idle: dict[str, Any] | None = None
    started_at: float | None = None
    data_at: float | None = None
    start_balance: float | None = None
    current_balance: float | None = None
    end_balance: float | None = None
    includes_others: bool = False
    failure: dict[str, Any] | None = None
    release_error: str | None = None
    ended_reason: str | None = None
    plan: dict[str, Any] | None = None
    log_offsets: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "deployment_id": self.deployment_id,
            "preset_id": self.preset_id,
            "preset_name": self.preset_name,
            "index": self.index,
            "account": self.account,
            "gpu": self.gpu,
            "session_name": self.session_name,
            "idle_minutes": self.idle_minutes,
            "phase": self.phase.value,
            "endpoint": self.endpoint,
            "exec_pid": self.exec_pid,
            "alloc_pid": self.alloc_pid,
            "alloc_before_endpoints": list(self.alloc_before_endpoints),
            "alert": self.alert.model_dump(mode="json") if self.alert else None,
            "allocating": self.allocating.model_dump(mode="json") if self.allocating else None,
            "steps": list(self.steps),
            "instances": [i.to_dict() for i in self.instances],
            "resources": self.resources,
            "idle": self.idle,
            "started_at": self.started_at,
            "data_at": self.data_at,
            "start_balance": self.start_balance,
            "current_balance": self.current_balance,
            "end_balance": self.end_balance,
            "includes_others": self.includes_others,
            "failure": self.failure,
            "release_error": self.release_error,
            "ended_reason": self.ended_reason,
            "plan": self.plan,
            "log_offsets": dict(self.log_offsets),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MachineRecord:
        return cls(
            id=str(raw["id"]),
            deployment_id=str(raw["deployment_id"]),
            preset_id=str(raw["preset_id"]),
            preset_name=str(raw["preset_name"]),
            index=int(raw["index"]),
            account=str(raw["account"]),
            gpu=str(raw["gpu"]),
            session_name=str(raw["session_name"]),
            idle_minutes=int(raw["idle_minutes"]),
            phase=MachinePhase(raw["phase"]),
            endpoint=raw.get("endpoint"),
            exec_pid=raw.get("exec_pid"),
            alloc_pid=raw.get("alloc_pid"),
            alloc_before_endpoints=list(raw.get("alloc_before_endpoints") or []),
            alert=MachineAlertView.model_validate(raw["alert"]) if raw.get("alert") else None,
            allocating=AllocatingView.model_validate(raw["allocating"])
            if raw.get("allocating")
            else None,
            steps=list(raw.get("steps") or []),
            instances=[MachineInstanceRecord.from_dict(i) for i in raw.get("instances") or []],
            resources=raw.get("resources"),
            idle=raw.get("idle"),
            started_at=raw.get("started_at"),
            data_at=raw.get("data_at"),
            start_balance=raw.get("start_balance"),
            current_balance=raw.get("current_balance"),
            end_balance=raw.get("end_balance"),
            includes_others=bool(raw.get("includes_others", False)),
            failure=raw.get("failure"),
            release_error=raw.get("release_error"),
            ended_reason=raw.get("ended_reason"),
            plan=raw.get("plan"),
            log_offsets=dict(raw.get("log_offsets") or {}),
        )


def _default_verify_llm_identity(
    sock_path: Path, served_name: str, expected_max_len: int | None
) -> bool:
    """Verify forwarded /v1/models matches the planned model id and max_model_len."""
    conn = UnixHTTPConnection(sock_path, timeout=5.0)
    try:
        conn.request("GET", "/v1/models", headers={"Host": "localhost"})
        resp = conn.getresponse()
        if resp.status != 200:
            return False
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
        for item in data.get("data") or []:
            if item.get("id") == served_name:
                if expected_max_len is not None and item.get("max_model_len") != expected_max_len:
                    return False
                return True
        return False
    except Exception:  # noqa: BLE001
        return False
    finally:
        conn.close()


def format_step_label(key: str, model_names: dict[str, str]) -> str:
    if ":" not in key:
        return key
    action, target = key.split(":", 1)
    if action == "install":
        return f"安装 {target.upper() if target == 'vllm' else target}"
    name = model_names.get(target, target)
    if action == "download":
        return f"下载 {name}"
    if action == "start":
        return f"启动 {name}"
    return key


class DeployManager:
    """Single writer of all machine records and sole publisher of immutable RoutesSnapshot."""

    def __init__(
        self,
        *,
        config: Config,
        store: JsonStore,
        catalog_store: CatalogStore,
        accounts: AccountManager,
        presets: PresetManager,
        ssh: SshLink | None = None,
        clock_fn: Callable[[], float] = time.time,
        list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
        adopt_fn: Callable[[Path, str, ServerAssignment], None] = colab_lib.adopt_session,
        get_local_fn: Callable[[Path, str], ServerAssignment | None] = colab_lib.get_local_session,
        remove_local_fn: Callable[[Path, str], None] = colab_lib.remove_local_session,
        unassign_fn: Callable[[Path, str], None] = colab_lib.unassign,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        verify_identity_fn: Callable[[Path, str, int | None], bool] = _default_verify_llm_identity,
        on_notify: Callable[[str, str], None] | None = None,
        spawn_workers: bool = True,
    ) -> None:
        self._config = config
        self._store = store
        self._catalog_store = catalog_store
        self._accounts = accounts
        self._presets = presets
        self._ssh = ssh or SshLink()
        self._clock = clock_fn
        self._list_fn = list_fn
        self._adopt_fn = adopt_fn
        self._get_local_fn = get_local_fn
        self._remove_local_fn = remove_local_fn
        self._unassign_fn = unassign_fn
        self._popen_fn = popen_fn
        self._verify_identity = verify_identity_fn
        self._notify = on_notify or (lambda _t, _b: None)
        self._spawn_workers = spawn_workers

        self._lock = threading.RLock()
        self._machines: dict[str, MachineRecord] = {}
        self._logbooks: dict[str, MachineLogBook] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        self._alloc_windows: dict[str, tuple[str, set[str]]] = {}  # machine_id -> (account, before_eps)
        self._reconnecting: set[str] = set()
        self._routes: RoutesSnapshot = build_routes_snapshot([], self._catalog_store.last_good)

        self._load_persisted()
        self._republish_routes()

    def _load_persisted(self) -> None:
        doc = self._store.read()
        raw = doc.get("machines") or {}
        with self._lock:
            for mid, item in raw.items():
                self._machines[mid] = MachineRecord.from_dict(item)

    def _persist_locked(self) -> None:
        snapshot = {mid: m.to_dict() for mid, m in self._machines.items()}
        self._store.update(lambda d: d.__setitem__("machines", snapshot))

    def _machine_label(self, rec: MachineRecord) -> str:
        return f"机器 {rec.index + 1} · {rec.gpu} · {mask_email(rec.account).split('@', 1)[0]}"

    def _republish_routes(self) -> RoutesSnapshot:
        with self._lock:
            inputs = [
                MachineRouteInput(
                    machine_id=m.id,
                    label=self._machine_label(m),
                    phase=m.phase,
                    alert=m.alert.kind if m.alert else None,
                    started_at=m.started_at,
                    instances=tuple(
                        InstanceRouteInput(
                            entry_id=i.entry_id,
                            served_name=i.served_name,
                            kind=i.kind,
                            state=i.state,
                            forward_ready=i.forward_ready,
                            sock_path=Path(i.sock_path) if i.sock_path else None,
                            max_model_len=i.max_model_len,
                            error=i.error,
                        )
                        for i in m.instances
                    ),
                )
                for m in self._machines.values()
            ]
        snap = build_routes_snapshot(inputs, self._catalog_store.last_good)
        self._routes = snap
        return snap

    def refresh_routes(self) -> RoutesSnapshot:
        return self._republish_routes()

    def routes(self) -> RoutesSnapshot:
        """Read-only immutable route snapshot for gateway and StateView."""
        return self._routes

    def logbook(self, machine_id: str) -> MachineLogBook:
        with self._lock:
            if machine_id not in self._machines:
                raise ApiError(ErrorCode.not_found, f"机器不存在：{machine_id}")
            book = self._logbooks.get(machine_id)
            if book is None:
                book = MachineLogBook(
                    self._config.machine_log_path(machine_id), clock_fn=self._clock
                )
                self._logbooks[machine_id] = book
            return book

    def append_log(self, machine_id: str, src: LogSource, tag: str, text: str) -> None:
        with self._lock:
            if machine_id not in self._machines:
                return
            book = self._logbooks.get(machine_id)
            if book is None:
                book = MachineLogBook(
                    self._config.machine_log_path(machine_id), clock_fn=self._clock
                )
                self._logbooks[machine_id] = book
        book.append(src, tag, text)

    def list_records(self) -> list[MachineRecord]:
        with self._lock:
            return [MachineRecord.from_dict(m.to_dict()) for m in self._machines.values()]

    def get_record(self, machine_id: str) -> MachineRecord:
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None:
                raise ApiError(ErrorCode.not_found, f"机器不存在：{machine_id}")
            return MachineRecord.from_dict(m.to_dict())

    def active_machine_infos(self) -> list[ActiveMachineInfo]:
        with self._lock:
            return [
                ActiveMachineInfo(
                    machine_id=m.id,
                    account=m.account,
                    preset_id=m.preset_id,
                    preset_name=m.preset_name,
                    served_names=frozenset(i.served_name for i in m.instances),
                )
                for m in self._machines.values()
                if m.phase not in TERMINAL_PHASES
            ]

    def managed_endpoints_by_account(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        with self._lock:
            for m in self._machines.values():
                if m.endpoint and m.phase not in TERMINAL_PHASES:
                    out.setdefault(m.account, set()).add(m.endpoint)
        return out

    def is_in_allocation_window(self, account: str, endpoint: str) -> bool:
        norm = account.strip().lower()
        with self._lock:
            for mid, (acct, before_eps) in self._alloc_windows.items():
                if acct == norm and endpoint not in before_eps:
                    return True
            for m in self._machines.values():
                if m.account == norm and m.phase == MachinePhase.allocating:
                    if endpoint not in set(m.alloc_before_endpoints):
                        return True
        return False

    def is_managed_or_in_window(self, account: str, endpoint: str) -> bool:
        norm = account.strip().lower()
        managed = self.managed_endpoints_by_account().get(norm, set())
        if endpoint in managed:
            return True
        return self.is_in_allocation_window(norm, endpoint)

    def has_non_terminal_for_preset(self, preset_id: str) -> bool:
        with self._lock:
            return any(
                m.preset_id == preset_id and m.phase not in TERMINAL_PHASES
                for m in self._machines.values()
            )

    def has_non_terminal_for_account(self, email: str) -> bool:
        norm = email.strip().lower()
        with self._lock:
            return any(
                m.account == norm and m.phase not in TERMINAL_PHASES
                for m in self._machines.values()
            )

    def active_counts_by_account(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self._lock:
            for m in self._machines.values():
                if m.phase not in TERMINAL_PHASES:
                    counts[m.account] = counts.get(m.account, 0) + 1
        return counts

    def starting_indices_for_preset(self, preset: PresetRecord) -> list[int]:
        with self._lock:
            active_idx = {
                m.index
                for m in self._machines.values()
                if m.preset_id == preset.id and m.phase not in TERMINAL_PHASES
            }
        return [idx for idx in range(len(preset.machines)) if idx not in active_idx]

    def ssh_target_for(self, rec: MachineRecord) -> MachineSshTarget:
        return MachineSshTarget(
            machine_id=rec.id,
            session_name=rec.session_name,
            master_socket=self._config.master_socket(rec.id),
            colab_bin=self._config.colab_bin,
            ssh_bin=self._config.ssh_bin,
            cred_path=self._config.account_cred_path(rec.account),
            sessions_path=self._config.account_sessions_path(rec.account),
        )

    def _mark_overlap_locked(self, account: str) -> None:
        managed_eps = {
            m.endpoint
            for m in self._machines.values()
            if m.account == account and m.endpoint and m.phase not in TERMINAL_PHASES
        }
        unmanaged = self._accounts.unmanaged_assignments(
            account,
            managed_endpoints=managed_eps,
            in_alloc_window=self.is_in_allocation_window,
        )
        active = [
            m
            for m in self._machines.values()
            if m.account == account and m.phase not in TERMINAL_PHASES
        ]
        if len(active) + len(unmanaged) > 1:
            for m in active:
                m.includes_others = True

    def start_preset(self, preset_id: str) -> list[str]:
        """Lock-protected fit check + intent write (partial redeploy starts only missing machines)."""
        preset = self._presets.get(preset_id)
        started_ids: list[str] = []

        with self._lock:
            starting_indices = self.starting_indices_for_preset(preset)
            if not starting_indices:
                raise ApiError(ErrorCode.preset_busy, f"预设「{preset.name}」所有机器都在运行中")

            catalog = self._catalog_store.last_good
            cat_err = self._catalog_store.error
            acct_facts = self._accounts.placement_facts(
                managed_endpoints_by_account=self.managed_endpoints_by_account(),
                in_alloc_window=self.is_in_allocation_window,
            )
            fit_view = placement.fit(
                preset.to_draft(),
                catalog=catalog,
                catalog_error=cat_err,
                accounts=acct_facts,
                active_machines=self.active_machine_infos(),
                starting_indices=starting_indices,
            )
            if not fit_view.ok:
                raise ApiError(
                    ErrorCode.deploy_refused,
                    "部署前检查未通过：" + "；".join(r.message for r in fit_view.reasons),
                    details=fit_view.model_dump(mode="json"),
                )
            assert catalog is not None

            for idx in starting_indices:
                pm = preset.machines[idx]
                dep_id = secrets.token_hex(8)
                mid = f"{preset.id}-m{idx + 1}-{dep_id[:4]}"
                session_name = f"cm-{preset.id}-m{idx + 1}-{dep_id[:8]}"
                entries = [catalog.models[e_id] for e_id in pm.models]
                plan = placement.instance_plan(
                    machine_id=mid,
                    deployment_id=dep_id,
                    gpu=catalog.gpus[pm.gpu],
                    entries=entries,
                    engines=catalog.engines,
                    idle_minutes=preset.idle_minutes,
                )
                acct_rt = self._accounts.get_facts(pm.account)
                instances = [
                    MachineInstanceRecord(
                        index=i,
                        entry_id=e.id,
                        name=e.name,
                        kind=e.kind,
                        served_name=e.served_name,
                        port=8001 + i,
                        max_model_len=e.engine_args.get("max_model_len")
                        if e.kind == ModelKind.llm
                        else None,
                    )
                    for i, e in enumerate(entries)
                ]
                rec = MachineRecord(
                    id=mid,
                    deployment_id=dep_id,
                    preset_id=preset.id,
                    preset_name=preset.name,
                    index=idx,
                    account=pm.account,
                    gpu=pm.gpu,
                    session_name=session_name,
                    idle_minutes=preset.idle_minutes,
                    phase=MachinePhase.allocating,
                    instances=instances,
                    start_balance=acct_rt.balance,
                    current_balance=acct_rt.balance,
                    plan=plan,
                )
                self._machines[mid] = rec
                self._cancel_events[mid] = threading.Event()
                self._mark_overlap_locked(pm.account)
                started_ids.append(mid)

            self._persist_locked()
            self._republish_routes()

        if self._spawn_workers:
            for mid in started_ids:
                threading.Thread(
                    target=self.run_machine_worker,
                    args=(mid,),
                    daemon=True,
                    name=f"deploy-{mid}",
                ).start()
        return started_ids

    def run_machine_worker(self, machine_id: str) -> None:
        """Execute allocation -> open_master -> upload_bundle -> start_exec for one machine."""
        rec = self.get_record(machine_id)
        cancel_ev = self._cancel_events.setdefault(machine_id, threading.Event())
        cred_path = self._config.account_cred_path(rec.account)
        sessions_path = self._config.account_sessions_path(rec.account)

        def _on_attempt(attempt: int, next_at: float | None, deadline_at: float) -> None:
            with self._lock:
                m = self._machines.get(machine_id)
                if m is None or m.phase != MachinePhase.allocating:
                    return
                m.allocating = AllocatingView(
                    attempt=attempt, next_retry_at=next_at, deadline_at=deadline_at
                )
                self._persist_locked()

        def _on_pid(pid: int, before_eps: set[str]) -> None:
            with self._lock:
                self._alloc_windows[machine_id] = (rec.account, set(before_eps))
                m = self._machines.get(machine_id)
                if m is not None:
                    m.alloc_pid = pid
                    m.alloc_before_endpoints = sorted(before_eps)
                    self._persist_locked()

        res = allocation.run_allocation(
            colab_bin=self._config.colab_bin,
            cred_path=cred_path,
            sessions_path=sessions_path,
            session_name=rec.session_name,
            gpu=rec.gpu,
            cancel_event=cancel_ev,
            list_fn=self._list_fn,
            adopt_fn=self._adopt_fn,
            popen_fn=self._popen_fn,
            clock_fn=self._clock,
            on_attempt=_on_attempt,
            on_pid=_on_pid,
            on_log=lambda msg: self.append_log(machine_id, LogSource.local, "本机", msg),
        )
        with self._lock:
            self._alloc_windows.pop(machine_id, None)
        self.apply_allocation_result(machine_id, res)
        if not res.ok:
            return
        self._bootstrap_vm(machine_id)

    def apply_allocation_result(self, machine_id: str, res: allocation.AllocationResult) -> None:
        """Apply AllocationResult to machine state (deploy.py is the sole state writer)."""
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None:
                return
            if res.assignments_after is not None:
                self._accounts.record_facts(m.account, assignments=list(res.assignments_after))
            if res.auth_expired:
                self._accounts.record_facts(m.account, auth=AuthStatus.reauth_required)
            m.alloc_pid = None
            m.allocating = None
            if res.cancelled:
                if m.phase != MachinePhase.ended:
                    m.phase = MachinePhase.ended
                    m.ended_reason = "cancelled"
            elif res.ok and res.assignment is not None:
                m.endpoint = res.assignment.endpoint
                m.phase = MachinePhase.deploying
                m.started_at = self._clock()
                self._mark_overlap_locked(m.account)
            else:
                m.phase = MachinePhase.alloc_failed
                m.failure = {"message": res.error or "申请失败", "deterministic": False, "auto_release_at": None}
            self._persist_locked()
            self._republish_routes()

    def _bootstrap_vm(self, machine_id: str) -> None:
        rec = self.get_record(machine_id)
        if not rec.endpoint or not rec.plan:
            return
        target = self.ssh_target_for(rec)
        proof = PrecheckProof(
            local_record_exists=True,
            server_has_endpoint=True,
            endpoint=rec.endpoint,
            fresh_list=True,
        )
        try:
            self._ssh.open_master(target, proof)
            vm.upload_bundle(
                self._ssh, target, self._config.project_root / "agent", rec.plan
            )
            exec_log = self._config.logs_dir / f"{rec.id}.exec.log"
            proc = colab_cmd.start_exec(
                self._config.colab_bin,
                target.cred_path,
                target.sessions_path,
                session_name=rec.session_name,
                script_path=self._config.project_root / "agent" / "launch.py",
                log_path=exec_log,
                popen_fn=self._popen_fn,
            )
            with self._lock:
                m = self._machines.get(machine_id)
                if m is not None and m.phase not in TERMINAL_PHASES:
                    m.exec_pid = int(proc.pid) if getattr(proc, "pid", None) else None
                    self._persist_locked()
            self.append_log(machine_id, LogSource.local, "本机", "已上传代理包并启动远端 agent")
        except Exception as exc:  # noqa: BLE001
            self.append_log(machine_id, LogSource.local, "本机", f"初始化 VM 失败：{exc}")
            with self._lock:
                m = self._machines.get(machine_id)
                if m is not None and m.phase not in TERMINAL_PHASES:
                    m.phase = MachinePhase.failed
                    m.failure = {"message": str(exc), "deterministic": False, "auto_release_at": None}
                    self._persist_locked()
                    self._republish_routes()

    def _ensure_forwards(self, machine_id: str) -> None:
        rec = self.get_record(machine_id)
        target = self.ssh_target_for(rec)
        for inst in rec.instances:
            if inst.state != InstanceState.ready or inst.forward_ready:
                continue
            sock = self._config.forward_socket(rec.id, inst.index)
            try:
                self._ssh.forward(target, sock, inst.port)
                if inst.kind == ModelKind.llm:
                    ok = self._verify_identity(sock, inst.served_name, inst.max_model_len)
                    if not ok:
                        self.append_log(
                            machine_id,
                            LogSource.local,
                            "本机",
                            f"转发身份核对未通过：{inst.served_name}",
                        )
                        continue
            except MasterMissing:
                self.reconnect_machine(machine_id)
                return
            except Exception as exc:  # noqa: BLE001
                self.append_log(machine_id, LogSource.local, "本机", f"建立转发失败：{exc}")
                continue
            with self._lock:
                m = self._machines.get(machine_id)
                if m is None:
                    return
                for mi in m.instances:
                    if mi.entry_id == inst.entry_id:
                        mi.forward_ready = True
                        mi.sock_path = str(sock)
                if m.phase == MachinePhase.deploying and all(
                    x.state == InstanceState.ready and x.forward_ready for x in m.instances
                ):
                    m.phase = MachinePhase.running
                self._persist_locked()
                self._republish_routes()

    def sync_vm_logs(self, machine_id: str) -> None:
        """Incrementally pull VM agent.log and per-instance <entry_id>.log into the local logbook."""
        rec = self.get_record(machine_id)
        if not rec.endpoint or rec.phase in TERMINAL_PHASES:
            return
        target = self.ssh_target_for(rec)
        sources: list[tuple[str, LogSource, str]] = [("agent.log", LogSource.agent, "agent")]
        for inst in rec.instances:
            sources.append((f"{inst.entry_id}.log", LogSource.engine, inst.served_name or inst.entry_id))

        updated_offsets: dict[str, int] = {}
        for filename, src, tag in sources:
            offset = int(rec.log_offsets.get(filename, 0))
            try:
                text, next_off = vm.read_log(self._ssh, target, filename, offset=offset)
            except (MasterMissing, SshCommandError, VmProtocolError, OSError):
                continue
            if next_off != offset:
                updated_offsets[filename] = next_off
            if text:
                for line in text.splitlines():
                    if line:
                        self.append_log(machine_id, src, tag, line)

        if updated_offsets:
            with self._lock:
                m = self._machines.get(machine_id)
                if m is not None:
                    m.log_offsets.update(updated_offsets)
                    self._persist_locked()

    def observe_probe(self, machine_id: str, status: VmStatus) -> None:
        """Apply a fresh VM status.json probe to machine state."""
        need_forwards = False
        entered_failed = False
        notify_task_lost: tuple[str, str] | None = None
        age = self._clock() - status.updated_at

        with self._lock:
            m = self._machines.get(machine_id)
            if m is None or m.phase in TERMINAL_PHASES or m.phase == MachinePhase.releasing:
                return
            if status.deployment_id != m.deployment_id:
                return

            if age > HEARTBEAT_STALE_S:
                was_task_lost = m.alert is not None and m.alert.kind == MachineAlert.task_lost
                msg = (
                    f"VM 代理心跳已过期 {int(age)} 秒（>{int(HEARTBEAT_STALE_S)} 秒），"
                    "不重新 exec，请停止并释放"
                )
                m.data_at = status.updated_at
                m.alert = MachineAlertView(kind=MachineAlert.task_lost, message=msg)
                self._persist_locked()
                self._republish_routes()
                if not was_task_lost:
                    notify_task_lost = (
                        "Colab 机器任务丢失",
                        f"{m.preset_name} {machine_id}：{msg}",
                    )
            else:
                prev_phase = m.phase
                m.data_at = status.updated_at
                m.steps = list(status.steps)
                m.resources = status.resources
                m.idle = status.idle
                if status.idle and isinstance(status.idle.get("minutes"), int):
                    m.idle_minutes = int(status.idle["minutes"])
                if status.release_reason:
                    m.ended_reason = status.release_reason
                if m.alert and m.alert.kind in {
                    MachineAlert.vm_unreachable,
                    MachineAlert.forward_reconnecting,
                    MachineAlert.task_lost,
                }:
                    m.alert = None

                by_id = {i["entry_id"]: i for i in status.instances}
                for mi in m.instances:
                    raw = by_id.get(mi.entry_id)
                    if raw is None:
                        continue
                    mi.port = int(raw["port"])
                    mi.state = InstanceState(raw["state"])
                    mi.error = raw.get("error")
                    if mi.state == InstanceState.ready and not mi.forward_ready:
                        need_forwards = True

                if status.phase == "failed":
                    m.phase = MachinePhase.failed
                    auto_at: float | None = None
                    if m.idle_minutes > 0:
                        since = (status.idle or {}).get("since")
                        prev_auto = (m.failure or {}).get("auto_release_at")
                        delay_s = 30.0 if status.deterministic else m.idle_minutes * 60.0
                        if since is not None:
                            auto_at = float(since) + delay_s
                        elif prev_auto is not None:
                            auto_at = float(prev_auto)
                        else:
                            auto_at = status.updated_at + delay_s
                    m.failure = {
                        "message": status.error or "部署失败",
                        "deterministic": status.deterministic,
                        "auto_release_at": auto_at,
                    }
                    entered_failed = prev_phase != MachinePhase.failed
                elif status.phase == "ready":
                    if all(x.state == InstanceState.ready and x.forward_ready for x in m.instances):
                        m.phase = MachinePhase.running
                self._persist_locked()
                self._republish_routes()

        if age > HEARTBEAT_STALE_S:
            if notify_task_lost is not None:
                self._notify(notify_task_lost[0], notify_task_lost[1])
            return
        if entered_failed:
            self.sync_vm_logs(machine_id)
        if need_forwards:
            self._ensure_forwards(machine_id)

    def observe_probe_unreachable(self, machine_id: str, message: str) -> None:
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None or m.phase in TERMINAL_PHASES:
                return
            m.alert = MachineAlertView(kind=MachineAlert.vm_unreachable, message=message)
            self._persist_locked()

    def observe_auth_expired(self, account: str) -> None:
        """Mark running machines on `account` as status_unknown; NEVER mark ended."""
        norm = account.strip().lower()
        with self._lock:
            changed = False
            for m in self._machines.values():
                if m.account == norm and m.phase not in TERMINAL_PHASES:
                    m.alert = MachineAlertView(
                        kind=MachineAlert.status_unknown,
                        message="账号授权已过期，读不到机器状态；机器可能仍在计费",
                    )
                    changed = True
            if changed:
                self._persist_locked()
                self._republish_routes()

    def observe_assignments(self, account: str, assignments: list[ServerAssignment]) -> None:
        """Reconcile a fresh successful server assignment list for ended detection & overlap."""
        norm = account.strip().lower()
        live_eps = {a.endpoint for a in assignments}
        with self._lock:
            changed = False
            for m in self._machines.values():
                if m.account != norm or m.phase in TERMINAL_PHASES:
                    continue
                if m.alert and m.alert.kind == MachineAlert.status_unknown:
                    m.alert = None
                    changed = True
                if m.endpoint and m.endpoint not in live_eps and m.phase not in {
                    MachinePhase.allocating,
                    MachinePhase.releasing,
                }:
                    m.phase = MachinePhase.ended
                    m.alert = None
                    m.ended_reason = m.ended_reason or "idle"
                    for mi in m.instances:
                        mi.forward_ready = False
                        mi.sock_path = None
                    changed = True
            self._mark_overlap_locked(norm)
            if changed:
                self._persist_locked()
                self._republish_routes()

    def observe_ccu(self, account: str, ccu: CcuSnapshot) -> None:
        """Update running spend and freeze end_balance on the first successful ccu after ended."""
        norm = account.strip().lower()
        with self._lock:
            changed = False
            self._mark_overlap_locked(norm)
            for m in self._machines.values():
                if m.account != norm:
                    continue
                if m.phase not in TERMINAL_PHASES:
                    if m.start_balance is None:
                        m.start_balance = ccu.balance
                    m.current_balance = ccu.balance
                    changed = True
                elif m.phase == MachinePhase.ended and m.end_balance is None and m.start_balance is not None:
                    m.end_balance = ccu.balance
                    m.current_balance = ccu.balance
                    changed = True
            if changed:
                self._persist_locked()

    def reconnect_machine(self, machine_id: str, *, ensure_forwards: bool = True) -> bool:
        """Fresh-list precheck reconnect (NB1 / logic §4.1-1).

        Always fetches a FRESH list_assignments() from Google (never the 60s monitor cache):
        - Query failure -> neither marks ended nor calls open_master
        - Endpoint absent from fresh list -> marks ended, NEVER calls open_master (R1-5)
        - Endpoint present & local record pruned -> restores via adopt_session, then open_master
        """
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None or m.phase in TERMINAL_PHASES or m.phase == MachinePhase.releasing:
                return False
            if not m.endpoint:
                return False
            if machine_id in self._reconnecting:
                return False
            self._reconnecting.add(machine_id)
            m.alert = MachineAlertView(
                kind=MachineAlert.forward_reconnecting,
                message="SSH 主连接断开，正在核实会话并重连",
            )
            for mi in m.instances:
                mi.forward_ready = False
            self._persist_locked()
            self._republish_routes()
            rec = MachineRecord.from_dict(m.to_dict())

        try:
            cred_path = self._config.account_cred_path(rec.account)
            sessions_path = self._config.account_sessions_path(rec.account)
            try:
                fresh = self._list_fn(cred_path)
            except AuthExpiredError:
                self._accounts.record_facts(rec.account, auth=AuthStatus.reauth_required)
                self.observe_auth_expired(rec.account)
                return False
            except Exception as exc:  # noqa: BLE001
                self.append_log(
                    machine_id, LogSource.local, "本机", f"重连核实列表失败（暂不重连）：{exc}"
                )
                return False

            # Hand the fresh server list straight to accounts (single writer of account facts).
            self._accounts.record_facts(rec.account, assignments=fresh)
            matched = next((a for a in fresh if a.endpoint == rec.endpoint), None)
            if matched is None:
                with self._lock:
                    m = self._machines.get(machine_id)
                    if m is not None and m.phase not in TERMINAL_PHASES:
                        m.phase = MachinePhase.ended
                        m.alert = None
                        m.ended_reason = m.ended_reason or "idle"
                        for mi in m.instances:
                            mi.forward_ready = False
                            mi.sock_path = None
                        self._persist_locked()
                        self._republish_routes()
                self.append_log(
                    machine_id, LogSource.local, "本机", "最新服务器列表已无该会话，判为已结束（不重连）"
                )
                return False

            # Restore local sessions.json entry if colab_cli pruned it.
            local = self._get_local_fn(sessions_path, rec.session_name)
            if local is None or local.endpoint != matched.endpoint:
                self._adopt_fn(sessions_path, rec.session_name, matched)
                self.append_log(
                    machine_id, LogSource.local, "本机", "本地会话记录缺失，已通过 adopt_session 恢复"
                )

            proof = PrecheckProof(
                local_record_exists=True,
                server_has_endpoint=True,
                endpoint=matched.endpoint,
                fresh_list=True,
            )
            target = self.ssh_target_for(rec)
            self._ssh.open_master(target, proof)
            with self._lock:
                m = self._machines.get(machine_id)
                if m is not None and m.phase not in TERMINAL_PHASES:
                    m.alert = None
                    self._persist_locked()
                    self._republish_routes()
            if ensure_forwards:
                self._ensure_forwards(machine_id)
            return True
        except Exception as exc:  # noqa: BLE001
            self.append_log(machine_id, LogSource.local, "本机", f"重连主连接失败：{exc}")
            return False
        finally:
            with self._lock:
                self._reconnecting.discard(machine_id)

    def startup_adopt(self) -> None:
        """Adopt persisted non-terminal machines on manager restart (logic §4.1-5/6)."""
        for rec in self.list_records():
            if rec.phase in TERMINAL_PHASES:
                continue
            if rec.phase == MachinePhase.allocating:
                cancel_ev = self._cancel_events.setdefault(rec.id, threading.Event())
                with self._lock:
                    self._alloc_windows[rec.id] = (
                        rec.account,
                        set(rec.alloc_before_endpoints),
                    )

                def _resume_alloc(r: MachineRecord = rec, ev: threading.Event = cancel_ev) -> None:
                    res = allocation.wait_restarted_allocation(
                        pid=r.alloc_pid,
                        session_name=r.session_name,
                        before_endpoints=set(r.alloc_before_endpoints),
                        cred_path=self._config.account_cred_path(r.account),
                        sessions_path=self._config.account_sessions_path(r.account),
                        cancel_event=ev,
                        list_fn=self._list_fn,
                        adopt_fn=self._adopt_fn,
                    )
                    with self._lock:
                        self._alloc_windows.pop(r.id, None)
                    self.apply_allocation_result(r.id, res)
                    if res.ok:
                        self._bootstrap_vm(r.id)

                if self._spawn_workers:
                    threading.Thread(target=_resume_alloc, daemon=True).start()
                else:
                    _resume_alloc()
                continue

            if rec.phase in {MachinePhase.deploying, MachinePhase.running, MachinePhase.failed} and rec.endpoint:
                target = self.ssh_target_for(rec)
                if not self._ssh.check(target):
                    if not self.reconnect_machine(rec.id, ensure_forwards=False):
                        continue
                try:
                    st = vm.probe(self._ssh, target)
                except Exception as exc:  # noqa: BLE001
                    self.observe_probe_unreachable(rec.id, f"重启探测失败：{exc}")
                    continue
                age = self._clock() - st.updated_at
                if age > HEARTBEAT_STALE_S:
                    msg = f"VM 代理心跳已过期 {int(age)} 秒（>{int(HEARTBEAT_STALE_S)} 秒），不重新 exec，请停止并释放"
                    with self._lock:
                        m = self._machines.get(rec.id)
                        if m is not None and m.phase not in TERMINAL_PHASES:
                            m.alert = MachineAlertView(kind=MachineAlert.task_lost, message=msg)
                            self._persist_locked()
                            self._republish_routes()
                    self._notify("Colab 机器任务丢失", f"{rec.preset_name} {rec.id}：{msg}")
                else:
                    # Heartbeat is fresh: reuse running agent without re-upload or re-exec!
                    self.observe_probe(rec.id, st)

    def stop_machine(
        self, machine_id: str, *, reason: str = "user_stop", async_run: bool = False
    ) -> None:
        """Idempotently stop and release one machine (cancel alloc / retry release_failed / stop)."""
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None:
                raise ApiError(ErrorCode.not_found, f"机器不存在：{machine_id}")
            if m.phase in TERMINAL_PHASES:
                return
            cancel_ev = self._cancel_events.setdefault(machine_id, threading.Event())
            cancel_ev.set()
            m.phase = MachinePhase.releasing
            m.release_error = None
            for mi in m.instances:
                mi.forward_ready = False
            self._persist_locked()
            self._republish_routes()

        def _do_stop() -> None:
            rec = self.get_record(machine_id)
            target = self.ssh_target_for(rec) if rec.endpoint else None
            socks = [
                self._config.forward_socket(rec.id, i.index)
                for i in rec.instances
            ]
            res = release.stop_machine(
                session_name=rec.session_name,
                endpoint=rec.endpoint,
                exec_pid=rec.exec_pid,
                cred_path=self._config.account_cred_path(rec.account),
                sessions_path=self._config.account_sessions_path(rec.account),
                ssh_target=target,
                forward_sockets=socks,
                ssh=self._ssh,
                stop_worker_and_reconnect=lambda: self._cancel_events.setdefault(
                    machine_id, threading.Event()
                ).set(),
                unassign_fn=self._unassign_fn,
                list_fn=self._list_fn,
                remove_local_fn=self._remove_local_fn,
            )
            if res.assignments_after is not None:
                self._accounts.record_facts(rec.account, assignments=list(res.assignments_after))
            if res.auth_expired:
                self._accounts.record_facts(rec.account, auth=AuthStatus.reauth_required)

            with self._lock:
                m = self._machines.get(machine_id)
                if m is None:
                    return
                if res.ok:
                    m.phase = MachinePhase.ended
                    m.alert = None
                    m.release_error = None
                    m.ended_reason = reason
                    for mi in m.instances:
                        mi.state = InstanceState.stopped
                        mi.forward_ready = False
                        mi.sock_path = None
                else:
                    m.phase = MachinePhase.release_failed
                    m.release_error = res.error or "释放失败"
                self._persist_locked()
                self._republish_routes()

        if async_run:
            threading.Thread(target=_do_stop, daemon=True, name=f"stop-{machine_id}").start()
        else:
            _do_stop()

    def stop_preset(self, preset_id: str, *, async_run: bool = False) -> None:
        self._presets.get(preset_id)
        with self._lock:
            mids = [
                m.id
                for m in self._machines.values()
                if m.preset_id == preset_id and m.phase not in TERMINAL_PHASES
            ]
        for mid in mids:
            self.stop_machine(mid, reason="user_stop", async_run=async_run)

    def stop_account_machines(self, email: str, *, async_run: bool = False) -> list[str]:
        norm = email.strip().lower()
        with self._lock:
            mids = [
                m.id
                for m in self._machines.values()
                if m.account == norm and m.phase not in TERMINAL_PHASES
            ]
        for mid in mids:
            self.stop_machine(mid, reason="low_balance", async_run=async_run)
        return mids

    def update_idle(self, machine_id: str, idle_minutes: IdleMinutes) -> None:
        rec = self.get_record(machine_id)
        if rec.phase not in {MachinePhase.deploying, MachinePhase.running, MachinePhase.failed}:
            raise ApiError(ErrorCode.not_running, f"机器 {machine_id} 当前不在运行中，无法修改空闲释放时间")
        target = self.ssh_target_for(rec)
        try:
            vm.write_idle_minutes(self._ssh, target, idle_minutes)
        except Exception as exc:  # noqa: BLE001
            raise ApiError(ErrorCode.vm_unreachable, f"写入 VM 空闲释放分钟失败：{exc}") from exc
        with self._lock:
            m = self._machines.get(machine_id)
            if m is not None:
                m.idle_minutes = int(idle_minutes)
                if m.idle is not None:
                    m.idle = {**m.idle, "minutes": int(idle_minutes)}
                self._persist_locked()

    def build_machine_views(self) -> list[MachineView]:
        out: list[MachineView] = []
        for m in self.list_records():
            names = {i.entry_id: i.name for i in m.instances}
            steps = [
                StepView(
                    key=s["key"],
                    label=format_step_label(s["key"], names),
                    state=StepState(s["state"]),
                    progress=s.get("progress"),
                )
                for s in m.steps
            ]
            instances = [
                InstanceView(
                    entry_id=i.entry_id,
                    name=i.name,
                    kind=i.kind,
                    served_name=i.served_name,
                    state=i.state,
                    progress=i.progress,
                    error=i.error,
                )
                for i in m.instances
            ]
            resources = ResourcesView.model_validate(m.resources) if m.resources else None
            idle_view: IdleView | None = None
            if m.idle is not None:
                idle_min = int(m.idle.get("minutes", m.idle_minutes))
                idle_sec = m.idle.get("idle_seconds")
                since = m.idle.get("since")
                rel_at = (
                    float(since) + idle_min * 60.0
                    if (since is not None and idle_min > 0)
                    else None
                )
                idle_view = IdleView(
                    minutes=idle_min,
                    idle_seconds=float(idle_sec) if idle_sec is not None else None,
                    release_at=rel_at,
                    busy=(m.idle.get("kind") is None and m.phase == MachinePhase.running),
                )
            spend_view: SpendView | None = None
            if m.start_balance is not None and m.phase not in {
                MachinePhase.allocating,
                MachinePhase.alloc_failed,
            }:
                if m.phase == MachinePhase.ended and m.end_balance is not None:
                    val = max(0.0, round(m.start_balance - m.end_balance, 2))
                    spend_view = SpendView(
                        value=val, includes_others=m.includes_others, final=True
                    )
                elif m.current_balance is not None:
                    val = max(0.0, round(m.start_balance - m.current_balance, 2))
                    spend_view = SpendView(
                        value=val, includes_others=m.includes_others, final=False
                    )
            failure_view = FailureView.model_validate(m.failure) if m.failure else None
            ended_view = EndedView(reason=m.ended_reason) if m.ended_reason else None
            out.append(
                MachineView(
                    id=m.id,
                    preset_id=m.preset_id,
                    preset_name=m.preset_name,
                    index=m.index,
                    account=m.account,
                    gpu=m.gpu,
                    session_name=m.session_name,
                    phase=m.phase,
                    alert=m.alert,
                    allocating=m.allocating,
                    steps=steps,
                    instances=instances,
                    resources=resources,
                    idle=idle_view,
                    started_at=m.started_at,
                    data_at=m.data_at,
                    spend=spend_view,
                    failure=failure_view,
                    release_error=m.release_error,
                    ended=ended_view,
                )
            )
        return out
