"""Pure machine records, read-only view projection, and upstream identity verifiers (NB-5)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from manager import vm
from manager.accounts import mask_email
from manager.contract import (
    ActionView,
    AllocatingView,
    AllocationWaitReason,
    ComfyUiView,
    EndedView,
    FailureView,
    IdleView,
    InstanceState,
    InstanceView,
    MachineAlertView,
    MachinePhase,
    MachineView,
    ModelKind,
    ResourcesView,
    SpendView,
    StepState,
    StepView,
    TakeoverView,
)
from manager.proxy import UnixHTTPConnection

# A forwarded instance's identity is checked in the monitor thread, so this also bounds how long one
# slow instance can hold every probe, balance poll, and low-balance release (one probe cadence, 5 s).
IDENTITY_TIMEOUT_S = 5.0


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
    view: dict[str, Any] | None = None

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
            "view": dict(self.view) if isinstance(self.view, dict) else None,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MachineInstanceRecord:
        raw_view = raw.get("view")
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
            view=dict(raw_view) if isinstance(raw_view, dict) else None,
        )


@dataclass(frozen=True)
class TakeoverFacts:
    """What a machine taken over from the web page keeps of its inspection (manager/takeover.py writes it)."""

    gpu_name: str
    vram_total_gib: float
    vram_used_gib: float
    ram_total_gib: float
    disk_total_gib: float
    disk_free_gib: float
    inspected_at: float

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TakeoverFacts:
        return cls(
            gpu_name=str(raw["gpu_name"]),
            vram_total_gib=float(raw["vram_total_gib"]),
            vram_used_gib=float(raw["vram_used_gib"]),
            ram_total_gib=float(raw["ram_total_gib"]),
            disk_total_gib=float(raw["disk_total_gib"]),
            disk_free_gib=float(raw["disk_free_gib"]),
            inspected_at=float(raw["inspected_at"]),
        )

    def view(self) -> TakeoverView:
        return TakeoverView(
            gpu_name=self.gpu_name,
            vram_gib=self.vram_total_gib,
            ram_gib=self.ram_total_gib,
            disk_free_gib=self.disk_free_gib,
            inspected_at=self.inspected_at,
        )


def _allocating_view(raw: dict[str, Any]) -> AllocatingView:
    """A record persisted before wait_reason existed (82c8a14) that was waiting for its next attempt was waiting
    for no capacity: the only reason that code retried. Read it so here, once, at load."""
    if raw.get("next_retry_at") is not None and "wait_reason" not in raw:
        raw = {**raw, "wait_reason": AllocationWaitReason.no_capacity.value}
    return AllocatingView.model_validate(raw)


@dataclass
class MachineRecord:
    id: str
    deployment_id: str
    preset_id: str | None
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
    # The account's endpoints when this allocation first looked, saved before its first attempt; None until then
    # (no attempt yet: nothing on the account can be this allocation's). 68ad560 and earlier saved [] for both.
    alloc_before_endpoints: list[str] | None = None
    alert: MachineAlertView | None = None
    allocating: AllocatingView | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    instances: list[MachineInstanceRecord] = field(default_factory=list)
    resources: dict[str, Any] | None = None
    idle: dict[str, Any] | None = None
    started_at: float | None = None
    data_at: float | None = None
    ended_at: float | None = None
    start_balance: float | None = None
    current_balance: float | None = None
    end_balance: float | None = None
    includes_others: bool = False
    failure: dict[str, Any] | None = None
    release_error: str | None = None
    ended_reason: str | None = None
    plan: dict[str, Any] | None = None
    log_offsets: dict[str, int] = field(default_factory=dict)
    # sha256 of each bundled workflow uploaded at bootstrap ({} when none); None = deployed before
    # this was recorded (an older manager version)
    workflow_sha256: dict[str, str] | None = None
    takeover: TakeoverFacts | None = None  # set only for a machine taken over from the web page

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
            "alloc_before_endpoints": None if self.alloc_before_endpoints is None else list(self.alloc_before_endpoints),
            "alert": self.alert.model_dump(mode="json") if self.alert else None,
            "allocating": self.allocating.model_dump(mode="json") if self.allocating else None,
            "steps": list(self.steps),
            "instances": [i.to_dict() for i in self.instances],
            "resources": self.resources,
            "idle": self.idle,
            "started_at": self.started_at,
            "data_at": self.data_at,
            "ended_at": self.ended_at,
            "start_balance": self.start_balance,
            "current_balance": self.current_balance,
            "end_balance": self.end_balance,
            "includes_others": self.includes_others,
            "failure": self.failure,
            "release_error": self.release_error,
            "ended_reason": self.ended_reason,
            "plan": self.plan,
            "log_offsets": dict(self.log_offsets),
            "workflow_sha256": dict(self.workflow_sha256) if self.workflow_sha256 is not None else None,
            "takeover": self.takeover.to_dict() if self.takeover is not None else None,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> MachineRecord:
        raw_pid = raw.get("preset_id")
        preset_id = str(raw_pid) if raw_pid is not None and raw_pid != "" else None
        raw_ended_at = raw.get("ended_at")
        ended_at = float(raw_ended_at) if raw_ended_at is not None else None
        return cls(
            id=str(raw["id"]),
            deployment_id=str(raw["deployment_id"]),
            preset_id=preset_id,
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
            alloc_before_endpoints=None if raw.get("alloc_before_endpoints") is None else list(raw["alloc_before_endpoints"]),
            alert=MachineAlertView.model_validate(raw["alert"]) if raw.get("alert") else None,
            allocating=_allocating_view(raw["allocating"]) if raw.get("allocating") else None,
            steps=list(raw.get("steps") or []),
            instances=[MachineInstanceRecord.from_dict(i) for i in raw.get("instances") or []],
            resources=raw.get("resources"),
            idle=raw.get("idle"),
            started_at=raw.get("started_at"),
            data_at=raw.get("data_at"),
            ended_at=ended_at,
            start_balance=raw.get("start_balance"),
            current_balance=raw.get("current_balance"),
            end_balance=raw.get("end_balance"),
            includes_others=bool(raw.get("includes_others", False)),
            failure=raw.get("failure"),
            release_error=raw.get("release_error"),
            ended_reason=raw.get("ended_reason"),
            plan=raw.get("plan"),
            log_offsets=dict(raw.get("log_offsets") or {}),
            workflow_sha256=dict(raw["workflow_sha256"]) if raw.get("workflow_sha256") is not None else None,
            takeover=TakeoverFacts.from_dict(raw["takeover"]) if raw.get("takeover") is not None else None,
        )


def _get_identity_doc(sock_path: Path, path: str, timeout: float) -> dict[str, Any] | None:
    """The instance's JSON answer to one GET, or None when it answered something else (not this
    identity). An instance that does not answer within `timeout` raises TimeoutError, and an unreachable
    one OSError: neither is an answer, so neither may count as a mismatch."""
    conn = UnixHTTPConnection(sock_path, timeout=timeout)
    try:
        conn.request("GET", path, headers={"Host": "localhost"})
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return None
        try:
            doc = json.loads(raw.decode("utf-8", errors="replace"))
        except ValueError:
            return None
        return doc if isinstance(doc, dict) else None
    finally:
        conn.close()


def verify_llm_identity(
    sock_path: Path, served_name: str, expected_max_len: int | None, *, timeout: float = IDENTITY_TIMEOUT_S
) -> bool:
    """Verify forwarded /v1/models matches the planned model id and max_model_len."""
    data = _get_identity_doc(sock_path, "/v1/models", timeout)
    if data is None:
        return False
    for item in data.get("data") or []:
        if isinstance(item, dict) and item.get("id") == served_name:
            return expected_max_len is None or item.get("max_model_len") == expected_max_len
    return False


def _argv_matches_user_dir(argv: list[str], expected_user_dir: str) -> bool:
    for idx, token in enumerate(argv):
        if token == "--user-directory" and idx + 1 < len(argv) and argv[idx + 1] == expected_user_dir:
            return True
        if token == f"--user-directory={expected_user_dir}":
            return True
    return False


def verify_comfyui_identity(
    sock_path: Path, deployment_id: str, entry_id: str, *, timeout: float = IDENTITY_TIMEOUT_S
) -> bool:
    """Verify forwarded /system_stats 200 and system.argv carries exact --user-directory (B2)."""
    try:
        expected_user_dir = vm.comfy_user_dir(deployment_id, entry_id)
    except ValueError:
        return False
    data = _get_identity_doc(sock_path, "/system_stats", timeout)
    system = data.get("system") if data is not None else None
    argv = system.get("argv") if isinstance(system, dict) else None
    if not isinstance(argv, list):
        return False
    return _argv_matches_user_dir([str(x) for x in argv], expected_user_dir)


def format_step_label(key: str, model_names: dict[str, str]) -> str:
    if ":" not in key:
        return key
    action, target = key.split(":", 1)
    if action == "install":
        if target == "vllm":
            return "安装 vLLM"
        if target == "comfyui":
            return "安装 ComfyUI"
        return f"安装 {target}"
    name = model_names.get(target, target)
    if action == "download":
        return f"下载 {name}"
    if action == "convert":
        return f"转换 {name}"
    if action == "start":
        return f"启动 {name}"
    if action == "smoke":
        return f"冒烟测试 {name}"
    return key


def machine_label(index: int, gpu: str, account: str) -> str:
    """How a machine is named everywhere (gateway tab, 生成 rows, catalog usage)."""
    return f"机器 {index + 1} · {gpu} · {mask_email(account).split('@', 1)[0]}"


def _count(view: dict[str, Any], key: str) -> int | None:
    raw = view.get(key)
    return int(raw) if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0 else None


def _extract_instance_view_metrics(
    view: dict[str, Any] | None,
) -> tuple[str | None, int | None, int | None, int | None]:
    """compute_backend, images_done, running, pending from the agent's per-instance view."""
    if not isinstance(view, dict):
        return None, None, None, None
    raw_backend = view.get("compute_backend")
    backend = raw_backend if isinstance(raw_backend, str) and raw_backend else None
    return backend, _count(view, "images_done"), _count(view, "running"), _count(view, "pending")


# What the business layer decides per instance: offered for 生成, and the native interface
# (both None for an llm instance).
InstanceExtras = Callable[[MachineRecord, MachineInstanceRecord], tuple[ActionView | None, ComfyUiView | None]]


def build_machine_views(
    records: Sequence[MachineRecord],
    *,
    label_fn: Callable[[MachineRecord], str],
    extras_fn: InstanceExtras,
) -> list[MachineView]:
    """Project persistent MachineRecords into contract-validated MachineViews."""
    out: list[MachineView] = []
    for m in records:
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
        instances: list[InstanceView] = []
        for i in m.instances:
            backend, images_done, running, pending = _extract_instance_view_metrics(i.view)
            generate, comfy_ui = extras_fn(m, i)
            instances.append(
                InstanceView(
                    entry_id=i.entry_id,
                    name=i.name,
                    kind=i.kind,
                    served_name=i.served_name,
                    state=i.state,
                    progress=i.progress,
                    error=i.error,
                    compute_backend=backend,
                    images_done=images_done,
                    running=running,
                    pending=pending,
                    generate=generate,
                    comfy_ui=comfy_ui,
                )
            )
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
                label=label_fn(m),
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
                ended_at=m.ended_at,
                spend=spend_view,
                failure=failure_view,
                release_error=m.release_error,
                ended=ended_view,
                takeover=m.takeover.view() if m.takeover is not None else None,
            )
        )
    return out
