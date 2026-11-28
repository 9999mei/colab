"""Pure machine records, read-only view projection, and upstream identity verifiers (NB-5)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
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
    FailureKind,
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
    SwitchDefaultsView,
    SwitchStep,
    SwitchView,
    TakeoverView,
)
from manager.proxy import UpstreamHTTPConnection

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


# A switch's steps: the two of SwitchStep while it runs; then "failed" when its stop of the old models or its
# new deployment failed and the machine is kept (README 更换模型), or "aborted" when it was abandoned before the
# old agent stopped: the record describes its old deployment as it was, and a stop that agent still makes is this
# switch's failure.
SWITCH_FAILED = "failed"
SWITCH_ABORTED = "aborted"
SWITCH_STEPS: tuple[str, ...] = (SwitchStep.stopping.value, SwitchStep.deploying.value, SWITCH_FAILED, SWITCH_ABORTED)


@dataclass(frozen=True)
class SwitchState:
    """A model switch of the machine (更换模型, manager/switch.py), persisted so a restart finishes it. While
    `stopping` the record still describes the old deployment and the new one waits here; from `deploying` on the
    record describes the new one (redeployed). Cleared when the new deployment is ready; a failed switch keeps it
    (step failed), so its failure is known as the switch's, and so does an abandoned one (step aborted)."""

    from_deployment_id: str
    from_phase: MachinePhase  # what an aborted stop returns the record to
    from_failed_switch: bool  # the record was kept after a failed switch: an aborted stop keeps it known as one
    from_models: tuple[str, ...]  # model names before
    to_models: tuple[str, ...]  # model names after
    deployment_id: str
    plan: dict[str, Any]
    instances: tuple[MachineInstanceRecord, ...]
    name: str
    idle_minutes: int  # the plan's: the new deployment's agent puts it in force once ready (0 before)
    step: str  # one of SWITCH_STEPS
    started_at: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_deployment_id": self.from_deployment_id,
            "from_phase": self.from_phase.value,
            "from_failed_switch": self.from_failed_switch,
            "from_models": list(self.from_models),
            "to_models": list(self.to_models),
            "deployment_id": self.deployment_id,
            "plan": self.plan,
            "instances": [i.to_dict() for i in self.instances],
            "name": self.name,
            "idle_minutes": self.idle_minutes,
            "step": self.step,
            "started_at": self.started_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SwitchState:
        step = str(raw["step"])
        if step not in SWITCH_STEPS:
            raise ValueError(f"invalid switch step: {step!r}")
        return cls(
            from_deployment_id=str(raw["from_deployment_id"]),
            from_phase=MachinePhase(raw["from_phase"]),
            from_failed_switch=bool(raw["from_failed_switch"]),
            from_models=tuple(str(n) for n in raw["from_models"]),
            to_models=tuple(str(n) for n in raw["to_models"]),
            deployment_id=str(raw["deployment_id"]),
            plan=dict(raw["plan"]),
            instances=tuple(MachineInstanceRecord.from_dict(i) for i in raw["instances"]),
            name=str(raw["name"]),
            idle_minutes=int(raw["idle_minutes"]),
            step=step,
            started_at=float(raw["started_at"]),
        )

    @property
    def in_progress(self) -> bool:
        return self.step in (SwitchStep.stopping.value, SwitchStep.deploying.value)

    def describes(self, rec: MachineRecord) -> bool:
        """The record describes this switch's new deployment (from step deploying on, or its failure there)."""
        return self.deployment_id == rec.deployment_id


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
    high_mem: bool = False  # allocated in the GPU's high-memory shape (as its deployment asked)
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
    switch: SwitchState | None = None  # a model switch in progress, or the failed one the machine is kept after
    # This deployment's agent was uploaded by a version whose agent ends on a stop request (更换模型).
    agent_stops: bool = False
    # A failure kept while no agent of this deployment runs on the VM (a bootstrap that failed before its agent,
    # or an agent that ended on a stop request): a switch has nothing to stop there.
    no_agent: bool = False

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
            "high_mem": self.high_mem,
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
            "switch": self.switch.to_dict() if self.switch is not None else None,
            "agent_stops": self.agent_stops,
            "no_agent": self.no_agent,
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
            high_mem=bool(raw.get("high_mem", False)),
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
            switch=SwitchState.from_dict(raw["switch"]) if raw.get("switch") is not None else None,
            agent_stops=bool(raw.get("agent_stops", False)),
            no_agent=bool(raw.get("no_agent", False)),
        )


# What a switch's new deployment replaces on the record (redeployed); every other field describes the machine
# and is kept: its VM, session and connection, its spend, its take-over facts, and its last measurement.
REDEPLOYED_FIELDS: frozenset[str] = frozenset({
    "deployment_id", "plan", "instances", "steps", "workflow_sha256", "log_offsets", "exec_pid", "failure",
    "ended_reason", "idle", "data_at", "idle_minutes", "preset_id", "preset_name", "switch", "agent_stops",
    "no_agent",
})
KEPT_ON_REDEPLOY: frozenset[str] = frozenset({
    "id", "index", "account", "gpu", "high_mem", "session_name", "phase", "endpoint", "alloc_pid",
    "alloc_before_endpoints", "alert", "allocating", "resources", "started_at", "ended_at", "start_balance",
    "current_balance", "end_balance", "includes_others", "release_error", "takeover",
})


def redeployed(rec: MachineRecord) -> MachineRecord:
    """The record once its switch (step stopping) moves to its new deployment: the deployment-scoped fields
    (REDEPLOYED_FIELDS) from the switch, detached from any preset under the switch's name, nothing yet uploaded
    or observed of it; the switch at step deploying."""
    state = rec.switch
    if state is None or state.step != SwitchStep.stopping.value:
        raise ValueError(f"机器 {rec.id} 没有停止旧模型中的更换")
    changes: dict[str, Any] = {
        "deployment_id": state.deployment_id,
        "plan": state.plan,
        "instances": [MachineInstanceRecord.from_dict(i.to_dict()) for i in state.instances],
        "steps": [],
        "workflow_sha256": None,
        "log_offsets": {},
        "exec_pid": None,
        "failure": None,
        "ended_reason": None,
        "idle": None,
        "data_at": None,
        "idle_minutes": 0,  # in force on the VM until the new set is ready (release_policy after_ready)
        "preset_id": None,
        "preset_name": state.name,
        "switch": replace(state, step=SwitchStep.deploying.value),
        "agent_stops": False,
        "no_agent": False,
    }
    assert set(changes) == REDEPLOYED_FIELDS
    return replace(rec, **changes)


def record_field_names() -> frozenset[str]:
    return frozenset(f.name for f in fields(MachineRecord))


def _get_identity_doc(sock_path: Path, path: str, timeout: float) -> dict[str, Any] | None:
    """The instance's JSON answer to one GET, or None when it answered something else (not this
    identity). An instance that does not answer within `timeout` raises TimeoutError, and an unreachable
    one OSError: neither is an answer, so neither may count as a mismatch."""
    conn = UpstreamHTTPConnection(sock_path, timeout=timeout)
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


def failed_switch(m: MachineRecord) -> SwitchState | None:
    """The switch whose failure the machine is kept after (step failed), if any."""
    return m.switch if m.switch is not None and m.switch.step == SWITCH_FAILED else None


def kept_billing(phase: MachinePhase, auto_release_at: float | None) -> bool:
    """A failed machine that nothing will release automatically: it bills until it is stopped or switched."""
    return phase == MachinePhase.failed and auto_release_at is None


def _failure_view(m: MachineRecord) -> FailureView | None:
    if not m.failure:
        return None
    auto_at = m.failure.get("auto_release_at")
    return FailureView(
        message=m.failure["message"],
        deterministic=bool(m.failure.get("deterministic", False)),
        auto_release_at=auto_at,
        # a switch's own failure: its step is failed (a switch in progress still shows the failure it started from)
        kind=FailureKind.switch if failed_switch(m) is not None else FailureKind.deploy,
        kept_billing=kept_billing(m.phase, auto_at),
    )


def _switching_view(m: MachineRecord) -> SwitchView | None:
    state = m.switch
    if state is None or not state.in_progress or m.phase != MachinePhase.deploying:
        return None
    return SwitchView(
        from_models=list(state.from_models),
        to_models=list(state.to_models),
        step=SwitchStep(state.step),
        started_at=state.started_at,
        idle_minutes=state.idle_minutes,
    )


def _switch_defaults_view(m: MachineRecord) -> SwitchDefaultsView | None:
    """A failed switch's request, which a retry starts from (MachineView.switch_defaults)."""
    state = failed_switch(m)
    if state is None or m.phase != MachinePhase.failed:
        return None
    return SwitchDefaultsView(name=state.name, idle_minutes=state.idle_minutes, models=[i.entry_id for i in state.instances])


def build_machine_views(
    records: Sequence[MachineRecord],
    *,
    label_fn: Callable[[MachineRecord], str],
    extras_fn: InstanceExtras,
    switch_fn: Callable[[MachineRecord], ActionView],
) -> list[MachineView]:
    """Project persistent MachineRecords into contract-validated MachineViews; `switch_fn` is the business
    layer's 更换模型 decision for a record."""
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
        failure_view = _failure_view(m)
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
                high_mem=m.high_mem,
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
                switch=switch_fn(m),
                switching=_switching_view(m),
                switch_defaults=_switch_defaults_view(m),
            )
        )
    return out
