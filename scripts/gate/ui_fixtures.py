"""Generate and verify UI state fixtures from the authoritative StateView contract."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from manager.contract import (
    AccountGpuView,
    AccountView,
    ActionView,
    AllocatingView,
    AllocationWaitReason,
    AuthStatus,
    BaseUrlsView,
    CatalogErrorView,
    CatalogModelView,
    CatalogReasonView,
    CatalogUsageView,
    CatalogView,
    ComfyUiView,
    DiskFitView,
    EndedView,
    EngineName,
    FailureKind,
    FailureView,
    FitReason,
    FitReasonCode,
    FitView,
    GatewayView,
    GpuView,
    IdleView,
    InstanceState,
    InstanceView,
    MachineAlert,
    MachineAlertView,
    MachineFitView,
    MachinePhase,
    MachineView,
    ModelKind,
    PageAccessView,
    PresetDeployActionView,
    PresetMachineView,
    PresetRefView,
    PresetStatus,
    PresetView,
    ResourcesView,
    ROUTE_PREFIX,
    RouteState,
    RouteView,
    SpendView,
    StateView,
    StepState,
    StepView,
    SwitchDefaultsView,
    SwitchStep,
    SwitchView,
    ThresholdAction,
    TodoKind,
    TodoView,
    UnmanagedView,
    VramFitView,
)
from manager.accounts import mask_email
from manager.allocation import colab_refused
from manager.app import account_anchor, unmanaged_todo_message
from manager.deploy import (
    NO_AGENT_ON_VM,
    SWITCH_KEPT,
    SWITCH_KEPT_AGENT,
    switch_aborted_message,
    unbuildable_plan_message,
)
from manager.deploy_models import kept_billing, machine_label
from manager.generate import NO_ENTRY_WORKFLOW, OLD_DEPLOYMENT, WORKFLOW_UPDATED
from manager.routes import derive_route_state, not_ready_text
from manager import switch as switch_rules
from manager.takeover import offered
from scripts.gate import api_fixtures
from scripts.gate.colab_new_outputs import OUT_DIR as CLI_RECORDINGS, split_recording
from scripts.gate.api_fixtures import (
    ACCOUNT_1,
    ACCOUNT_2,
    SWITCH_NAME,
    TAKEN_MACHINE_ID,
    TAKEOVER_NAME,
    WEB_A100,
    WEB_CPU,
)

# Deterministic synthetic timestamp (2026-11-23T08:00:00Z) for reproducible fixtures.
_T0 = 1795420800.0
# One private address for both LAN URLs (gateway and page), as the manager takes both from one source.
_LAN_IP = "192.168.1.20"
_LAN_URL = f"http://{_LAN_IP}:8000"
_PAGE_PORT = 8766
_PAGE_OFF = PageAccessView(lan_enabled=False, lan_url=None)
_LOCAL_URL = "http://127.0.0.1:8000"
_KEY_MASKED = "sk-colab-••••••••••••••••3f9a"
# What a machine shows when Colab refused its allocation (412), from the recorded output of the installed CLI.
_COLAB_412 = colab_refused(split_recording((CLI_RECORDINGS / "post_412.txt").read_text(encoding="utf-8"))[1], high_mem=False)


def _state(**fields: Any) -> StateView:
    """A state view; unless the fixture says otherwise the local ComfyUI is not enabled (its default)."""
    return StateView(**{"local_comfy": api_fixtures.local_views()["disabled"], **fields})


def _machine_view(**fields: Any) -> MachineView:
    """A machine view with its label made by the same rule the manager uses; unless the fixture says otherwise
    it was deployed by this version with a fresh heartbeat, so its phase alone decides 更换模型."""
    reason = switch_rules.phase_reason(fields["phase"])
    fields.setdefault("switch", ActionView(allowed=reason is None, reason=reason))
    return MachineView(label=machine_label(fields["index"], fields["gpu"], fields["account"]), **fields)


def _failure(
    message: str, phase: MachinePhase, *, deterministic: bool = False, auto_release_at: float | None = None,
    kind: FailureKind = FailureKind.deploy,
) -> FailureView:
    """A failure view whose kept_billing follows the manager's rule for the machine's phase."""
    return FailureView(message=message, deterministic=deterministic, auto_release_at=auto_release_at, kind=kind,
                       kept_billing=kept_billing(phase, auto_release_at))


_SAMPLE_LISTENER_PORT = 51234


def _instance_view(*, listener_port: int = _SAMPLE_LISTENER_PORT, **fields: Any) -> InstanceView:
    """An instance view; a ready image/video instance is offered for 生成 and has its native interface
    open on its own listener port, otherwise both carry the not-ready reason."""
    if fields.get("kind") in (ModelKind.image, ModelKind.video) and "generate" not in fields:
        ready = fields.get("state") == InstanceState.ready
        reason = None if ready else not_ready_text(RouteState.deploying)
        fields["generate"] = ActionView(allowed=ready, reason=reason)
        fields["comfy_ui"] = ComfyUiView(port=listener_port if ready else None, allowed=ready, reason=reason)
    return InstanceView(**fields)


def _base_urls(lan_url: str = _LAN_URL) -> BaseUrlsView:
    return BaseUrlsView(
        llm=f"{lan_url}{ROUTE_PREFIX[ModelKind.llm]}",
        image=f"{lan_url}{ROUTE_PREFIX[ModelKind.image]}",
        video=f"{lan_url}{ROUTE_PREFIX[ModelKind.video]}",
    )


# Sample usage: the running preset p1 machine 1 uses both its models (labels as the gateway tab shows them);
# the undeployed preset p-refuse also references the official model, which no machine uses, so that one can
# be deleted after the inline confirmation.
_P1 = PresetRefView(id="p1", name="日常对话")
_P_REFUSE = PresetRefView(id="p-refuse", name="超限演示")
_SAMPLE_USAGE: dict[str, tuple[list[str], list[PresetRefView]]] = {
    "qwen3.8-27b-uc-1m": ([machine_label(0, "G4", ACCOUNT_1)], [_P1, _P_REFUSE]),
    "qwen3.8-27b-official-1m": ([], [_P_REFUSE]),
    "qwen3-8b-fp8": ([machine_label(0, "G4", ACCOUNT_1)], [_P1, _P_REFUSE]),
}
_CATALOG_UNAVAILABLE = "models.json 读取失败，请修复后重新加载"


def _sample_model(
    model_id: str, name: str, kind: ModelKind, engine: EngineName, served_name: str,
    vram_gib: float, disk_gib: float, note: str, *, catalog_error: bool, in_use: bool,
) -> CatalogModelView:
    machines, presets = _SAMPLE_USAGE.get(model_id, ([], [])) if in_use else ([], [])
    reason = _CATALOG_UNAVAILABLE if catalog_error else (
        f"未结束的机器正在使用：{'、'.join(machines)}，先停止后再修改" if machines else None
    )
    return CatalogModelView(
        id=model_id, name=name, kind=kind, engine=engine, served_name=served_name,
        route_prefix=ROUTE_PREFIX[kind], vram_gib=vram_gib, disk_gib=disk_gib, note=note,
        usage=CatalogUsageView(machines=machines, presets=presets),
        edit=ActionView(allowed=reason is None, reason=reason),
        delete=ActionView(allowed=reason is None, reason=reason),
    )


def _sample_catalog(error: CatalogErrorView | None = None, *, in_use: bool = True) -> CatalogView:
    rows = [
        ("qwen3.8-27b-uc-1m", "Qwen3.8-27B 无审查版", ModelKind.llm, EngineName.vllm, "qwen3.8-27b", 65, 31, "1M 上下文"),
        ("qwen3.8-27b-uc-512k", "Qwen3.8-27B 无审查版（512K）", ModelKind.llm, EngineName.vllm, "qwen3.8-27b-512k", 55, 31,
         "512K 上下文"),
        ("qwen3.8-27b-official-1m", "Qwen3.8-27B 官方版", ModelKind.llm, EngineName.vllm, "qwen3.8-27b-official", 65, 31, "1M 上下文"),
        ("qwen3-8b-fp8", "Qwen3-8B FP8", ModelKind.llm, EngineName.vllm, "qwen3-8b", 18, 10, "官方 FP8 小模型"),
        ("qwen-image-2.1-uc", "Qwen-Image 2.1 无审查完整版", ModelKind.image, EngineName.comfyui, "qwen-image-2.1", 20, 66,
         "多参考图编辑（最多 10 张）· 原生 2K · 带 4K 放大"),
        ("minimax-h3", "MiniMax H3 视频", ModelKind.video, EngineName.comfyui, "minimax-h3", 80, 75,
         "T2V / I2V / 首尾帧 / 参考生视频 · 带 2× 潜空间放大与音轨"),
    ]
    return CatalogView(
        path="models.json",
        fingerprint="3f2a" + "0" * 60,
        error=error,
        gpus=[
            GpuView(id="G4", vram_gib=96, disk_gib=235, disk_estimated=True),
            GpuView(id="A100", vram_gib=40, disk_gib=235, disk_estimated=False, high_mem_offered=True),
            GpuView(id="L4", vram_gib=22, disk_gib=235, disk_estimated=False),
            GpuView(id="T4", vram_gib=15, disk_gib=78, disk_estimated=True, high_mem_offered=True),
            GpuView(id="H100", vram_gib=80, disk_gib=166, disk_estimated=True),
        ],
        models=[_sample_model(*row, catalog_error=error is not None, in_use=in_use) for row in rows],
    )


def _sample_accounts(
    *,
    a1_auth: AuthStatus = AuthStatus.ok,
    a1_balance: float | None = 167.46,
    a1_rate: float | None = 8.71,
    a1_below: bool = False,
    a2_balance: float | None = 52.10,
    a2_rate: float | None = 8.71,
    a2_below: bool = False,
    a1_machines: int = 1,
    a2_machines: int = 1,
    a2_max_machines: int | None = None,
) -> list[AccountView]:
    a1_hours = (
        round(a1_balance / a1_rate, 1)
        if a1_balance is not None and a1_rate and a1_rate > 0
        else None
    )
    a2_hours = (
        round(a2_balance / a2_rate, 1)
        if a2_balance is not None and a2_rate and a2_rate > 0
        else None
    )
    return [
        AccountView(
            email_masked=mask_email(ACCOUNT_1),
            email=ACCOUNT_1,
            auth=a1_auth,
            balance=a1_balance,
            rate_hourly=a1_rate,
            hours_left=a1_hours,
            threshold=20.0,
            action=ThresholdAction.remind,
            below_threshold=a1_below,
            gpus=[
                AccountGpuView(id="G4", eligible=True, vram_gib=96),
                AccountGpuView(id="A100", eligible=True, vram_gib=40),
                AccountGpuView(id="L4", eligible=True, vram_gib=22),
                AccountGpuView(id="T4", eligible=True, vram_gib=15),
                AccountGpuView(id="H100", eligible=False, vram_gib=80),
            ],
            machines_count=a1_machines,
            deletable=a1_machines == 0,
            delete_reason="有运行中的机器，先释放" if a1_machines else None,
        ),
        AccountView(
            email_masked=mask_email(ACCOUNT_2),
            email=ACCOUNT_2,
            auth=AuthStatus.ok,
            balance=a2_balance,
            rate_hourly=a2_rate,
            hours_left=a2_hours,
            threshold=10.0,
            action=ThresholdAction.release,
            below_threshold=a2_below,
            max_machines=a2_max_machines,
            gpus=[
                AccountGpuView(id="G4", eligible=True, vram_gib=96),
                AccountGpuView(id="L4", eligible=True, vram_gib=22),
                AccountGpuView(id="T4", eligible=True, vram_gib=15),
                AccountGpuView(id="A100", eligible=False, vram_gib=40),
                AccountGpuView(id="H100", eligible=False, vram_gib=80),
            ],
            machines_count=a2_machines,
            deletable=a2_machines == 0,
            delete_reason="有运行中的机器，先释放" if a2_machines else None,
        ),
    ]


def _ok_fit(vram_need: float = 83, disk_need: float = 53) -> FitView:
    return FitView(
        ok=True,
        reasons=[],
        machines=[
            MachineFitView(
                ok=True,
                vram=VramFitView(need=vram_need, have=96),
                disk=DiskFitView(need=disk_need, have=235, estimated=True),
                reasons=[],
            )
        ],
    )


def _preset_running(status: PresetStatus = PresetStatus.running) -> PresetView:
    busy = status != PresetStatus.undeployed
    return PresetView(
        id="p1",
        name="日常对话",
        idle_minutes=30,
        status=status,
        machines=[
            PresetMachineView(
                index=0,
                account=ACCOUNT_1,
                gpu="G4",
                models=["qwen3.8-27b-uc-1m", "qwen3-8b-fp8"],
                machine_id="p1-m1" if busy else None,
            )
        ],
        fit=_ok_fit(),
        deploy=PresetDeployActionView(
            allowed=not busy,
            reason="所有机器都在运行中" if busy else None,
            starts=[] if busy else [0],
        ),
        edit=ActionView(
            allowed=not busy,
            reason="有未结束的机器，先停止" if busy else None,
        ),
    )


def _preset_refused() -> PresetView:
    r_vram = FitReason(
        code=FitReasonCode.vram_over,
        message="机器 1 显存需要 130 GB，G4 只有 96 GB",
    )
    r_gpu = FitReason(
        code=FitReasonCode.gpu_ineligible,
        message="机器 2 账号 a2*** 没有 A100 资格",
    )
    fit = FitView(
        ok=False,
        reasons=[r_vram, r_gpu],
        machines=[
            MachineFitView(
                ok=False,
                vram=VramFitView(need=130, have=96),
                disk=DiskFitView(need=74, have=235, estimated=True),
                reasons=[r_vram],
            ),
            MachineFitView(
                ok=False,
                vram=VramFitView(need=18, have=40),
                disk=DiskFitView(need=22, have=235, estimated=False),
                reasons=[r_gpu],
            ),
        ],
    )
    return PresetView(
        id="p-refuse",
        name="超限演示",
        idle_minutes=30,
        status=PresetStatus.undeployed,
        machines=[
            PresetMachineView(
                index=0,
                account=ACCOUNT_1,
                gpu="G4",
                models=["qwen3.8-27b-uc-1m", "qwen3.8-27b-official-1m"],
            ),
            PresetMachineView(
                index=1,
                account=ACCOUNT_2,
                gpu="A100",
                models=["qwen3-8b-fp8"],
            ),
        ],
        fit=fit,
        deploy=PresetDeployActionView(allowed=False, reason=r_vram.message, starts=[]),
        edit=ActionView(allowed=True),
    )


def _gateway(routes: list[RouteView]) -> GatewayView:
    return GatewayView(
        lan_url=_LAN_URL,
        local_url=_LOCAL_URL,
        key_masked=_KEY_MASKED,
        base_urls=_base_urls(),
        routes=routes,
    )


def _route(
    served_name: str,
    state: RouteState,
    machine_id: str | None = "p1-m1",
    machine_label: str | None = "机器 1 · G4 · a1***",
    detail: str | None = None,
    *,
    kind: ModelKind = ModelKind.llm,
) -> RouteView:
    return RouteView(
        prefix=ROUTE_PREFIX[kind],
        served_name=served_name,
        kind=kind,
        machine_id=machine_id,
        machine_label=machine_label,
        state=state,
        detail=detail,
    )


def _running_machine(
    *,
    machine_id: str = "p1-m1",
    preset_id: str | None = "p1",
    preset_name: str = "日常对话",
    account: str = ACCOUNT_1,
    phase: MachinePhase = MachinePhase.running,
    alert: MachineAlertView | None = None,
    includes_others: bool = False,
    final_spend: bool = False,
    release_error: str | None = None,
    ended: EndedView | None = None,
    ended_at: float | None = None,
    cpu_percent: float | None = 18.0,
    cpu_cores: int | None = 12,
    switch: ActionView | None = None,
) -> MachineView:
    inst_state = (
        InstanceState.unknown
        if alert and alert.kind == MachineAlert.status_unknown
        else (InstanceState.stopped if phase in {MachinePhase.releasing, MachinePhase.release_failed, MachinePhase.ended} else InstanceState.ready)
    )
    eff_ended_at = (_T0 - 5.0) if (phase == MachinePhase.ended and ended_at is None) else ended_at
    return _machine_view(
        id=machine_id,
        preset_id=preset_id,
        preset_name=preset_name,
        index=0,
        account=account,
        gpu="G4",
        session_name=f"cm-p1-m1-a1b2c3d4",
        phase=phase,
        alert=alert,
        instances=[
            _instance_view(
                entry_id="qwen3.8-27b-uc-1m",
                name="Qwen3.8-27B 无审查版",
                kind=ModelKind.llm,
                served_name="qwen3.8-27b",
                state=inst_state,
            ),
            _instance_view(
                entry_id="qwen3-8b-fp8",
                name="Qwen3-8B FP8",
                kind=ModelKind.llm,
                served_name="qwen3-8b",
                state=inst_state,
            ),
        ],
        resources=None
        if phase == MachinePhase.ended
        else ResourcesView(
            vram_used_gib=82.4,
            vram_total_gib=96.0,
            ram_used_gib=41.2,
            ram_total_gib=180.0,
            disk_used_gib=56.8,
            disk_total_gib=235.0,
            cpu_percent=cpu_percent,
            cpu_cores=cpu_cores,
            at=_T0 - 5,
        ),
        idle=None
        if phase in {MachinePhase.releasing, MachinePhase.release_failed, MachinePhase.ended}
        else IdleView(minutes=30, idle_seconds=720.0, release_at=_T0 + 1080.0, busy=False),
        started_at=_T0 - 6120.0,
        data_at=_T0 - 5.0,
        ended_at=eff_ended_at,
        spend=SpendView(value=14.81, includes_others=includes_others, final=final_spend),
        release_error=release_error,
        ended=ended,
        **({"switch": switch} if switch is not None else {}),
    )


def _unmanaged_views(listed: list[Any]) -> list[UnmanagedView]:
    """The unmanaged rows of ACCOUNT_1's listed machines, each offered or not by the manager's own rule."""
    return [UnmanagedView(account=ACCOUNT_1, accelerator=a.accelerator, endpoint=a.endpoint,
                          takeover=offered(a.accelerator)) for a in listed]


def _unmanaged_todo(listed: list[Any]) -> TodoView:
    return TodoView(kind=TodoKind.unmanaged, anchor="#unmanaged",
                    message=unmanaged_todo_message(ACCOUNT_1, len(listed), [a.accelerator for a in listed]))


def _taken_machine() -> MachineView:
    """The record a take-over of the web A100 creates (manager/deploy.py take_over): no preset, the listed
    accelerator, deploying from its claim, and the inspection's facts (the measured card)."""
    return _machine_view(
        id=TAKEN_MACHINE_ID,
        preset_id=None,
        preset_name=TAKEOVER_NAME,
        index=0,
        account=ACCOUNT_1,
        gpu=WEB_A100.accelerator,
        session_name=f"cm-{TAKEN_MACHINE_ID}-0f1e2d3c",
        phase=MachinePhase.deploying,
        instances=[
            _instance_view(entry_id="qwen3.8-27b-uc-1m", name="Qwen3.8-27B 无审查版", kind=ModelKind.llm,
                           served_name="qwen3.8-27b", state=InstanceState.pending),
        ],
        started_at=_T0 - 40.0,
        data_at=None,
        spend=SpendView(value=0.0, includes_others=True, final=False),
        takeover=api_fixtures.taken_facts(_T0 - 60.0).view(),
    )


def build_all_fixtures() -> dict[str, StateView]:
    """Build every contract-validated UI state fixture."""
    cat = _sample_catalog()
    fixtures: dict[str, StateView] = {}

    # 1. empty
    fixtures["empty"] = _state(
        page_access=_PAGE_OFF,
        catalog=_sample_catalog(in_use=False),
        accounts=[],
        presets=[],
        machines=[],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.not_running, None, None),
                _route("qwen3.8-27b-official", RouteState.not_running, None, None),
                _route("qwen3-8b", RouteState.not_running, None, None),
            ]
        ),
    )

    # 2. alloc (503 retry waiting)
    fixtures["alloc"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a1_rate=0.0, a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.allocating)],
        machines=[
            _machine_view(
                id="p1-m1",
                preset_id="p1",
                preset_name="日常对话",
                index=0,
                account=ACCOUNT_1,
                gpu="G4",
                session_name="cm-p1-m1-a1b2c3d4",
                phase=MachinePhase.allocating,
                allocating=AllocatingView(
                    attempt=3, next_retry_at=_T0 + 161.0, deadline_at=_T0 + 6600.0,
                    wait_reason=AllocationWaitReason.no_capacity,
                ),
            )
        ],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.allocating),
                _route("qwen3-8b", RouteState.allocating),
            ]
        ),
    )

    # 3. deploy (step progress)
    fixtures["deploy"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.deploying)],
        machines=[
            _machine_view(
                id="p1-m1",
                preset_id="p1",
                preset_name="日常对话",
                index=0,
                account=ACCOUNT_1,
                gpu="G4",
                session_name="cm-p1-m1-a1b2c3d4",
                phase=MachinePhase.deploying,
                steps=[
                    StepView(key="install:vllm", label="安装 vLLM", state=StepState.done),
                    StepView(
                        key="download:qwen3.8-27b-uc-1m",
                        label="下载 Qwen3.8-27B 无审查版（31 GB）",
                        state=StepState.done,
                    ),
                    StepView(
                        key="download:qwen3-8b-fp8",
                        label="下载 Qwen3-8B FP8（10 GB）",
                        state=StepState.current,
                        progress="已下载 3.6 / 10.0 GB（36%）",
                    ),
                    StepView(
                        key="start:qwen3.8-27b-uc-1m",
                        label="启动 Qwen3.8-27B 无审查版",
                        state=StepState.pending,
                    ),
                    StepView(
                        key="start:qwen3-8b-fp8",
                        label="启动 Qwen3-8B FP8",
                        state=StepState.pending,
                    ),
                ],
                instances=[
                    _instance_view(
                        entry_id="qwen3.8-27b-uc-1m",
                        name="Qwen3.8-27B 无审查版",
                        kind=ModelKind.llm,
                        served_name="qwen3.8-27b",
                        state=InstanceState.pending,
                    ),
                    _instance_view(
                        entry_id="qwen3-8b-fp8",
                        name="Qwen3-8B FP8",
                        kind=ModelKind.llm,
                        served_name="qwen3-8b",
                        state=InstanceState.downloading,
                        progress="36%",
                    ),
                ],
                started_at=_T0 - 192.0,
                data_at=_T0 - 3.0,
                spend=SpendView(value=0.46, includes_others=False, final=False),
            )
        ],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.deploying),
                _route("qwen3-8b", RouteState.deploying),
            ]
        ),
    )

    # 4. run (includes a preset-bound machine + an ad-hoc tweaked deployment with preset_id=None)
    adhoc_img_machine = _machine_view(
        id="adhoc-m1-9f2a",
        preset_id=None,
        preset_name="生图测试（临时微调）",
        index=0,
        account=ACCOUNT_2,
        gpu="G4",
        session_name="cm-adhoc-m1-9f2a1024",
        phase=MachinePhase.running,
        instances=[
            _instance_view(
                entry_id="qwen-image-2.1-uc",
                name="Qwen-Image 2.1 无审查完整版",
                kind=ModelKind.image,
                served_name="qwen-image-2.1",
                state=InstanceState.ready,
                compute_backend="cuda",
                images_done=2,
                running=1,
                pending=2,
            )
        ],
        resources=ResourcesView(
            vram_used_gib=58.2,
            vram_total_gib=96.0,
            ram_used_gib=29.4,
            ram_total_gib=180.0,
            disk_used_gib=74.0,
            disk_total_gib=235.0,
            cpu_percent=26.5,
            cpu_cores=12,
            at=_T0 - 4.0,
        ),
        idle=IdleView(minutes=60, idle_seconds=0.0, release_at=None, busy=True),
        started_at=_T0 - 2280.0,
        data_at=_T0 - 4.0,
        spend=SpendView(value=4.12, includes_others=False, final=False),
    )
    fixtures["run"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a1_machines=1, a2_machines=1),
        presets=[_preset_running(PresetStatus.running), _preset_refused()],
        machines=[_running_machine(), adhoc_img_machine],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.available),
                _route("qwen3-8b", RouteState.available),
                _route(
                    "qwen-image-2.1",
                    RouteState.available,
                    "adhoc-m1-9f2a",
                    "机器 1 · G4 · a2***",
                    kind=ModelKind.image,
                ),
                _route("qwen3.8-27b-official", RouteState.not_running, None, None),
            ]
        ),
    )

    # 5. refuse
    fixtures["refuse"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a1_machines=0, a1_rate=0.0, a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.undeployed), _preset_refused()],
        machines=[],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.not_running, None, None),
                _route("qwen3-8b", RouteState.not_running, None, None),
            ]
        ),
    )

    # 6. low balance (remind + release)
    fixtures["low"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(
            a1_balance=18.20, a1_below=True, a2_balance=9.40, a2_below=True
        ),
        presets=[_preset_running(PresetStatus.releasing)],
        machines=[
            _running_machine(),
            _running_machine(
                machine_id="p2-m1",
                account=ACCOUNT_2,
                phase=MachinePhase.releasing,
            ),
        ],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.available),
                _route("qwen3.8-27b-official", RouteState.releasing, "p2-m1", "机器 2 · G4 · a2***"),
            ]
        ),
        todo=[
            TodoView(
                kind=TodoKind.low_balance,
                message="a2***@example.test 余额 9.40 低于阈值 10：按设置自动释放机器",
                anchor=account_anchor(ACCOUNT_2),
            ),
            TodoView(
                kind=TodoKind.low_balance,
                message="a1***@example.test 余额 18.20 低于阈值 20：按设置只提醒",
                anchor=account_anchor(ACCOUNT_1),
            ),
        ],
    )

    # 7. auth expired
    fixtures["auth"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(
            a1_auth=AuthStatus.reauth_required,
            a1_balance=None,
            a1_rate=None,
            a2_machines=0,
            a2_rate=0.0,
        ),
        presets=[_preset_running(PresetStatus.attention)],
        machines=[
            _running_machine(
                alert=MachineAlertView(
                    kind=MachineAlert.status_unknown,
                    message="账号授权已过期，读不到这台机器的状态；机器可能仍在运行并计费",
                )
            )
        ],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.available_unknown),
                _route("qwen3-8b", RouteState.available_unknown),
            ]
        ),
        todo=[
            TodoView(
                kind=TodoKind.reauth_required,
                message="a1***@example.test 授权已过期：机器可能仍在计费",
                anchor=account_anchor(ACCOUNT_1),
            )
        ],
    )

    # 8. release_failed
    fixtures["relfail"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.attention)],
        machines=[
            _running_machine(
                phase=MachinePhase.release_failed,
                release_error="upstream 502 Bad Gateway；会话仍在列表中",
            )
        ],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.release_failed),
                _route("qwen3-8b", RouteState.release_failed),
            ]
        ),
        todo=[
            TodoView(
                kind=TodoKind.release_failed,
                message="机器 1 释放失败：会话仍在列表中，请重试释放或手动断开",
                anchor="#m-p1-m1",
            )
        ],
    )

    # 9. catalog error (keeps last good catalog)
    cat_err = _sample_catalog(
        error=CatalogErrorView(
            reasons=[
                CatalogReasonView(
                    message="条目 qwen3-8b-fp8 缺少正数 disk_gib", line=23, entry="qwen3-8b-fp8"
                ),
                CatalogReasonView(
                    message="条目 qwen3-8b-fp8 的 revision 必须为 40 位小写十六进制提交哈希",
                    line=23,
                    entry="qwen3-8b-fp8",
                ),
            ]
        )
    )
    fixtures["catalog"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat_err,
        accounts=_sample_accounts(a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.running)],
        machines=[_running_machine()],
        gateway=_gateway([_route("qwen3.8-27b", RouteState.available)]),
        todo=[
            TodoView(
                kind=TodoKind.catalog_error,
                message="models.json 读取失败（第 23 行）：暂时不能新建、编辑或部署预设",
                anchor="#catalog",
            )
        ],
    )

    # 10. unmanaged machines (§11-2)
    fixtures["unmanaged"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a1_machines=0, a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.undeployed)],
        machines=[],
        gateway=_gateway([_route("qwen3.8-27b", RouteState.not_running, None, None)]),
        # the web-started A100 (offered for take-over) and a CPU runtime (not), as the manager lists them
        unmanaged=_unmanaged_views([WEB_A100, WEB_CPU]),
        todo=[_unmanaged_todo([WEB_A100, WEB_CPU])],
    )

    # 10b. the A100 just taken over: its record deploying with the measured hardware; the CPU runtime is
    # still unmanaged
    fixtures["takeover_running"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a1_machines=1, a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.undeployed)],
        machines=[_taken_machine()],
        gateway=_gateway([_route("qwen3.8-27b", RouteState.deploying, TAKEN_MACHINE_ID,
                                 machine_label(0, WEB_A100.accelerator, ACCOUNT_1))]),
        unmanaged=_unmanaged_views([WEB_CPU]),
        todo=[_unmanaged_todo([WEB_CPU])],
    )

    # 11. ended with final spend + includes_others + no-data_at ended_at-only ad-hoc sample
    fixtures["ended"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a1_machines=0, a1_rate=0.0, a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.undeployed)],
        machines=[
            _running_machine(
                phase=MachinePhase.ended,
                includes_others=True,
                final_spend=True,
                ended=EndedView(reason="idle"),
                ended_at=_T0 - 5.0,
            ),
            _machine_view(
                id="adhoc-m1-nodata",
                preset_id=None,
                preset_name="临时微调 · L4",
                index=0,
                account=ACCOUNT_2,
                gpu="L4",
                session_name="cm-adhoc-m1-nodata01",
                phase=MachinePhase.ended,
                instances=[
                    _instance_view(
                        entry_id="qwen3-8b-fp8",
                        name="Qwen3-8B FP8",
                        kind=ModelKind.llm,
                        served_name="qwen3-8b",
                        state=InstanceState.stopped,
                    )
                ],
                resources=None,
                idle=None,
                started_at=_T0 - 900.0,
                data_at=None,
                ended_at=_T0 - 600.0,
                spend=SpendView(value=0.18, includes_others=False, final=True),
                ended=EndedView(reason="user_stop"),
            ),
            _ended_old_plan_machine(),
        ],
        gateway=_gateway([_route("qwen3.8-27b", RouteState.not_running, None, None)]),
    )

    # 12. deploy failed (deterministic & non-deterministic) + alloc_failed (§11-2, N9)
    fixtures["failed"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.partial)],
        machines=[
            _machine_view(
                id="p1-m1",
                preset_id="p1",
                preset_name="日常对话",
                index=0,
                account=ACCOUNT_1,
                gpu="G4",
                session_name="cm-p1-m1-det00001",
                phase=MachinePhase.failed,
                failure=_failure(
                    "磁盘剩余 40 GB 小于所需 53 GB", MachinePhase.failed, deterministic=True, auto_release_at=_T0 + 25.0
                ),
            ),
            _machine_view(
                id="p1-m2",
                preset_id="p1",
                preset_name="日常对话",
                index=1,
                account=ACCOUNT_2,
                gpu="G4",
                session_name="cm-p1-m2-nondet02",
                phase=MachinePhase.failed,
                failure=_failure("vLLM 启动超时，30 分钟内未就绪", MachinePhase.failed, auto_release_at=_T0 + 1800.0),
            ),
            _machine_view(
                id="p2-m1",
                preset_id="p2",
                preset_name="备用",
                index=0,
                account=ACCOUNT_2,
                gpu="G4",
                session_name="cm-p2-m1-alloc003",
                phase=MachinePhase.alloc_failed,
                ended_at=_T0 - 120.0,
                failure=_failure(_COLAB_412, MachinePhase.alloc_failed),
            ),
        ],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.failed, "p1-m1", "机器 1 · G4 · a1***"),
                _route("qwen3-8b", RouteState.not_running, None, None),
            ]
        ),
        todo=[
            TodoView(
                kind=TodoKind.deploy_failed,
                message="机器 1 部署失败：磁盘剩余 40 GB 小于所需 53 GB",
                anchor="#m-p1-m1",
            ),
            TodoView(
                kind=TodoKind.alloc_failed,
                message=f"备用 机器 1 申请失败：{_COLAB_412}",
                anchor="#m-p2-m1",
            ),
        ],
    )

    # 13. alerts: forward_reconnecting + task_lost + vm_unreachable (§11-2)
    fixtures["alerts"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(),
        presets=[_preset_running(PresetStatus.attention)],
        machines=[
            _running_machine(
                machine_id="p1-m1",
                alert=MachineAlertView(
                    kind=MachineAlert.forward_reconnecting,
                    message="SSH 主连接断开，正在核实会话并重连转发",
                ),
            ),
            _running_machine(
                machine_id="p2-m1",
                account=ACCOUNT_2,
                alert=MachineAlertView(
                    kind=MachineAlert.task_lost,
                    message="VM 代理心跳超时超过 90 秒，不自动重拉，请停止并释放",
                ),
                switch=ActionView(allowed=False, reason=switch_rules.STALE),
            ),
            _running_machine(
                machine_id="p3-m1",
                account=ACCOUNT_2,
                alert=MachineAlertView(
                    kind=MachineAlert.vm_unreachable,
                    message="探测 VM 状态暂时失败，稍后重试",
                ),
            ),
            _running_machine(
                machine_id="adhoc-m1-sw01",
                preset_id=None,
                preset_name="对话（更换未进行）",
                alert=MachineAlertView(
                    kind=MachineAlert.switch_aborted,
                    message=switch_aborted_message(
                        f"旧模型 {switch_rules.SWITCH_STOP_WAIT_S:.0f} 秒内未停止（最后一次读取：状态文件属于部署 d1e2a3b4c5f60718，阶段 ready）"
                    ),
                ),
            ),
        ],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.reconnecting, "p1-m1", "机器 1 · G4 · a1***"),
                _route("qwen3-8b", RouteState.available, "p2-m1", "机器 2 · G4 · a2***"),
            ]
        ),
        todo=[
            TodoView(
                kind=TodoKind.task_lost,
                message="机器 2 任务丢失（心跳过期 >90s），请停止并释放",
                anchor="#m-p2-m1",
            )
        ],
    )

    # 14. image_deploy: ComfyUI 5-stage deployment (install/download/convert/start/smoke)
    img_preset_deploy = PresetView(
        id="p-img",
        name="生图与 4K 放大",
        idle_minutes=30,
        status=PresetStatus.deploying,
        machines=[
            PresetMachineView(
                index=0,
                account=ACCOUNT_1,
                gpu="G4",
                models=["qwen-image-2.1-uc"],
                machine_id="p-img-m1",
            )
        ],
        fit=FitView(
            ok=True,
            reasons=[],
            machines=[
                MachineFitView(
                    ok=True,
                    vram=VramFitView(need=20, have=96),
                    disk=DiskFitView(need=74, have=235, estimated=True),
                    reasons=[],
                )
            ],
        ),
        deploy=PresetDeployActionView(allowed=False, reason="所有机器都在运行中", starts=[]),
        edit=ActionView(allowed=False, reason="有未结束的机器，先停止"),
    )
    fixtures["image_deploy"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a1_machines=1, a2_machines=0),
        presets=[img_preset_deploy],
        machines=[
            _machine_view(
                id="p-img-m1",
                preset_id="p-img",
                preset_name="生图与 4K 放大",
                index=0,
                account=ACCOUNT_1,
                gpu="G4",
                session_name="cm-p-img-m1-img001",
                phase=MachinePhase.deploying,
                steps=[
                    StepView(key="install:comfyui", label="安装 ComfyUI", state=StepState.done),
                    StepView(
                        key="download:qwen-image-2.1-uc",
                        label="下载 Qwen-Image 2.1 无审查完整版",
                        state=StepState.done,
                        progress="已完成 7/7 份 · 51.5/51.5 GiB",
                    ),
                    StepView(
                        key="convert:qwen-image-2.1-uc",
                        label="转换 Qwen-Image 2.1 无审查完整版",
                        state=StepState.current,
                        progress="转换中 168/297 张量 · 57%",
                    ),
                    StepView(
                        key="start:qwen-image-2.1-uc",
                        label="启动 Qwen-Image 2.1 无审查完整版",
                        state=StepState.pending,
                    ),
                    StepView(
                        key="smoke:qwen-image-2.1-uc",
                        label="冒烟测试 Qwen-Image 2.1 无审查完整版",
                        state=StepState.pending,
                    ),
                ],
                instances=[
                    _instance_view(
                        entry_id="qwen-image-2.1-uc",
                        name="Qwen-Image 2.1 无审查完整版",
                        kind=ModelKind.image,
                        served_name="qwen-image-2.1",
                        state=InstanceState.downloading,
                        progress="转换中 168/297 张量 · 57%",
                    )
                ],
                resources=ResourcesView(
                    vram_used_gib=0.0,
                    vram_total_gib=96.0,
                    ram_used_gib=18.4,
                    ram_total_gib=180.0,
                    disk_used_gib=68.2,
                    disk_total_gib=235.0,
                    cpu_percent=78.0,
                    cpu_cores=12,
                    at=_T0 - 4.0,
                ),
                idle=IdleView(minutes=30, idle_seconds=None, release_at=None, busy=False),
                started_at=_T0 - 540.0,
                data_at=_T0 - 4.0,
                spend=SpendView(value=1.31, includes_others=False, final=False),
            )
        ],
        gateway=_gateway(
            [
                _route(
                    "qwen-image-2.1",
                    RouteState.deploying,
                    "p-img-m1",
                    "机器 1 · G4 · a1***",
                    kind=ModelKind.image,
                )
            ]
        ),
        todo=[],
    )

    # 15. image_run: running ComfyUI image + video (cuda + images_done) + fallback backend badge + not_serving ended
    img_preset_run = img_preset_deploy.model_copy(update={"status": PresetStatus.running})
    vid_preset_run = PresetView(
        id="p-vid",
        name="MiniMax H3 视频生成",
        idle_minutes=30,
        status=PresetStatus.running,
        machines=[
            PresetMachineView(
                index=0,
                account=ACCOUNT_2,
                gpu="G4",
                models=["minimax-h3"],
                machine_id="p-vid-m1",
            )
        ],
        fit=FitView(
            ok=True,
            reasons=[],
            machines=[
                MachineFitView(
                    ok=True,
                    vram=VramFitView(need=80.0, have=96.0),
                    disk=DiskFitView(need=83.0, have=235.0, estimated=True),
                    reasons=[],
                )
            ],
        ),
        deploy=PresetDeployActionView(allowed=False, reason="预设中所有机器均在运行", starts=[]),
        edit=ActionView(allowed=False, reason="运行中预设不可编辑"),
    )
    fixtures["image_run"] = _state(
        page_access=_PAGE_OFF,
        catalog=cat,
        accounts=_sample_accounts(a1_machines=2, a2_machines=1),
        presets=[img_preset_run, vid_preset_run],
        machines=[
            _machine_view(
                id="p-img-m1",
                preset_id="p-img",
                preset_name="生图与 4K 放大",
                index=0,
                account=ACCOUNT_1,
                gpu="G4",
                session_name="cm-p-img-m1-img001",
                phase=MachinePhase.running,
                steps=[
                    StepView(key="install:comfyui", label="安装 ComfyUI", state=StepState.done),
                    StepView(
                        key="download:qwen-image-2.1-uc",
                        label="下载 Qwen-Image 2.1 无审查完整版",
                        state=StepState.done,
                    ),
                    StepView(
                        key="convert:qwen-image-2.1-uc",
                        label="转换 Qwen-Image 2.1 无审查完整版",
                        state=StepState.done,
                    ),
                    StepView(
                        key="start:qwen-image-2.1-uc",
                        label="启动 Qwen-Image 2.1 无审查完整版",
                        state=StepState.done,
                    ),
                    StepView(
                        key="smoke:qwen-image-2.1-uc",
                        label="冒烟测试 Qwen-Image 2.1 无审查完整版",
                        state=StepState.done,
                    ),
                ],
                instances=[
                    _instance_view(
                        entry_id="qwen-image-2.1-uc",
                        name="Qwen-Image 2.1 无审查完整版",
                        kind=ModelKind.image,
                        served_name="qwen-image-2.1",
                        state=InstanceState.ready,
                        compute_backend="cuda",
                        images_done=4,
                    )
                ],
                resources=ResourcesView(
                    vram_used_gib=58.6,
                    vram_total_gib=96.0,
                    ram_used_gib=32.0,
                    ram_total_gib=180.0,
                    disk_used_gib=63.4,
                    disk_total_gib=235.0,
                    cpu_percent=24.5,
                    cpu_cores=12,
                    at=_T0 - 3.0,
                ),
                idle=IdleView(minutes=30, idle_seconds=180.0, release_at=_T0 + 1620.0, busy=False),
                started_at=_T0 - 2400.0,
                data_at=_T0 - 3.0,
                spend=SpendView(value=5.82, includes_others=False, final=False),
            ),
            _machine_view(
                id="p-vid-m1",
                preset_id="p-vid",
                preset_name="MiniMax H3 视频生成",
                index=0,
                account=ACCOUNT_2,
                gpu="G4",
                session_name="cm-p-vid-m1-vid001",
                phase=MachinePhase.running,
                steps=[
                    StepView(key="install:comfyui", label="安装 ComfyUI", state=StepState.done),
                    StepView(
                        key="download:minimax-h3",
                        label="下载 MiniMax H3 视频",
                        state=StepState.done,
                    ),
                    StepView(
                        key="start:minimax-h3",
                        label="启动 MiniMax H3 视频",
                        state=StepState.done,
                    ),
                    StepView(
                        key="smoke:minimax-h3",
                        label="冒烟测试 MiniMax H3 视频",
                        state=StepState.done,
                    ),
                ],
                instances=[
                    _instance_view(
                        listener_port=_SAMPLE_LISTENER_PORT + 2,
                        entry_id="minimax-h3",
                        name="MiniMax H3 视频",
                        kind=ModelKind.video,
                        served_name="minimax-h3",
                        state=InstanceState.ready,
                        compute_backend="cuda",
                        images_done=2,
                    )
                ],
                resources=ResourcesView(
                    vram_used_gib=76.2,
                    vram_total_gib=96.0,
                    ram_used_gib=44.0,
                    ram_total_gib=180.0,
                    disk_used_gib=78.5,
                    disk_total_gib=235.0,
                    cpu_percent=31.0,
                    cpu_cores=12,
                    at=_T0 - 2.0,
                ),
                idle=IdleView(minutes=30, idle_seconds=90.0, release_at=_T0 + 1710.0, busy=False),
                started_at=_T0 - 1800.0,
                data_at=_T0 - 2.0,
                spend=SpendView(value=4.35, includes_others=False, final=False),
            ),
            _machine_view(
                id="p-img-m2",
                preset_id="p-img",
                preset_name="生图与 4K 放大",
                index=1,
                account=ACCOUNT_1,
                gpu="G4",
                session_name="cm-p-img-m2-img002",
                phase=MachinePhase.ended,
                instances=[
                    _instance_view(
                        entry_id="qwen-image-2.1-uc",
                        name="Qwen-Image 2.1 无审查完整版",
                        kind=ModelKind.image,
                        served_name="qwen-image-2.1",
                        state=InstanceState.stopped,
                        compute_backend="triton",
                        images_done=1,
                    )
                ],
                started_at=_T0 - 7200.0,
                data_at=_T0 - 3600.0,
                ended_at=_T0 - 3600.0,
                spend=SpendView(value=8.71, includes_others=True, final=True),
                ended=EndedView(reason="not_serving"),
            ),
        ],
        gateway=_gateway(
            [
                _route(
                    "qwen-image-2.1",
                    RouteState.available,
                    "p-img-m1",
                    "机器 1 · G4 · a1***",
                    kind=ModelKind.image,
                ),
                _route(
                    "minimax-h3",
                    RouteState.available,
                    "p-vid-m1",
                    "机器 1 · G4 · a2***",
                    kind=ModelKind.video,
                ),
                _route("qwen3.8-27b", RouteState.not_running, None, None, kind=ModelKind.llm),
            ]
        ),
        todo=[],
    )

    fixtures.update(_generate_states(fixtures["image_run"]))
    fixtures.update(_local_states(fixtures["gen_ready"]))
    fixtures.update(_page_access_states(fixtures["run"]))
    fixtures.update(_switch_states(fixtures["run"]))
    fixtures["multi"] = _multi_state(fixtures["run"])
    fixtures["alloc_network"] = _waiting_for(fixtures["alloc"], AllocationWaitReason.network)
    fixtures["alloc_stopped"] = _stopped_while_requested(fixtures["alloc"])
    fixtures["alloc_stopped_unconfirmed"] = _stopped_while_requested(fixtures["alloc"], unconfirmed=True)
    return fixtures


# The `multi` state: a second image machine (an A100 in the high-memory shape) serves the run state's image model under
# its first numbered name; a preset for a third one checks under the next; ACCOUNT_2 has a cap of its own.
MULTI_MACHINE_ID = "adhoc-m1-hm02"
MULTI_PRESET_ID = "p-more-img"
IMAGE_ENTRY = "qwen-image-2.1-uc"


def _multi_state(run: StateView) -> StateView:
    base = next(m for m in run.catalog.models if m.id == IMAGE_ENTRY).served_name
    image = next(m for m in run.machines if any(i.entry_id == IMAGE_ENTRY for i in m.instances))
    second = image.model_copy(deep=True, update={
        "id": MULTI_MACHINE_ID, "account": ACCOUNT_1, "gpu": "A100", "high_mem": True, "session_name": "cm-adhoc-m1-hm02a1b2",
        "label": machine_label(0, "A100", ACCOUNT_1), "preset_name": "生图第二台", "started_at": _T0 - 600.0,
    })
    second.instances[0].served_name = f"{base}-2"
    second.resources = second.resources.model_copy(update={"vram_used_gib": 21.4, "vram_total_gib": 40.0, "ram_total_gib": 167.0})
    fit = _ok_fit(vram_need=20, disk_need=76)
    fit.machines[0].vram.have = 40.0
    fit.machines[0].served_names = {IMAGE_ENTRY: f"{base}-3"}
    preset = PresetView(
        id=MULTI_PRESET_ID, name="再开一台生图", idle_minutes=30, status=PresetStatus.undeployed,
        machines=[PresetMachineView(index=0, account=ACCOUNT_1, gpu="A100", models=[IMAGE_ENTRY], high_mem=True)],
        fit=fit, deploy=PresetDeployActionView(allowed=True, reason=None, starts=[0]), edit=ActionView(allowed=True),
    )
    routes = [*run.gateway.routes]
    at = next(i for i, r in enumerate(routes) if r.served_name == base) + 1
    routes.insert(at, _route(f"{base}-2", RouteState.available, MULTI_MACHINE_ID, second.label, kind=ModelKind.image))
    return run.model_copy(deep=True, update={
        "accounts": _sample_accounts(a1_machines=2, a2_machines=1, a2_max_machines=2),
        "presets": [preset, *run.presets],
        "machines": [*run.machines, second],
        "gateway": run.gateway.model_copy(update={"routes": routes}),
    })


def _stopped_while_requested(alloc: StateView, *, unconfirmed: bool = False) -> StateView:
    """`alloc` with its machine stopped while still being requested, as the deploy layer shows it until the
    record ends: releasing, never started (started_at null), no reason yet (the stop's reason is written when
    the record ends). First while its allocation finishes (its last `allocating` kept); `unconfirmed`: after the
    allocation's end look could not read the account (`allocating` cleared, the warning as its failure)."""
    state = alloc.model_copy(deep=True)
    machine = state.machines[0]
    machine.phase = MachinePhase.releasing
    machine.switch = ActionView(allowed=False, reason=switch_rules.RELEASING)
    if unconfirmed:
        machine.allocating = None
        machine.failure = _failure(
            "用户取消申请；结束时无法查询账号（('Connection aborted.', ConnectionResetError(54, "
            "'Connection reset by peer'))），账号下可能有一台未受管理的机器",
            MachinePhase.releasing,
        )
    state.presets = [_preset_running(PresetStatus.releasing)]
    state.gateway = _gateway([_route("qwen3.8-27b", RouteState.releasing), _route("qwen3-8b", RouteState.releasing)])
    return state


def _waiting_for(alloc: StateView, reason: AllocationWaitReason) -> StateView:
    """`alloc` with its machine waiting for the next attempt for another reason than no capacity."""
    state = alloc.model_copy(deep=True)
    machine = state.machines[0]
    assert machine.allocating is not None
    machine.allocating = machine.allocating.model_copy(update={"wait_reason": reason})
    return state


# 更换模型 of the `run` machines: p1-m1 to SWITCH_TO under SWITCH_NAME (api_fixtures switch_fit_ok), the image
# machine to the video model.
_CHAT_FROM = ["Qwen3.8-27B 无审查版", "Qwen3-8B FP8"]
_CHAT_TO = ["Qwen3.8-27B 无审查版（512K）", "Qwen3-8B FP8"]


def _switched_chat(chat: MachineView) -> None:
    """p1-m1 once its switch moved to the new deployment: detached from its preset under the dialog's name, the
    new instances, idle release 0 until they are ready; the VM, its spend and its last measurement kept."""
    chat.preset_id = None
    chat.preset_name = SWITCH_NAME
    chat.instances = [
        _instance_view(entry_id="qwen3.8-27b-uc-512k", name=_CHAT_TO[0], kind=ModelKind.llm,
                       served_name="qwen3.8-27b-512k", state=InstanceState.downloading),
        _instance_view(entry_id="qwen3-8b-fp8", name=_CHAT_TO[1], kind=ModelKind.llm,
                       served_name="qwen3-8b", state=InstanceState.pending),
    ]
    chat.idle = IdleView(minutes=0, idle_seconds=None, release_at=None, busy=False)


def _switch_states(run: StateView) -> dict[str, StateView]:
    """更换模型 (README §3): `switching` — p1-m1 deploying its new models, the image machine still stopping its
    old one; `switch_failed` — p1-m1's new agent ran and a model failed, the image machine's new deployment
    failed before its agent ran; both kept billing, each may switch again or be stopped."""
    switching = run.model_copy(deep=True)
    chat, image = switching.machines
    _switched_chat(chat)
    chat.phase = MachinePhase.deploying
    chat.switch = ActionView(allowed=False, reason=switch_rules.SWITCHING)
    chat.switching = SwitchView(from_models=_CHAT_FROM, to_models=_CHAT_TO, step=SwitchStep.deploying,
                                started_at=_T0 - 95.0, idle_minutes=30)
    chat.steps = [
        StepView(key="install:vllm", label="安装 vLLM", state=StepState.done),
        StepView(key="download:qwen3.8-27b-uc-512k", label="下载 Qwen3.8-27B 无审查版（512K）", state=StepState.current,
                 progress="已下载 8.1 / 31.0 GB（26%）"),
        StepView(key="download:qwen3-8b-fp8", label="下载 Qwen3-8B FP8", state=StepState.pending),
        StepView(key="start:qwen3.8-27b-uc-512k", label="启动 Qwen3.8-27B 无审查版（512K）", state=StepState.pending),
        StepView(key="start:qwen3-8b-fp8", label="启动 Qwen3-8B FP8", state=StepState.pending),
    ]
    not_ready = not_ready_text(RouteState.deploying)
    image.phase = MachinePhase.deploying
    image.switch = ActionView(allowed=False, reason=switch_rules.SWITCHING)
    image.switching = SwitchView(from_models=["Qwen-Image 2.1 无审查完整版"], to_models=["MiniMax H3 视频"],
                                 step=SwitchStep.stopping, started_at=_T0 - 8.0, idle_minutes=60)
    for inst in image.instances:
        inst.generate = ActionView(allowed=False, reason=not_ready)
        inst.comfy_ui = ComfyUiView(port=_SAMPLE_LISTENER_PORT, allowed=False, reason=not_ready)
    switching.presets = [_preset_running(PresetStatus.undeployed), _preset_refused()]
    switching.gateway = _gateway([
        _route("qwen3.8-27b-512k", RouteState.deploying),
        _route("qwen3-8b", RouteState.deploying),
        _route("qwen-image-2.1", RouteState.deploying, "adhoc-m1-9f2a", "机器 1 · G4 · a2***", kind=ModelKind.image),
        _route("qwen3.8-27b", RouteState.not_running, None, None),
        _route("qwen3.8-27b-official", RouteState.not_running, None, None),
    ])

    failed = run.model_copy(deep=True)
    chat, image = failed.machines
    _switched_chat(chat)
    chat.phase = MachinePhase.failed
    crashed = "实例 qwen3.8-27b-uc-512k 进程提前退出（退出码 1）"
    chat.instances[0].state = InstanceState.failed
    chat.instances[0].error = crashed
    chat.instances[1].state = InstanceState.ready
    chat.steps = [
        StepView(key="install:vllm", label="安装 vLLM", state=StepState.done),
        StepView(key="download:qwen3.8-27b-uc-512k", label="下载 Qwen3.8-27B 无审查版（512K）", state=StepState.done),
        StepView(key="download:qwen3-8b-fp8", label="下载 Qwen3-8B FP8", state=StepState.done),
        StepView(key="start:qwen3.8-27b-uc-512k", label="启动 Qwen3.8-27B 无审查版（512K）", state=StepState.failed),
        StepView(key="start:qwen3-8b-fp8", label="启动 Qwen3-8B FP8", state=StepState.pending),
    ]
    chat.failure = _failure(f"{crashed}（{SWITCH_KEPT_AGENT}）", MachinePhase.failed, kind=FailureKind.switch)
    chat.switch_defaults = SwitchDefaultsView(name=SWITCH_NAME, idle_minutes=30,
                                              models=["qwen3.8-27b-uc-512k", "qwen3-8b-fp8"])  # its switch's request
    image.preset_name = "视频（更换后）"
    image.phase = MachinePhase.failed
    image.instances = [
        _instance_view(entry_id="minimax-h3", name="MiniMax H3 视频", kind=ModelKind.video, served_name="minimax-h3",
                       state=InstanceState.pending, generate=ActionView(allowed=False, reason=not_ready_text(RouteState.failed)),
                       comfy_ui=ComfyUiView(port=None, allowed=False, reason=not_ready_text(RouteState.failed))),
    ]
    image.idle = IdleView(minutes=0, idle_seconds=None, release_at=None, busy=False)
    image.failure = _failure(
        "初始化 VM 失败：远端 agent 3 次启动均未运行，最后一次：120 秒内状态文件未出现"
        f"（{NO_AGENT_ON_VM}，{SWITCH_KEPT}）",
        MachinePhase.failed, kind=FailureKind.switch,
    )
    image.switch_defaults = SwitchDefaultsView(name="视频（更换后）", idle_minutes=60, models=["minimax-h3"])
    failed.presets = [_preset_running(PresetStatus.undeployed), _preset_refused()]
    failed.gateway = _gateway([
        _route("qwen3.8-27b-512k", RouteState.failed),
        _route("qwen3-8b", RouteState.failed),
        _route("minimax-h3", RouteState.failed, "adhoc-m1-9f2a", "机器 1 · G4 · a2***", kind=ModelKind.video),
        _route("qwen3.8-27b", RouteState.not_running, None, None),
    ])
    failed.todo = [
        TodoView(kind=TodoKind.switch_failed, message=f"机器 1 更换模型失败：{m.failure.message}", anchor=f"#m-{m.id}")
        for m in failed.machines
        if m.failure is not None
    ]
    return {"switching": switching, "switch_failed": failed}


def _page_access_states(run: StateView) -> dict[str, StateView]:
    """局域网访问管理页 on: with the page's LAN URL (lan_on), and on while the Mac's address is not a private one,
    so no page URL is offered while the gateway still shows that address (lan_on_noaddr)."""
    on = run.model_copy(deep=True)
    on.page_access = PageAccessView(lan_enabled=True, lan_url=f"http://{_LAN_IP}:{_PAGE_PORT}")
    no_addr = run.model_copy(deep=True)
    no_addr.page_access = PageAccessView(lan_enabled=True, lan_url=None)
    shared = "http://100.64.0.20:8000"  # e.g. a carrier-NAT or VPN address: the admission rule never serves it
    no_addr.gateway = no_addr.gateway.model_copy(update={"lan_url": shared, "base_urls": _base_urls(shared)})
    return {"lan_on": on, "lan_on_noaddr": no_addr}


# The failure recorded when a stored plan names a bundled custom node that no longer exists; the cause is
# vm.collect_comfy_bundle_files' error, with the path shown relative here (the manager shows it absolute).
OLD_PLAN_FAILURE = unbuildable_plan_message(FileNotFoundError("custom_node 源码目录不存在：comfy_assets/custom_nodes/h3_router"))


def _ended_old_plan_machine() -> MachineView:
    """Released through the stop path right after the stored plan could not be bundled (nothing uploaded)."""
    return _machine_view(
        id="p-vid-old-m1",
        preset_id=None,
        preset_name="旧计划 · G4",
        index=0,
        account=ACCOUNT_2,
        gpu="G4",
        session_name="cm-p-vid-old-m1-old001",
        phase=MachinePhase.ended,
        instances=[
            _instance_view(
                entry_id="minimax-h3", name="MiniMax H3 视频", kind=ModelKind.video,
                served_name="minimax-h3", state=InstanceState.stopped,
            )
        ],
        resources=None,
        idle=None,
        started_at=_T0 - 400.0,
        data_at=None,
        ended_at=_T0 - 380.0,
        spend=SpendView(value=0.02, includes_others=False, final=True),
        ended=EndedView(reason="deterministic_failure"),
        failure=_failure(OLD_PLAN_FAILURE, MachinePhase.ended, deterministic=True),
    )


def _generate_states(image_run: StateView) -> dict[str, StateView]:
    """生成: the image_run machines with queues (gen_ready), with the three not-offered reasons on
    forwardable instances (gen_reasons), and with the image instance no longer forwardable (gen_lost,
    the state a running job loses its model in); a not-ready instance is image_deploy."""
    ready = image_run.model_copy(deep=True)
    image, video = ready.machines[0].instances[0], ready.machines[1].instances[0]
    image.running, image.pending = 1, 2
    video.running, video.pending = 0, 0

    reasons = image_run.model_copy(deep=True)
    for machine, reason in zip(reasons.machines[:2], (OLD_DEPLOYMENT, WORKFLOW_UPDATED)):
        machine.instances[0].generate = ActionView(allowed=False, reason=reason)
        machine.instances[0].running, machine.instances[0].pending = 0, 0
    third = reasons.machines[0].model_copy(deep=True)
    third.id, third.index, third.preset_id, third.preset_name = "adhoc-img-m1", 1, None, "临时生图"
    third.label = machine_label(third.index, third.gpu, third.account)
    third.session_name = "cm-adhoc-img-m1-img002"
    inst = third.instances[0]
    inst.entry_id, inst.name, inst.served_name = "custom-image", "自定义图像模型", "custom-image"
    inst.generate = ActionView(allowed=False, reason=NO_ENTRY_WORKFLOW)
    inst.comfy_ui = ComfyUiView(port=_SAMPLE_LISTENER_PORT + 1, allowed=True)
    reasons.machines.insert(2, third)

    # gen_lost: gen_ready after the image machine's forward dropped (still listed, no longer offered).
    lost = ready.model_copy(deep=True)
    machine = lost.machines[0]
    machine.alert = MachineAlertView(kind=MachineAlert.forward_reconnecting, message="SSH 主连接断开，正在核实会话并重连转发")
    gone = not_ready_text(derive_route_state(machine.phase, machine.alert.kind, machine.instances[0].state, True))
    machine.instances[0].generate = ActionView(allowed=False, reason=gone)
    # its listener stays and answers 503 until the forward is back (ComfyUiListeners.view keeps the port)
    machine.instances[0].comfy_ui = ComfyUiView(port=_SAMPLE_LISTENER_PORT, allowed=False, reason=gone)
    return {"gen_ready": ready, "gen_reasons": reasons, "gen_lost": lost}


def _local_states(ready: StateView) -> dict[str, StateView]:
    """生成 with the local ComfyUI in each state its view has (api_fixtures.local_views): the cloud machines of
    `ready` stay listed beside it."""
    out = {}
    for name, view in api_fixtures.local_views().items():
        state = ready.model_copy(deep=True)
        state.local_comfy = view
        out[f"local_{name}"] = state
    return out


def render_fixture(state: StateView) -> str:
    # Validate round-trip through StateView before emitting JSON.
    validated = StateView.model_validate(state.model_dump(mode="json"))
    return json.dumps(validated.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def _render_payload(payload: Any) -> str:
    doc = payload.model_dump(mode="json") if isinstance(payload, BaseModel) else payload
    return json.dumps(doc, ensure_ascii=False, indent=2) + "\n"


def _fixture_sets(project_root: Path) -> list[tuple[str, dict[str, str]]]:
    """(folder under tests/fixtures, file stem -> exact text) for every fixture the gate verifies."""
    return [
        ("states", {name: render_fixture(state) for name, state in build_all_fixtures().items()}),
        ("catalog", {name: _render_payload(p) for name, p in api_fixtures.build_catalog_fixtures(project_root).items()}),
        ("generate", {name: _render_payload(p) for name, p in api_fixtures.build_generate_fixtures(project_root, _T0).items()}),
        ("takeover", {name: _render_payload(p) for name, p in api_fixtures.build_takeover_fixtures(
            project_root, _T0, balance=_sample_accounts()[0].balance).items()}),
        ("switch", {name: _render_payload(p) for name, p in api_fixtures.build_switch_fixtures(
            project_root, balance=_sample_accounts()[0].balance).items()}),
    ]


def write_fixtures(project_root: Path) -> list[Path]:
    written: list[Path] = []
    for folder, texts in _fixture_sets(project_root):
        out_dir = project_root / "tests" / "fixtures" / folder
        out_dir.mkdir(parents=True, exist_ok=True)
        for existing in sorted(out_dir.glob("*.json")):
            if existing.stem not in texts:
                existing.unlink()
        for name, text in sorted(texts.items()):
            path = out_dir / f"{name}.json"
            path.write_text(text, encoding="utf-8")
            written.append(path)
    return written


def verify_fixtures(project_root: Path) -> tuple[list[str], dict[str, int]]:
    """Drift and file-set errors, and how many fixtures each folder holds."""
    errors: list[str] = []
    counts: dict[str, int] = {}
    for folder, texts in _fixture_sets(project_root):
        counts[folder] = len(texts)
        out_dir = project_root / "tests" / "fixtures" / folder
        if not out_dir.is_dir():
            errors.append(f"missing fixtures directory: {out_dir}")
            continue
        actual = {p.stem for p in out_dir.glob("*.json")}
        errors += [f"unexpected fixture file: tests/fixtures/{folder}/{n}.json" for n in sorted(actual - set(texts))]
        errors += [f"missing fixture file: tests/fixtures/{folder}/{n}.json" for n in sorted(set(texts) - actual)]
        for name, text in sorted(texts.items()):
            path = out_dir / f"{name}.json"
            if path.is_file() and path.read_text(encoding="utf-8") != text:
                errors.append(f"fixture drift in tests/fixtures/{folder}/{name}.json (run scripts/gate.py --write-fixtures)")
    return errors, counts
