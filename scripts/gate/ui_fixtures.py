"""Generate and verify UI state fixtures from the authoritative StateView contract."""

from __future__ import annotations

import json
from pathlib import Path

from manager.contract import (
    AccountGpuView,
    AccountView,
    AllocatingView,
    AuthStatus,
    BaseUrlsView,
    CatalogErrorView,
    CatalogModelView,
    CatalogView,
    DiskFitView,
    EndedView,
    EngineName,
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
    PresetDeployActionView,
    PresetEditActionView,
    PresetMachineView,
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
    ThresholdAction,
    TodoKind,
    TodoView,
    UnmanagedView,
    VramFitView,
)

# Deterministic synthetic timestamp (2026-11-23T08:00:00Z) for reproducible fixtures.
_T0 = 1795420800.0
_LAN_URL = "http://192.0.2.20:8000"
_LOCAL_URL = "http://127.0.0.1:8000"
_KEY_MASKED = "sk-colab-••••••••••••••••3f9a"


def _base_urls() -> BaseUrlsView:
    return BaseUrlsView(
        llm=f"{_LAN_URL}{ROUTE_PREFIX[ModelKind.llm]}",
        image=f"{_LAN_URL}{ROUTE_PREFIX[ModelKind.image]}",
        video=f"{_LAN_URL}{ROUTE_PREFIX[ModelKind.video]}",
    )


def _sample_catalog(error: CatalogErrorView | None = None) -> CatalogView:
    return CatalogView(
        path="models.json",
        error=error,
        gpus=[
            GpuView(id="G4", vram_gib=96, disk_gib=235, disk_estimated=True),
            GpuView(id="A100", vram_gib=40, disk_gib=235, disk_estimated=False),
            GpuView(id="L4", vram_gib=22, disk_gib=166, disk_estimated=True),
            GpuView(id="T4", vram_gib=15, disk_gib=78, disk_estimated=True),
            GpuView(id="H100", vram_gib=80, disk_gib=166, disk_estimated=True),
        ],
        models=[
            CatalogModelView(
                id="qwen3.8-27b-uc-1m",
                name="Qwen3.8-27B 无审查版",
                kind=ModelKind.llm,
                engine=EngineName.vllm,
                served_name="qwen3.8-27b",
                route_prefix=ROUTE_PREFIX[ModelKind.llm],
                vram_gib=65,
                disk_gib=31,
                note="1M 上下文",
            ),
            CatalogModelView(
                id="qwen3.8-27b-official-1m",
                name="Qwen3.8-27B 官方版",
                kind=ModelKind.llm,
                engine=EngineName.vllm,
                served_name="qwen3.8-27b-official",
                route_prefix=ROUTE_PREFIX[ModelKind.llm],
                vram_gib=65,
                disk_gib=31,
                note="1M 上下文",
            ),
            CatalogModelView(
                id="qwen3-8b-fp8",
                name="Qwen3-8B FP8",
                kind=ModelKind.llm,
                engine=EngineName.vllm,
                served_name="qwen3-8b",
                route_prefix=ROUTE_PREFIX[ModelKind.llm],
                vram_gib=18,
                disk_gib=10,
                note="官方 FP8 小模型",
            ),
            CatalogModelView(
                id="qwen-image-2.1-uc",
                name="Qwen-Image 2.1 无审查完整版",
                kind=ModelKind.image,
                engine=EngineName.comfyui,
                served_name="qwen-image-2.1",
                route_prefix=ROUTE_PREFIX[ModelKind.image],
                vram_gib=60,
                disk_gib=66,
                note="多参考图编辑（最多 10 张）· 原生 2K · 带 4K 放大",
            ),
            CatalogModelView(
                id="minimax-h3",
                name="MiniMax H3 视频",
                kind=ModelKind.video,
                engine=EngineName.comfyui,
                served_name="minimax-h3",
                route_prefix=ROUTE_PREFIX[ModelKind.video],
                vram_gib=80,
                disk_gib=75,
                note="T2V / I2V / 首尾帧 / 参考生视频 · 带 2× 潜空间放大与音轨",
            ),
        ],
        max_machines_per_account=2,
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
            email_masked="a1***@example.test",
            email="acct1@example.test",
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
            email_masked="a2***@example.test",
            email="acct2@example.test",
            auth=AuthStatus.ok,
            balance=a2_balance,
            rate_hourly=a2_rate,
            hours_left=a2_hours,
            threshold=10.0,
            action=ThresholdAction.release,
            below_threshold=a2_below,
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
                account="acct1@example.test",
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
        edit=PresetEditActionView(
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
                account="acct1@example.test",
                gpu="G4",
                models=["qwen3.8-27b-uc-1m", "qwen3.8-27b-official-1m"],
            ),
            PresetMachineView(
                index=1,
                account="acct2@example.test",
                gpu="A100",
                models=["qwen3-8b-fp8"],
            ),
        ],
        fit=fit,
        deploy=PresetDeployActionView(allowed=False, reason=r_vram.message, starts=[]),
        edit=PresetEditActionView(allowed=True),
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
    account: str = "acct1@example.test",
    phase: MachinePhase = MachinePhase.running,
    alert: MachineAlertView | None = None,
    includes_others: bool = False,
    final_spend: bool = False,
    release_error: str | None = None,
    ended: EndedView | None = None,
    ended_at: float | None = None,
    cpu_percent: float | None = 18.0,
    cpu_cores: int | None = 12,
) -> MachineView:
    inst_state = (
        InstanceState.unknown
        if alert and alert.kind == MachineAlert.status_unknown
        else (InstanceState.stopped if phase in {MachinePhase.releasing, MachinePhase.release_failed, MachinePhase.ended} else InstanceState.ready)
    )
    eff_ended_at = (_T0 - 5.0) if (phase == MachinePhase.ended and ended_at is None) else ended_at
    return MachineView(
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
            InstanceView(
                entry_id="qwen3.8-27b-uc-1m",
                name="Qwen3.8-27B 无审查版",
                kind=ModelKind.llm,
                served_name="qwen3.8-27b",
                state=inst_state,
            ),
            InstanceView(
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
    )


def build_all_fixtures() -> dict[str, StateView]:
    """Build all 13 contract-validated UI fixtures (9 template + 4 extended states)."""
    cat = _sample_catalog()
    fixtures: dict[str, StateView] = {}

    # 1. empty
    fixtures["empty"] = StateView(
        catalog=cat,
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
    fixtures["alloc"] = StateView(
        catalog=cat,
        accounts=_sample_accounts(a1_rate=0.0, a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.allocating)],
        machines=[
            MachineView(
                id="p1-m1",
                preset_id="p1",
                preset_name="日常对话",
                index=0,
                account="acct1@example.test",
                gpu="G4",
                session_name="cm-p1-m1-a1b2c3d4",
                phase=MachinePhase.allocating,
                allocating=AllocatingView(
                    attempt=3, next_retry_at=_T0 + 161.0, deadline_at=_T0 + 6600.0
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
    fixtures["deploy"] = StateView(
        catalog=cat,
        accounts=_sample_accounts(a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.deploying)],
        machines=[
            MachineView(
                id="p1-m1",
                preset_id="p1",
                preset_name="日常对话",
                index=0,
                account="acct1@example.test",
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
                    InstanceView(
                        entry_id="qwen3.8-27b-uc-1m",
                        name="Qwen3.8-27B 无审查版",
                        kind=ModelKind.llm,
                        served_name="qwen3.8-27b",
                        state=InstanceState.pending,
                    ),
                    InstanceView(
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
    adhoc_img_machine = MachineView(
        id="adhoc-m1-9f2a",
        preset_id=None,
        preset_name="生图测试（临时微调）",
        index=0,
        account="acct2@example.test",
        gpu="G4",
        session_name="cm-adhoc-m1-9f2a1024",
        phase=MachinePhase.running,
        instances=[
            InstanceView(
                entry_id="qwen-image-2.1-uc",
                name="Qwen-Image 2.1 无审查完整版",
                kind=ModelKind.image,
                served_name="qwen-image-2.1",
                state=InstanceState.ready,
                compute_backend="cuda",
                images_done=2,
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
        idle=IdleView(minutes=60, idle_seconds=180.0, release_at=_T0 + 3420.0, busy=False),
        started_at=_T0 - 2280.0,
        data_at=_T0 - 4.0,
        spend=SpendView(value=4.12, includes_others=False, final=False),
    )
    fixtures["run"] = StateView(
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
    fixtures["refuse"] = StateView(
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
    fixtures["low"] = StateView(
        catalog=cat,
        accounts=_sample_accounts(
            a1_balance=18.20, a1_below=True, a2_balance=9.40, a2_below=True
        ),
        presets=[_preset_running(PresetStatus.releasing)],
        machines=[
            _running_machine(),
            _running_machine(
                machine_id="p2-m1",
                account="acct2@example.test",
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
                anchor="#acct-acct2",
            ),
            TodoView(
                kind=TodoKind.low_balance,
                message="a1***@example.test 余额 18.20 低于阈值 20：按设置只提醒",
                anchor="#acct-acct1",
            ),
        ],
    )

    # 7. auth expired
    fixtures["auth"] = StateView(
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
                anchor="#acct-acct1",
            )
        ],
    )

    # 8. release_failed
    fixtures["relfail"] = StateView(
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
            message="条目 qwen3-8b-fp8 缺少 disk_gib", line=23, entry="qwen3-8b-fp8"
        )
    )
    fixtures["catalog"] = StateView(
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
    fixtures["unmanaged"] = StateView(
        catalog=cat,
        accounts=_sample_accounts(a1_machines=0, a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.undeployed)],
        machines=[],
        gateway=_gateway([_route("qwen3.8-27b", RouteState.not_running, None, None)]),
        unmanaged=[
            UnmanagedView(
                account="acct1@example.test",
                accelerator="G4",
                endpoint="m-s-unmanaged01",
            )
        ],
        todo=[
            TodoView(
                kind=TodoKind.unmanaged,
                message="a1***@example.test 存在 1 台未受管理机器（G4），可能仍在计费",
                anchor="#unmanaged",
            )
        ],
    )

    # 11. ended with final spend + includes_others + no-data_at ended_at-only ad-hoc sample
    fixtures["ended"] = StateView(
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
            MachineView(
                id="adhoc-m1-nodata",
                preset_id=None,
                preset_name="临时微调 · L4",
                index=0,
                account="acct2@example.test",
                gpu="L4",
                session_name="cm-adhoc-m1-nodata01",
                phase=MachinePhase.ended,
                instances=[
                    InstanceView(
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
        ],
        gateway=_gateway([_route("qwen3.8-27b", RouteState.not_running, None, None)]),
    )

    # 12. deploy failed (deterministic & non-deterministic) + alloc_failed (§11-2, N9)
    fixtures["failed"] = StateView(
        catalog=cat,
        accounts=_sample_accounts(a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.partial)],
        machines=[
            MachineView(
                id="p1-m1",
                preset_id="p1",
                preset_name="日常对话",
                index=0,
                account="acct1@example.test",
                gpu="G4",
                session_name="cm-p1-m1-det00001",
                phase=MachinePhase.failed,
                failure=FailureView(
                    message="磁盘剩余 40 GB 小于所需 53 GB",
                    deterministic=True,
                    auto_release_at=_T0 + 25.0,
                ),
            ),
            MachineView(
                id="p1-m2",
                preset_id="p1",
                preset_name="日常对话",
                index=1,
                account="acct2@example.test",
                gpu="G4",
                session_name="cm-p1-m2-nondet02",
                phase=MachinePhase.failed,
                failure=FailureView(
                    message="vLLM 启动超时，30 分钟内未就绪",
                    deterministic=False,
                    auto_release_at=_T0 + 1800.0,
                ),
            ),
            MachineView(
                id="p2-m1",
                preset_id="p2",
                preset_name="备用",
                index=0,
                account="acct2@example.test",
                gpu="G4",
                session_name="cm-p2-m1-alloc003",
                phase=MachinePhase.alloc_failed,
                ended_at=_T0 - 120.0,
                failure=FailureView(message="412 TooManyAssignments：该账号会话数达上限"),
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
                message="备用 机器 1 申请失败：412 TooManyAssignments",
                anchor="#m-p2-m1",
            ),
        ],
    )

    # 13. alerts: forward_reconnecting + task_lost + vm_unreachable (§11-2)
    fixtures["alerts"] = StateView(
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
                account="acct2@example.test",
                alert=MachineAlertView(
                    kind=MachineAlert.task_lost,
                    message="VM 代理心跳超时超过 90 秒，不自动重拉，请停止并释放",
                ),
            ),
            _running_machine(
                machine_id="p3-m1",
                account="acct2@example.test",
                alert=MachineAlertView(
                    kind=MachineAlert.vm_unreachable,
                    message="探测 VM 状态暂时失败，稍后重试",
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
                account="acct1@example.test",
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
                    vram=VramFitView(need=60, have=96),
                    disk=DiskFitView(need=74, have=235, estimated=True),
                    reasons=[],
                )
            ],
        ),
        deploy=PresetDeployActionView(allowed=False, reason="所有机器都在运行中", starts=[]),
        edit=PresetEditActionView(allowed=False, reason="有未结束的机器，先停止"),
    )
    fixtures["image_deploy"] = StateView(
        catalog=cat,
        accounts=_sample_accounts(a1_machines=1, a2_machines=0),
        presets=[img_preset_deploy],
        machines=[
            MachineView(
                id="p-img-m1",
                preset_id="p-img",
                preset_name="生图与 4K 放大",
                index=0,
                account="acct1@example.test",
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
                    InstanceView(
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
                account="acct2@example.test",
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
        edit=PresetEditActionView(allowed=False, reason="运行中预设不可编辑"),
    )
    fixtures["image_run"] = StateView(
        catalog=cat,
        accounts=_sample_accounts(a1_machines=2, a2_machines=1),
        presets=[img_preset_run, vid_preset_run],
        machines=[
            MachineView(
                id="p-img-m1",
                preset_id="p-img",
                preset_name="生图与 4K 放大",
                index=0,
                account="acct1@example.test",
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
                    InstanceView(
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
            MachineView(
                id="p-vid-m1",
                preset_id="p-vid",
                preset_name="MiniMax H3 视频生成",
                index=0,
                account="acct2@example.test",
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
                    InstanceView(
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
            MachineView(
                id="p-img-m2",
                preset_id="p-img",
                preset_name="生图与 4K 放大",
                index=1,
                account="acct1@example.test",
                gpu="G4",
                session_name="cm-p-img-m2-img002",
                phase=MachinePhase.ended,
                instances=[
                    InstanceView(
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

    return fixtures


def render_fixture(state: StateView) -> str:
    # Validate round-trip through StateView before emitting JSON.
    validated = StateView.model_validate(state.model_dump(mode="json"))
    return json.dumps(validated.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def write_fixtures(project_root: Path) -> list[Path]:
    out_dir = project_root / "tests" / "fixtures" / "states"
    out_dir.mkdir(parents=True, exist_ok=True)
    fixtures = build_all_fixtures()
    written: list[Path] = []
    expected_names = {f"{name}.json" for name in fixtures}
    for existing in sorted(out_dir.glob("*.json")):
        if existing.name not in expected_names:
            existing.unlink()
    for name, state in sorted(fixtures.items()):
        path = out_dir / f"{name}.json"
        path.write_text(render_fixture(state), encoding="utf-8")
        written.append(path)
    return written


def verify_fixtures(project_root: Path) -> list[str]:
    out_dir = project_root / "tests" / "fixtures" / "states"
    if not out_dir.is_dir():
        return [f"missing fixtures directory: {out_dir}"]
    fixtures = build_all_fixtures()
    errors: list[str] = []
    expected_names = {f"{name}.json" for name in fixtures}
    actual_names = {p.name for p in out_dir.glob("*.json")}
    for extra in sorted(actual_names - expected_names):
        errors.append(f"unexpected fixture file: {extra}")
    for missing in sorted(expected_names - actual_names):
        errors.append(f"missing fixture file: {missing}")
    for name, state in sorted(fixtures.items()):
        path = out_dir / f"{name}.json"
        if not path.is_file():
            continue
        expected_text = render_fixture(state)
        actual_text = path.read_text(encoding="utf-8")
        if actual_text != expected_text:
            errors.append(f"fixture drift in tests/fixtures/states/{name}.json (run scripts/gate.py --write-fixtures)")
    return errors
