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
            GpuView(id="A100", vram_gib=40, disk_gib=166, disk_estimated=True),
            GpuView(id="L4", vram_gib=24, disk_gib=166, disk_estimated=True),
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
        ],
        max_machines_per_account=1,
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
                AccountGpuView(id="L4", eligible=True, vram_gib=24),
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
                AccountGpuView(id="L4", eligible=True, vram_gib=24),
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
                disk=DiskFitView(need=22, have=166, estimated=True),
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
) -> RouteView:
    return RouteView(
        prefix=ROUTE_PREFIX[ModelKind.llm],
        served_name=served_name,
        kind=ModelKind.llm,
        machine_id=machine_id,
        machine_label=machine_label,
        state=state,
        detail=detail,
    )


def _running_machine(
    *,
    machine_id: str = "p1-m1",
    account: str = "acct1@example.test",
    phase: MachinePhase = MachinePhase.running,
    alert: MachineAlertView | None = None,
    includes_others: bool = False,
    final_spend: bool = False,
    release_error: str | None = None,
    ended: EndedView | None = None,
) -> MachineView:
    inst_state = (
        InstanceState.unknown
        if alert and alert.kind == MachineAlert.status_unknown
        else (InstanceState.stopped if phase in {MachinePhase.releasing, MachinePhase.release_failed, MachinePhase.ended} else InstanceState.ready)
    )
    return MachineView(
        id=machine_id,
        preset_id="p1",
        preset_name="日常对话",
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
            at=_T0 - 5,
        ),
        idle=None
        if phase in {MachinePhase.releasing, MachinePhase.release_failed, MachinePhase.ended}
        else IdleView(minutes=30, idle_seconds=720.0, release_at=_T0 + 1080.0, busy=False),
        started_at=_T0 - 6120.0,
        data_at=_T0 - 5.0,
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

    # 4. run
    fixtures["run"] = StateView(
        catalog=cat,
        accounts=_sample_accounts(a2_machines=0, a2_rate=0.0),
        presets=[_preset_running(PresetStatus.running), _preset_refused()],
        machines=[_running_machine()],
        gateway=_gateway(
            [
                _route("qwen3.8-27b", RouteState.available),
                _route("qwen3-8b", RouteState.available),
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

    # 11. ended with final spend + includes_others (§11-2, B3)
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
            )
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
