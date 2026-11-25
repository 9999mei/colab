"""Pure immutable route-snapshot derivation shared read-only by gateway and UI."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from manager.catalog import Catalog
from manager.contract import (
    FORWARDABLE_ROUTE_STATES,
    InstanceState,
    MachineAlert,
    MachinePhase,
    ModelKind,
    ROUTE_PREFIX,
    RouteState,
    RouteView,
    TERMINAL_PHASES,
)


@dataclass(frozen=True)
class InstanceRouteInput:
    entry_id: str
    served_name: str
    kind: ModelKind
    state: InstanceState
    forward_ready: bool
    sock_path: Path | None
    max_model_len: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class MachineRouteInput:
    machine_id: str
    label: str
    phase: MachinePhase
    alert: MachineAlert | None
    started_at: float | None
    instances: tuple[InstanceRouteInput, ...]


@dataclass(frozen=True)
class RouteTarget:
    prefix: str
    served_name: str
    kind: ModelKind
    machine_id: str | None
    machine_label: str | None
    state: RouteState
    sock_path: Path | None
    max_model_len: int | None = None
    created: int = 0
    detail: str | None = None

    @property
    def forwardable(self) -> bool:
        return self.state in FORWARDABLE_ROUTE_STATES and self.sock_path is not None

    def to_view(self) -> RouteView:
        return RouteView(
            prefix=self.prefix,
            served_name=self.served_name,
            kind=self.kind,
            machine_id=self.machine_id,
            machine_label=self.machine_label,
            state=self.state,
            detail=self.detail,
        )


@dataclass(frozen=True)
class RoutesSnapshot:
    targets_by_key: Mapping[tuple[ModelKind, str], RouteTarget]
    views: tuple[RouteView, ...]
    llm_models: tuple[dict[str, Any], ...]

    def lookup(self, kind: ModelKind, served_name: str) -> RouteTarget | None:
        return self.targets_by_key.get((kind, served_name))


_ROUTE_STATE_TEXT: dict[RouteState, str] = {
    RouteState.available: "已就绪但转发未建立",
    RouteState.available_unknown: "状态未知",
    RouteState.allocating: "申请机器中",
    RouteState.deploying: "部署中",
    RouteState.reconnecting: "SSH 重连中",
    RouteState.failed: "已失败",
    RouteState.releasing: "释放中",
    RouteState.release_failed: "释放失败",
    RouteState.not_running: "未运行",
}


def not_ready_text(state: RouteState) -> str:
    return f"实例当前{_ROUTE_STATE_TEXT[state]}，暂不可用"


def not_ready_reason(target: RouteTarget | None) -> str:
    """The one text for an instance that is not forwardable (生成 and the native interface)."""
    return not_ready_text(target.state if target is not None else RouteState.not_running)


def derive_route_state(
    phase: MachinePhase,
    alert: MachineAlert | None,
    inst_state: InstanceState,
    forward_ready: bool,
) -> RouteState:
    if phase == MachinePhase.releasing:
        return RouteState.releasing
    if phase == MachinePhase.release_failed:
        return RouteState.release_failed
    if phase == MachinePhase.allocating:
        return RouteState.allocating
    if phase == MachinePhase.deploying:
        return RouteState.deploying
    if phase == MachinePhase.failed:
        return RouteState.failed
    if phase in TERMINAL_PHASES:
        return RouteState.not_running
    # phase == running
    if alert == MachineAlert.forward_reconnecting:
        return RouteState.reconnecting
    if inst_state == InstanceState.failed:
        return RouteState.failed
    if forward_ready:
        if alert == MachineAlert.status_unknown:
            return RouteState.available_unknown
        return RouteState.available
    return RouteState.deploying


def build_routes_snapshot(
    machines: Sequence[MachineRouteInput],
    catalog: Catalog | None,
) -> RoutesSnapshot:
    """Purely derive an immutable RoutesSnapshot from non-terminal machines + last valid catalog."""
    targets: dict[tuple[ModelKind, str], RouteTarget] = {}
    ordered_keys: list[tuple[ModelKind, str]] = []

    for m in machines:
        if m.phase in TERMINAL_PHASES:
            continue
        created = int(m.started_at) if m.started_at else 0
        for inst in m.instances:
            key = (inst.kind, inst.served_name)
            state = derive_route_state(m.phase, m.alert, inst.state, inst.forward_ready)
            target = RouteTarget(
                prefix=ROUTE_PREFIX[inst.kind],
                served_name=inst.served_name,
                kind=inst.kind,
                machine_id=m.machine_id,
                machine_label=m.label,
                state=state,
                sock_path=inst.sock_path if state in FORWARDABLE_ROUTE_STATES else None,
                max_model_len=inst.max_model_len,
                created=created,
                detail=inst.error,
            )
            targets[key] = target
            if key not in ordered_keys:
                ordered_keys.append(key)

    if catalog is not None:
        for mid in catalog.model_order:
            entry = catalog.models[mid]
            key = (entry.kind, entry.served_name)
            if key in targets:
                continue
            max_len = entry.engine_args.get("max_model_len") if entry.kind == ModelKind.llm else None
            targets[key] = RouteTarget(
                prefix=entry.route_prefix,
                served_name=entry.served_name,
                kind=entry.kind,
                machine_id=None,
                machine_label=None,
                state=RouteState.not_running,
                sock_path=None,
                max_model_len=int(max_len) if isinstance(max_len, int) else None,
            )
            ordered_keys.append(key)

    views = tuple(targets[k].to_view() for k in ordered_keys)
    llm_models = tuple(
        {
            "id": targets[k].served_name,
            "object": "model",
            "created": targets[k].created,
            "owned_by": "colab-manager",
            "max_model_len": targets[k].max_model_len,
        }
        for k in ordered_keys
        if targets[k].kind == ModelKind.llm and targets[k].forwardable
    )
    return RoutesSnapshot(targets_by_key=targets, views=views, llm_models=llm_models)
