"""Parse and validate /content/colab-agent/plan.json (stdlib only)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent.protocol import BASE_PORT, RELEASE_FROM_START, RELEASE_POLICIES


class PlanError(ValueError):
    """Deterministic failure raised when plan.json is missing or malformed."""


@dataclass(frozen=True)
class GpuPlan:
    id: str
    vram_gib: float


@dataclass(frozen=True)
class InstancePlan:
    index: int
    port: int
    entry_id: str
    served_name: str
    kind: str
    engine: str
    vram_share: float
    entry: dict[str, Any]
    deployment_id: str = ""


@dataclass(frozen=True)
class MachinePlan:
    deployment_id: str
    machine_id: str
    idle_minutes: int
    deploy_deadline_s: float
    gpu: GpuPlan
    engines_disk_gib: dict[str, float]
    disk_need_gib: float
    instances: tuple[InstancePlan, ...]
    release_policy: str = RELEASE_FROM_START  # one of agent.protocol.RELEASE_POLICIES

    @property
    def is_cpu(self) -> bool:
        return self.gpu.id.upper() == "CPU" or self.gpu.vram_gib == 0.0


def _require_str(obj: dict[str, Any], key: str, ctx: str) -> str:
    val = obj.get(key)
    if not isinstance(val, str) or not val.strip():
        raise PlanError(f"{ctx}.{key} must be a non-empty string")
    return val


def _require_pos_num(obj: dict[str, Any], key: str, ctx: str) -> float:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or val <= 0:
        raise PlanError(f"{ctx}.{key} must be a positive number")
    return float(val)


def _require_nonneg_num(obj: dict[str, Any], key: str, ctx: str) -> float:
    val = obj.get(key)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
        raise PlanError(f"{ctx}.{key} must be a non-negative number")
    return float(val)


def parse_plan(data: Any) -> MachinePlan:
    if not isinstance(data, dict):
        raise PlanError("plan must be a JSON object")
    deployment_id = _require_str(data, "deployment_id", "plan")
    machine_id = _require_str(data, "machine_id", "plan")
    idle_raw = data.get("idle_minutes")
    if isinstance(idle_raw, bool) or not isinstance(idle_raw, int) or idle_raw < 0:
        raise PlanError("plan.idle_minutes must be a non-negative integer")
    deploy_deadline_s = _require_pos_num(data, "deploy_deadline_s", "plan")
    disk_need_gib = _require_pos_num(data, "disk_need_gib", "plan")
    release_policy = data.get("release_policy", RELEASE_FROM_START)
    if release_policy not in RELEASE_POLICIES:
        raise PlanError(f"plan.release_policy must be one of {RELEASE_POLICIES}, got {release_policy!r}")

    raw_gpu = data.get("gpu")
    if not isinstance(raw_gpu, dict):
        raise PlanError("plan.gpu must be an object")
    gpu_id = _require_str(raw_gpu, "id", "plan.gpu")
    gpu_vram = (
        _require_nonneg_num(raw_gpu, "vram_gib", "plan.gpu")
        if gpu_id.upper() == "CPU"
        else _require_pos_num(raw_gpu, "vram_gib", "plan.gpu")
    )
    gpu = GpuPlan(id=gpu_id, vram_gib=gpu_vram)

    raw_eng_disk = data.get("engines_disk_gib", {})
    if not isinstance(raw_eng_disk, dict):
        raise PlanError("plan.engines_disk_gib must be an object")
    engines_disk_gib: dict[str, float] = {}
    for k, v in raw_eng_disk.items():
        if not isinstance(k, str) or isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0:
            raise PlanError(f"plan.engines_disk_gib[{k!r}] invalid")
        engines_disk_gib[k] = float(v)

    raw_instances = data.get("instances")
    if not isinstance(raw_instances, list) or not raw_instances:
        raise PlanError("plan.instances must be a non-empty list")

    instances: list[InstancePlan] = []
    for idx, item in enumerate(raw_instances):
        ctx = f"plan.instances[{idx}]"
        if not isinstance(item, dict):
            raise PlanError(f"{ctx} must be an object")
        entry = item.get("entry")
        if not isinstance(entry, dict):
            raise PlanError(f"{ctx}.entry must be an object")
        share = _require_pos_num(item, "vram_share", ctx)
        if share > 1.0:
            raise PlanError(f"{ctx}.vram_share must be <= 1.0")
        instances.append(
            InstancePlan(
                index=idx,
                port=BASE_PORT + idx,
                entry_id=_require_str(item, "entry_id", ctx),
                served_name=_require_str(item, "served_name", ctx),
                kind=_require_str(item, "kind", ctx),
                engine=_require_str(item, "engine", ctx),
                vram_share=share,
                entry=dict(entry),
                deployment_id=deployment_id,
            )
        )

    return MachinePlan(
        deployment_id=deployment_id,
        machine_id=machine_id,
        idle_minutes=idle_raw,
        deploy_deadline_s=deploy_deadline_s,
        gpu=gpu,
        engines_disk_gib=engines_disk_gib,
        disk_need_gib=disk_need_gib,
        instances=tuple(instances),
        release_policy=release_policy,
    )


def load_plan(path: Path | str) -> MachinePlan:
    p = Path(path)
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise PlanError(f"cannot read plan.json: {exc}") from exc
    return parse_plan(raw)
