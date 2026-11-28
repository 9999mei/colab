"""Pure resource-fit calculation, per-instance VRAM shares, and VM plan generation."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from manager.catalog import Catalog, CatalogLoadError, EngineSpec, GpuSpec, ModelEntry
from manager.contract import (
    AuthStatus,
    DiskFitView,
    EngineName,
    FitReason,
    FitReasonCode,
    FitView,
    MachineFitView,
    PresetDraft,
    PresetMachineDraft,
    VramFitView,
)

# Preserved from serve.py:62 (--gpu-memory-utilization 0.92).
GPU_UTIL_CEILING = 0.92
DEFAULT_DEPLOY_DEADLINE_S = 1800


@dataclass(frozen=True)
class AccountFacts:
    email: str
    auth: AuthStatus
    balance: float | None
    threshold: float
    eligible_gpus: frozenset[str] | None
    unmanaged_count: int | None


@dataclass(frozen=True)
class ActiveMachineInfo:
    """Snapshot of a non-terminal managed machine used for concurrency & model-ownership checks."""

    machine_id: str
    account: str
    preset_id: str | None
    preset_name: str
    served_names: frozenset[str]


class VllmVramShort(ValueError):
    """The language models of a machine need more than the card leaves them under GPU_UTIL_CEILING after
    the machine's other models; the text is the page's reason for it."""

    def __init__(self, need_gib: float, give_gib: float, others_gib: float, gpu_vram_gib: float) -> None:
        super().__init__(
            f"语言模型显存需要 {need_gib:g} GB，这张 {gpu_vram_gib:g} GB 的卡按 {GPU_UTIL_CEILING:.0%} 上限"
            f"减去同机其他模型的 {others_gib:g} GB 后只能给它们 {give_gib:.1f} GB"
        )
        self.need_gib = need_gib
        self.give_gib = give_gib


def vram_shares(entries: Sequence[ModelEntry], gpu_vram_gib: float) -> dict[str, float]:
    """Compute per-instance VRAM fractions.

    Rule: base_i = vram_i / gpu_vram; remaining spare = 0.92 - sum(vram_i) / gpu_vram
    is distributed strictly to vLLM instances proportionally to their vram_gib;
    non-vLLM instances keep only their own base share. A machine whose vLLM instances would get less
    than their own vram_gib that way is refused (VllmVramShort); without a vLLM instance only the whole
    card bounds it (ComfyUI takes no share).
    """
    if gpu_vram_gib <= 0:
        raise ValueError(f"gpu_vram_gib must be positive, got {gpu_vram_gib}")
    if not entries:
        return {}
    total_vram = sum(e.vram_gib for e in entries)
    if total_vram > gpu_vram_gib:
        raise ValueError(
            f"total model VRAM ({total_vram} GiB) exceeds GPU VRAM ({gpu_vram_gib} GiB)"
        )

    vllm_entries = [e for e in entries if e.engine == EngineName.vllm]
    vllm_vram = sum(e.vram_gib for e in vllm_entries)
    non_vllm_vram = sum(e.vram_gib for e in entries if e.engine != EngineName.vllm)
    vllm_budget = GPU_UTIL_CEILING - non_vllm_vram / gpu_vram_gib
    if vllm_entries and vllm_budget * gpu_vram_gib < vllm_vram:
        raise VllmVramShort(vllm_vram, max(0.0, vllm_budget * gpu_vram_gib), non_vllm_vram, gpu_vram_gib)

    shares: dict[str, float] = {}
    for entry in entries:
        if entry.engine == EngineName.vllm and vllm_vram > 0:
            share = vllm_budget * (entry.vram_gib / vllm_vram)
        else:
            share = entry.vram_gib / gpu_vram_gib
        rounded = round(share, 4)
        if rounded <= 0:
            raise ValueError(
                f"computed VRAM share for {entry.id!r} is non-positive ({rounded})"
            )
        shares[entry.id] = rounded
    return shares


def order_entries(entries: Sequence[ModelEntry]) -> list[ModelEntry]:
    """Stable-order machine entries so vLLM starts before non-vLLM engines (e.g. ComfyUI)."""
    return sorted(entries, key=lambda e: 0 if e.engine == EngineName.vllm else 1)


def instance_plan(
    *,
    machine_id: str,
    deployment_id: str,
    gpu: GpuSpec,
    entries: Sequence[ModelEntry],
    engines: Mapping[EngineName, EngineSpec],
    idle_minutes: int,
    default_deadline_s: int = DEFAULT_DEPLOY_DEADLINE_S,
    release_policy: str | None = None,
) -> dict[str, Any]:
    """Build the `/content/colab-agent/plan.json` payload for one machine. `release_policy` (agent/protocol.py
    RELEASE_POLICIES, through manager/vm.py) is written only when given; the agent reads its absence as from_start."""
    ordered = order_entries(entries)
    shares = vram_shares(ordered, gpu.vram_gib)
    unique_engines: list[EngineName] = []
    for e in ordered:
        if e.engine not in unique_engines:
            unique_engines.append(e.engine)
    engines_disk_gib = {eng.value: engines[eng].disk_gib for eng in unique_engines}
    disk_need_gib = round(
        sum(engines[eng].disk_gib for eng in unique_engines)
        + sum(e.disk_gib for e in ordered),
        2,
    )
    deadline_candidates = [default_deadline_s] + [
        int(round(e.deploy_deadline_minutes * 60))
        for e in ordered
        if e.deploy_deadline_minutes is not None
    ]
    return {
        "deployment_id": deployment_id,
        "machine_id": machine_id,
        "idle_minutes": idle_minutes,
        "deploy_deadline_s": max(deadline_candidates),
        "gpu": {"id": gpu.id, "vram_gib": gpu.vram_gib},
        "engines_disk_gib": engines_disk_gib,
        "disk_need_gib": disk_need_gib,
        "instances": [
            {
                "entry_id": e.id,
                "served_name": e.served_name,
                "kind": e.kind.value,
                "engine": e.engine.value,
                "vram_share": shares[e.id],
                "entry": e.to_plan_entry(),
            }
            for e in ordered
        ],
        **({"release_policy": release_policy} if release_policy is not None else {}),
    }


def machine_gpu(catalog: Catalog, pm: PresetMachineDraft, measured: GpuSpec | None = None) -> GpuSpec | None:
    """The GPU figure a machine is judged and planned on: the one measured on a machine already running (a
    take-over), else the catalog's for its GPU id (None when the catalog does not know it)."""
    return measured if measured is not None else catalog.gpus.get(pm.gpu)


def _machine_disk_need(entries: Sequence[ModelEntry], catalog: Catalog) -> float:
    unique_engines = {e.engine for e in entries}
    engine_disk = sum(catalog.engines[eng].disk_gib for eng in unique_engines)
    model_disk = sum(e.disk_gib for e in entries)
    return round(engine_disk + model_disk, 2)


def fit(
    draft: PresetDraft,
    *,
    catalog: Catalog | None,
    catalog_error: CatalogLoadError | None,
    accounts: Mapping[str, AccountFacts],
    active_machines: Sequence[ActiveMachineInfo],
    starting_indices: Sequence[int] | None = None,
    measured: Mapping[int, GpuSpec] | None = None,
) -> FitView:
    """Evaluate whether a preset (or a subset of its machines) can be deployed.

    `measured` gives, by machine index, the GPU figure measured on a machine that is already running on its
    account (a take-over). Such a machine is judged on that figure; the catalog is not asked whether it knows
    the GPU, nor the account whether it is eligible for it; and the account's machine limit does not apply to
    it, because the limit bounds the machines the manager starts and a take-over starts none. It is already
    counted among the account's unmanaged machines, so it is not counted again among the planned ones."""
    measured = measured or {}
    global_reasons: list[FitReason] = []
    if catalog_error is not None or catalog is None:
        msg = catalog_error.summary if catalog_error else "模型目录未加载"
        global_reasons.append(
            FitReason(code=FitReasonCode.catalog_error, message=f"模型目录出错：{msg}")
        )
        if catalog is None:
            return FitView(
                ok=False,
                reasons=global_reasons,
                machines=[
                    MachineFitView(
                        ok=False,
                        vram=VramFitView(need=0.0, have=None),
                        disk=DiskFitView(need=0.0, have=None, estimated=False),
                        reasons=list(global_reasons),
                    )
                    for _ in draft.machines
                ],
            )

    active_by_served: dict[str, ActiveMachineInfo] = {}
    active_count_by_account: Counter[str] = Counter()
    for am in active_machines:
        active_count_by_account[am.account] += 1
        for sn in am.served_names:
            active_by_served[sn] = am

    start_set = (
        set(range(len(draft.machines)))
        if starting_indices is None
        else set(starting_indices)
    )
    planned_count_by_account: Counter[str] = Counter()
    for idx, pm in enumerate(draft.machines):
        if idx in start_set and idx not in measured:
            planned_count_by_account[pm.account] += 1

    # Detect duplicate served_names across all machines in this draft.
    served_occurrences: Counter[str] = Counter()
    for pm in draft.machines:
        for mid in pm.models:
            entry = catalog.models.get(mid)
            if entry is not None:
                served_occurrences[entry.served_name] += 1

    machine_views: list[MachineFitView] = []
    all_reasons: list[FitReason] = list(global_reasons)

    for idx, pm in enumerate(draft.machines):
        is_starting = idx in start_set
        label = f"机器 {idx + 1}"
        m_reasons: list[FitReason] = []

        # Models lookup (always resolve known entries for VRAM/disk display metrics)
        known_entries: list[ModelEntry] = []
        seen_dup_on_machine: set[str] = set()
        for mid in pm.models:
            entry = catalog.models.get(mid)
            if entry is None:
                if is_starting:
                    m_reasons.append(
                        FitReason(
                            code=FitReasonCode.unknown_model,
                            message=f"{label} 包含未知模型 {mid}",
                        )
                    )
                continue
            known_entries.append(entry)
            if is_starting:
                if (
                    served_occurrences[entry.served_name] > 1
                    and entry.served_name not in seen_dup_on_machine
                ):
                    seen_dup_on_machine.add(entry.served_name)
                    m_reasons.append(
                        FitReason(
                            code=FitReasonCode.model_duplicated,
                            message=f"{label} 模型名 {entry.served_name} 在本预设中重复",
                        )
                    )
                if entry.served_name in active_by_served:
                    owner = active_by_served[entry.served_name]
                    owner_label = (
                        f"预设「{owner.preset_name}」"
                        if owner.preset_id
                        else f"「{owner.preset_name}」"
                    )
                    m_reasons.append(
                        FitReason(
                            code=FitReasonCode.model_taken,
                            message=f"{label} 模型 {entry.served_name} 已由{owner_label}提供",
                        )
                    )

        vram_need = round(sum(e.vram_gib for e in known_entries), 2)
        disk_need = _machine_disk_need(known_entries, catalog)

        # GPU lookup (always compute display capacities; only starting machines block deployment)
        gpu_spec = machine_gpu(catalog, pm, measured.get(idx))
        if gpu_spec is None:
            if is_starting:
                m_reasons.append(
                    FitReason(
                        code=FitReasonCode.gpu_unknown,
                        message=f"{label} 使用了未知 GPU 型号 {pm.gpu}",
                    )
                )
            vram_have: float | None = None
            disk_have: float | None = None
            disk_est = False
        else:
            vram_have = gpu_spec.vram_gib
            disk_have = gpu_spec.disk_gib
            disk_est = gpu_spec.disk_estimated
            if is_starting:
                if vram_need > gpu_spec.vram_gib:
                    m_reasons.append(
                        FitReason(
                            code=FitReasonCode.vram_over,
                            message=f"{label} 显存需要 {vram_need:g} GB，{gpu_spec.id} 只有 {gpu_spec.vram_gib:g} GB",
                        )
                    )
                elif known_entries:
                    try:
                        vram_shares(known_entries, gpu_spec.vram_gib)
                    except VllmVramShort as exc:
                        m_reasons.append(FitReason(code=FitReasonCode.vram_over, message=f"{label} {exc}"))
                    except ValueError as exc:
                        m_reasons.append(
                            FitReason(
                                code=FitReasonCode.vram_over,
                                message=f"{label} 显存分配超限（{exc}）",
                            )
                        )
                if disk_need > gpu_spec.disk_gib:
                    m_reasons.append(
                        FitReason(
                            code=FitReasonCode.disk_over,
                            message=f"{label} 磁盘需要 {disk_need:g} GB，{gpu_spec.id} 只有 {gpu_spec.disk_gib:g} GB",
                        )
                    )

        # Account checks apply only to machines being started in this check/deploy.
        if is_starting:
            acct = accounts.get(pm.account)
            if acct is None:
                m_reasons.append(
                    FitReason(
                        code=FitReasonCode.unknown_account,
                        message=f"{label} 指定了不存在的账号 {pm.account}",
                    )
                )
            elif acct.auth == AuthStatus.reauth_required:
                m_reasons.append(
                    FitReason(
                        code=FitReasonCode.auth_required,
                        message=f"{label} 账号 {acct.email} 授权已过期，需重新授权",
                    )
                )
            else:
                if idx not in measured and acct.eligible_gpus is not None and pm.gpu not in acct.eligible_gpus:
                    m_reasons.append(
                        FitReason(
                            code=FitReasonCode.gpu_ineligible,
                            message=f"{label} 账号 {acct.email} 没有 {pm.gpu} 资格",
                        )
                    )
                if acct.balance is None:
                    m_reasons.append(
                        FitReason(
                            code=FitReasonCode.balance_unknown,
                            message=f"{label} 账号 {acct.email} 尚未获取余额",
                        )
                    )
                elif acct.balance <= acct.threshold:
                    m_reasons.append(
                        FitReason(
                            code=FitReasonCode.balance_low,
                            message=f"{label} 账号 {acct.email} 余额 {acct.balance:g} 不高于阈值 {acct.threshold:g}",
                        )
                    )
                if idx in measured:
                    pass  # the account's machine limit does not apply to a machine already running (docstring)
                elif acct.unmanaged_count is None:
                    m_reasons.append(
                        FitReason(
                            code=FitReasonCode.account_facts_unknown,
                            message=f"{label} 账号 {acct.email} 尚未取得成功的会话列表",
                        )
                    )
                else:
                    total_for_acct = (
                        acct.unmanaged_count
                        + active_count_by_account[pm.account]
                        + planned_count_by_account[pm.account]
                    )
                    limit = catalog.platform.max_machines_per_account
                    if total_for_acct > limit:
                        m_reasons.append(
                            FitReason(
                                code=FitReasonCode.account_limit,
                                message=(
                                    f"{label} 账号 {acct.email} 台数超限"
                                    f"（未受管理 {acct.unmanaged_count} + 已占 {active_count_by_account[pm.account]}"
                                    f" + 本次 {planned_count_by_account[pm.account]} = {total_for_acct} > 上限 {limit}）"
                                ),
                            )
                        )

        machine_ok = (not global_reasons) and (not m_reasons)
        machine_views.append(
            MachineFitView(
                ok=machine_ok,
                vram=VramFitView(need=vram_need, have=vram_have),
                disk=DiskFitView(need=disk_need, have=disk_have, estimated=disk_est),
                reasons=m_reasons,
            )
        )
        if is_starting:
            all_reasons.extend(m_reasons)

    return FitView(
        ok=(not all_reasons),
        reasons=all_reasons,
        machines=machine_views,
    )
