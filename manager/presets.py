"""Preset CRUD and placement check facade (biz layer)."""

from __future__ import annotations

import secrets
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from manager import placement
from manager.catalog import Catalog, CatalogLoadError, GpuSpec
from manager.contract import (
    ApiError,
    ErrorCode,
    FitView,
    IdleMinutes,
    PresetDraft,
    PresetMachineDraft,
)
from manager.placement import AccountFacts, ActiveMachineInfo
from manager.store import JsonStore


@dataclass(frozen=True)
class PresetRecord:
    id: str
    name: str
    idle_minutes: IdleMinutes
    machines: tuple[PresetMachineDraft, ...]

    def to_draft(self) -> PresetDraft:
        return PresetDraft(
            name=self.name,
            idle_minutes=self.idle_minutes,
            machines=list(self.machines),
        )


def _record_from_dict(pid: str, raw: dict[str, Any]) -> PresetRecord:
    draft = PresetDraft.model_validate(
        {
            "name": raw["name"],
            "idle_minutes": raw["idle_minutes"],
            "machines": raw["machines"],
        }
    )
    return PresetRecord(
        id=pid,
        name=draft.name,
        idle_minutes=draft.idle_minutes,
        machines=tuple(draft.machines),
    )


def _draft_to_dict(pid: str, draft: PresetDraft) -> dict[str, Any]:
    return {
        "id": pid,
        "name": draft.name,
        "idle_minutes": draft.idle_minutes,
        "machines": [m.model_dump(mode="json") for m in draft.machines],
    }


def same_draft(a: PresetDraft, b: PresetDraft) -> bool:
    """Compare two pure PresetDrafts with case/whitespace-normalized accounts."""
    if a.name != b.name or a.idle_minutes != b.idle_minutes or len(a.machines) != len(b.machines):
        return False
    return all(
        ma.account.strip().lower() == mb.account.strip().lower()
        and ma.gpu == mb.gpu
        and ma.high_mem == mb.high_mem
        and ma.models == mb.models
        for ma, mb in zip(a.machines, b.machines)
    )


def apply_create_in_doc(doc: dict[str, Any], draft: PresetDraft) -> str:
    """Allocate a unique preset ID and write draft into a JsonStore document."""
    presets = doc.setdefault("presets", {})
    pid = f"p-{secrets.token_hex(3)}"
    while pid in presets:
        pid = f"p-{secrets.token_hex(3)}"
    presets[pid] = _draft_to_dict(pid, draft)
    return pid


def apply_update_in_doc(doc: dict[str, Any], preset_id: str, draft: PresetDraft) -> None:
    """Overwrite an existing preset in a JsonStore document (raises 404 if absent)."""
    presets = doc.get("presets") or {}
    if preset_id not in presets:
        raise ApiError(ErrorCode.not_found, f"预设不存在：{preset_id}")
    presets[preset_id] = _draft_to_dict(preset_id, draft)


class PresetManager:
    """Manages persisted preset definitions and enforces preset_busy on edit/delete."""

    def __init__(self, store: JsonStore) -> None:
        self._store = store

    def list_presets(self) -> list[PresetRecord]:
        doc = self._store.read()
        raw = doc.get("presets") or {}
        return [_record_from_dict(pid, item) for pid, item in raw.items()]

    def get(self, preset_id: str) -> PresetRecord:
        doc = self._store.read()
        raw = (doc.get("presets") or {}).get(preset_id)
        if raw is None:
            raise ApiError(ErrorCode.not_found, f"预设不存在：{preset_id}")
        return _record_from_dict(preset_id, raw)

    def create(self, draft: PresetDraft) -> str:
        return self._store.update(lambda doc: apply_create_in_doc(doc, draft))

    def update(
        self,
        preset_id: str,
        draft: PresetDraft,
        *,
        is_busy_fn: Callable[[str], bool],
    ) -> PresetRecord:
        self.get(preset_id)
        if is_busy_fn(preset_id):
            raise ApiError(ErrorCode.preset_busy, "预设有未结束的机器记录，不能编辑，请先停止")

        self._store.update(lambda doc: apply_update_in_doc(doc, preset_id, draft))
        return self.get(preset_id)

    def delete(
        self,
        preset_id: str,
        *,
        is_busy_fn: Callable[[str], bool],
    ) -> None:
        self.get(preset_id)
        if is_busy_fn(preset_id):
            raise ApiError(ErrorCode.preset_busy, "预设有未结束的机器记录，不能删除，请先停止")

        def _mut(doc: dict[str, Any]) -> None:
            presets = doc.get("presets") or {}
            if preset_id not in presets:
                raise ApiError(ErrorCode.not_found, f"预设不存在：{preset_id}")
            del presets[preset_id]

        self._store.update(_mut)

    def check(
        self,
        draft: PresetDraft,
        *,
        catalog: Catalog | None,
        catalog_error: CatalogLoadError | None,
        accounts: Mapping[str, AccountFacts],
        active_machines: Sequence[ActiveMachineInfo],
        starting_indices: Sequence[int] | None = None,
        measured: Mapping[int, GpuSpec] | None = None,
    ) -> FitView:
        return placement.fit(
            draft,
            catalog=catalog,
            catalog_error=catalog_error,
            accounts=accounts,
            active_machines=active_machines,
            starting_indices=starting_indices,
            measured=measured,
        )
