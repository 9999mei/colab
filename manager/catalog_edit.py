"""Catalog editing (business): the catalog view, options, model detail, check, save, and delete.

check: resolve every complete weight row (and a vLLM revision) -> assemble the entry -> validate the
whole resulting document -> every reason at once, plus the fingerprint of the file checked against.
save:  resolve every row at exactly the commit the draft carries, first and outside any lock -> then,
under the deployment launch lock (DeployManager.run_catalog_write) and with no network call:
fingerprint -> apply to the raw document -> validate -> in-use -> atomic write -> reload -> routes.
delete: the same locked step with the fingerprint from the catalog view.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from comfy_assets.workflows.workflow_format import WorkflowFormatError, find_entry
from manager.catalog import CatalogStore
from manager.catalog_comfy import COMFY_ASSETS_DIRNAME, TARGET_FOLDERS
from manager.catalog_doc import CatalogDocError, CatalogDocument, read_document, render, with_entry, without_entry, write_document
from manager.catalog_draft import (
    ResolvedFile,
    conversion_source_roles,
    conversion_views,
    draft_from_entry,
    entry_from_draft,
    locked_file_indexes,
    stored_file_views,
)
from manager.catalog_validate import validate_document
from manager.contract import (
    ActionView,
    ApiError,
    CatalogCheckView,
    CatalogEntryDraft,
    CatalogFileDraft,
    CatalogModelDetailView,
    CatalogOptionsView,
    CatalogReasonView,
    CatalogUsageView,
    CatalogView,
    EngineName,
    ErrorCode,
    PresetRefView,
    RevisionView,
    RuntimeView,
    WorkflowOptionView,
)
from manager.hf_resolve import ResolveError, Resolver, is_commit
from manager.presets import PresetManager

CHANGED_MESSAGE = "models.json 已被修改，请重新读取后再保存"
UNAVAILABLE_MESSAGE = "models.json 读取失败，请修复后重新加载"


class CatalogWriter(Protocol):
    """What the editor needs from the deployment side (DeployManager implements it)."""

    def models_in_use(self) -> dict[str, list[str]]: ...
    def run_catalog_write(self, fn: Callable[[dict[str, list[str]]], Any]) -> Any: ...
    def refresh_routes(self) -> Any: ...


@dataclass
class _Assembly:
    entry: dict[str, Any] | None
    reasons: list[CatalogReasonView] = field(default_factory=list)
    files: list[ResolvedFile] = field(default_factory=list)
    vllm_revision: str | None = None


def _reason(message: str, *, entry: str | None = None, file_index: int | None = None, retryable: bool = False) -> CatalogReasonView:
    return CatalogReasonView(message=message, entry=entry, file_index=file_index, retryable=retryable)


def _invalid(reasons: list[CatalogReasonView]) -> ApiError:
    return ApiError(
        ErrorCode.catalog_invalid,
        f"目录条目有 {len(reasons)} 个问题，未保存",
        details={"reasons": [r.model_dump(mode="json") for r in reasons]},
    )


class CatalogEditor:
    def __init__(
        self,
        *,
        store: CatalogStore,
        writer: CatalogWriter,
        presets: PresetManager,
        resolver: Resolver,
        project_root: Path,
    ) -> None:
        self._store = store
        self._writer = writer
        self._presets = presets
        self._resolver = resolver
        self._root = project_root

    # ---------------------------------------------------------------- views

    def catalog_view(self) -> CatalogView:
        in_use = self._writer.models_in_use()
        presets = self._presets.list_presets()
        catalog = self._store.last_good
        model_count = len(catalog.models) if catalog else 0
        blocked = UNAVAILABLE_MESSAGE if self._store.has_error else None

        def model_state(model_id: str) -> tuple[CatalogUsageView, ActionView, ActionView]:
            machines = in_use.get(model_id, [])
            usage = CatalogUsageView(
                machines=machines,
                presets=[
                    PresetRefView(id=p.id, name=p.name)
                    for p in presets
                    if any(model_id in m.models for m in p.machines)
                ],
            )
            reason = blocked or (f"未结束的机器正在使用：{'、'.join(machines)}，先停止后再修改" if machines else None)
            delete_reason = reason or ("目录至少要保留一个模型" if model_count <= 1 else None)
            return (
                usage,
                ActionView(allowed=reason is None, reason=reason),
                ActionView(allowed=delete_reason is None, reason=delete_reason),
            )

        return self._store.view(model_state)

    def options(self) -> CatalogOptionsView:
        catalog = self._store.last_good
        runtimes = []
        if catalog is not None:
            for spec in catalog.runtimes.values():
                runtimes.append(
                    RuntimeView(
                        name=spec.name, repo=spec.repo, ref=spec.ref, python=spec.python,
                        torch_index=spec.torch_index, torch_packages=list(spec.torch_packages),
                        extra_packages=list(spec.extra_packages),
                        used_by=[m.id for m in catalog.models.values() if m.runtime is spec],
                    )
                )
        assets = self._root / COMFY_ASSETS_DIRNAME
        nodes_dir, workflows_dir = assets / "custom_nodes", assets / "workflows"
        custom_nodes = sorted(
            d.name for d in nodes_dir.iterdir() if d.is_dir() and (d / "__init__.py").is_file()
        ) if nodes_dir.is_dir() else []
        workflows = [
            WorkflowOptionView(name=p.name, entry_class=self._entry_class(p))
            for p in sorted(workflows_dir.glob("*.json"))
        ] if workflows_dir.is_dir() else []
        return CatalogOptionsView(
            runtimes=runtimes, custom_nodes=custom_nodes, workflows=workflows, target_folders=list(TARGET_FOLDERS)
        )

    @staticmethod
    def _entry_class(path: Path) -> str | None:
        try:
            entry = find_entry(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, WorkflowFormatError):
            return None  # the validator names the problem when a model declares this workflow
        return entry.class_type if entry else None

    def model_detail(self, model_id: str) -> CatalogModelDetailView:
        if self._store.has_error:
            raise ApiError(ErrorCode.catalog_unavailable, UNAVAILABLE_MESSAGE)
        entry = self._stored_entry(self._read().data, model_id)
        if entry is None:
            raise ApiError(ErrorCode.not_found, f"目录中没有模型 {model_id}")
        return CatalogModelDetailView(
            id=model_id,
            draft=draft_from_entry(entry),
            files=stored_file_views(entry),
            convert=conversion_views(entry),
            locked_file_indexes=locked_file_indexes(entry),
        )

    # ---------------------------------------------------------------- check / save / delete

    def check(self, raw_draft: dict[str, Any], editing_id: str | None) -> CatalogCheckView:
        doc: CatalogDocument | None = None
        read_failure: list[CatalogReasonView] = []
        try:
            doc = self._read()
        except ApiError as exc:
            read_failure.append(_reason(exc.message))
        asm = self._assemble(raw_draft, doc.data if doc else {}, editing_id, pinned_only=False)
        asm.reasons[:0] = read_failure
        editable = editing_id is None or (doc is not None and self._stored_entry(doc.data, editing_id) is not None)
        if doc is not None and asm.entry is not None and editable:
            entry = asm.entry
            asm.reasons += self._validate(lambda data: with_entry(data, entry, replace_id=editing_id), doc, asm)
        return CatalogCheckView(
            ok=not asm.reasons,
            reasons=asm.reasons,
            files=[f.view() for f in asm.files],
            vllm_revision=RevisionView(revision=asm.vllm_revision) if asm.vllm_revision else None,
            total_bytes=sum(f.size for f in asm.files),
            fingerprint=doc.fingerprint if doc else None,
        )

    def create(self, raw_draft: dict[str, Any], fingerprint: str) -> CatalogView:
        return self._save(raw_draft, fingerprint, editing_id=None)

    def update(self, model_id: str, raw_draft: dict[str, Any], fingerprint: str) -> CatalogView:
        return self._save(raw_draft, fingerprint, editing_id=model_id)

    def delete(self, model_id: str, fingerprint: str) -> CatalogView:
        self._writer.run_catalog_write(
            lambda in_use: self._commit_locked(lambda data: without_entry(data, model_id), fingerprint, model_id, in_use, None)
        )
        return self.catalog_view()

    def _save(self, raw_draft: dict[str, Any], fingerprint: str, *, editing_id: str | None) -> CatalogView:
        doc = self._read()
        if doc.fingerprint != fingerprint:
            raise ApiError(ErrorCode.catalog_changed, CHANGED_MESSAGE)
        if editing_id is not None and self._stored_entry(doc.data, editing_id) is None:
            raise ApiError(ErrorCode.not_found, f"目录中没有模型 {editing_id}")
        # Outside any lock: every row at the commit the draft carries (cache or HuggingFace).
        asm = self._assemble(raw_draft, doc.data, editing_id, pinned_only=True)
        if asm.reasons or asm.entry is None:
            raise _invalid(asm.reasons)
        entry = asm.entry  # data only from here on: nothing below can reach the network
        self._writer.run_catalog_write(
            lambda in_use: self._commit_locked(
                lambda data: with_entry(data, entry, replace_id=editing_id), fingerprint, editing_id, in_use, asm
            )
        )
        return self.catalog_view()

    def _commit_locked(
        self,
        apply: Callable[[dict[str, Any]], dict[str, Any]],
        fingerprint: str,
        guarded_id: str | None,
        in_use: Mapping[str, list[str]],
        asm: _Assembly | None,
    ) -> None:
        """Runs under the launch lock: local file work only."""
        if self._store.has_error:
            raise ApiError(ErrorCode.catalog_unavailable, UNAVAILABLE_MESSAGE)
        doc = self._read()
        if doc.fingerprint != fingerprint:
            raise ApiError(ErrorCode.catalog_changed, CHANGED_MESSAGE)
        try:
            data = apply(doc.data)
        except CatalogDocError as exc:
            raise ApiError(ErrorCode.not_found, str(exc)) from exc
        text = render(data)
        reasons = self._validate(lambda _data: data, doc, asm)
        if reasons:
            raise _invalid(reasons)
        if guarded_id is not None and in_use.get(guarded_id):
            raise ApiError(
                ErrorCode.model_in_use,
                f"模型 {guarded_id} 正被未结束的机器使用：{'、'.join(in_use[guarded_id])}，先停止后再修改",
            )
        write_document(self._store.path, text)
        self._store.reload()
        self._writer.refresh_routes()

    # ---------------------------------------------------------------- helpers

    def _read(self) -> CatalogDocument:
        try:
            return read_document(self._store.path)
        except CatalogDocError as exc:
            raise ApiError(ErrorCode.catalog_unavailable, f"{UNAVAILABLE_MESSAGE}：{exc}") from exc

    @staticmethod
    def _stored_entry(data: Mapping[str, Any], model_id: str | None) -> dict[str, Any] | None:
        models = data.get("models") if isinstance(data, Mapping) else None
        for item in models if isinstance(models, list) else []:
            if isinstance(item, dict) and item.get("id") == model_id:
                return item
        return None

    def _validate(
        self, apply: Callable[[dict[str, Any]], dict[str, Any]], doc: CatalogDocument, asm: _Assembly | None
    ) -> list[CatalogReasonView]:
        """The one validator on the whole resulting document; a weight-row reason of the draft's
        entry carries the row's index in the draft."""
        data = apply(doc.data)
        reasons = validate_document(data, text=render(data), project_root=self._root)
        if asm is None or asm.entry is None:
            return reasons
        to_draft = [f.index for f in asm.files]
        return [
            r.model_copy(update={"file_index": to_draft[r.file_index]})
            if r.entry == asm.entry.get("id") and r.file_index is not None and r.file_index < len(to_draft)
            else r
            for r in reasons
        ]

    def _assemble(
        self, raw_draft: dict[str, Any], data: Mapping[str, Any], editing_id: str | None, *, pinned_only: bool
    ) -> _Assembly:
        """Draft -> entry. pinned_only (save): every row and the vLLM revision must carry the commit
        check returned; otherwise (check) blank, branch, or tag revisions are resolved."""
        try:
            draft = CatalogEntryDraft.model_validate(raw_draft)
        except ValidationError as exc:
            return _Assembly(
                entry=None,
                reasons=[
                    _reason(f"草稿字段 {'.'.join(str(p) for p in err['loc'])} 无效：{err['msg']}")
                    for err in exc.errors()
                ],
            )
        asm = _Assembly(entry=None)
        stored = self._stored_entry(data, editing_id) if editing_id is not None else None
        label = draft.id or "（新模型）"
        if editing_id is not None:
            if stored is None:
                asm.reasons.append(_reason(f"目录中没有模型 {editing_id}"))
            if draft.id != editing_id:
                asm.reasons.append(_reason(f"模型 ID 创建后不能修改（原为 {editing_id}）", entry=editing_id))
        if draft.engine == EngineName.comfyui.value and draft.comfyui is not None:
            rows = draft.comfyui.files or []
            asm.reasons += self._locked_row_reasons(rows, stored, label)
            for index, row in enumerate(rows):
                resolved = self._resolve_row(index, row, stored, label, pinned_only, asm.reasons)
                if resolved is not None:
                    asm.files.append(resolved)
        if draft.engine == EngineName.vllm.value and draft.vllm is not None and draft.vllm.repo:
            asm.vllm_revision = self._resolve_vllm(draft.vllm.repo, draft.vllm.revision, label, pinned_only, asm.reasons)
        asm.entry = entry_from_draft(draft, stored=stored, files=asm.files, vllm_revision=asm.vllm_revision)
        return asm

    @staticmethod
    def _locked_row_reasons(
        rows: list[CatalogFileDraft], stored: Mapping[str, Any] | None, label: str
    ) -> list[CatalogReasonView]:
        reasons = []
        stored_rows = {f.get("role"): f for f in ((stored or {}).get("engine_args") or {}).get("files") or []}
        for role in sorted(conversion_source_roles(stored)):
            want = stored_rows.get(role, {})
            found = [(i, r) for i, r in enumerate(rows) if r.role == role]
            if not found:
                reasons.append(_reason(f"条目 {label} 的权重文件 {role} 是格式转换的源文件，不能删除", entry=label))
                continue
            index, row = found[0]
            same = (
                row.repo == want.get("repo")
                and row.path == want.get("path")
                and row.revision == want.get("revision")
                and row.folder == str(want.get("target", "")).split("/", 1)[0]
            )
            if not same:
                reasons.append(
                    _reason(f"条目 {label} 的权重文件 {role} 是格式转换的源文件，不能修改", entry=label, file_index=index)
                )
        return reasons

    def _resolve_row(
        self,
        index: int,
        row: CatalogFileDraft,
        stored: Mapping[str, Any] | None,
        label: str,
        pinned_only: bool,
        reasons: list[CatalogReasonView],
    ) -> ResolvedFile | None:
        missing = [name for name in ("role", "repo", "path", "folder") if not getattr(row, name)]
        if missing:
            reasons.append(_reason(f"条目 {label} 的第 {index + 1} 个权重文件缺少 {'、'.join(missing)}", entry=label, file_index=index))
            return None
        if pinned_only and not is_commit(row.revision):
            reasons.append(
                _reason(f"条目 {label} 的第 {index + 1} 个权重文件还没有检查（没有解析后的提交），请先检查", entry=label, file_index=index)
            )
            return None
        for f in ((stored or {}).get("engine_args") or {}).get("files") or []:
            # The same file at the same commit as stored: reuse, no network (edits work offline).
            if (f.get("repo"), f.get("path"), f.get("revision")) == (row.repo, row.path, row.revision):
                return ResolvedFile(index, row.role, row.repo, row.path, row.folder, f["revision"], f["bytes"], f["sha256"])
        try:
            meta = self._resolver.file(row.repo, row.path, row.revision)
        except ResolveError as exc:
            reasons.append(
                _reason(f"条目 {label} 的第 {index + 1} 个权重文件无法解析：{exc.message}", entry=label, file_index=index, retryable=exc.retryable)
            )
            return None
        return ResolvedFile(index, row.role, row.repo, row.path, row.folder, meta.commit, meta.size, meta.sha256)

    def _resolve_vllm(
        self, repo: str, revision: str | None, label: str, pinned_only: bool, reasons: list[CatalogReasonView]
    ) -> str | None:
        if is_commit(revision):
            return revision
        if pinned_only:
            reasons.append(_reason(f"条目 {label} 的 vLLM revision 还没有解析为提交，请先检查", entry=label))
            return None
        try:
            return self._resolver.revision(repo, revision)
        except ResolveError as exc:
            reasons.append(_reason(f"条目 {label} 的 vLLM revision 无法解析：{exc.message}", entry=label, retryable=exc.retryable))
            return None
