"""Catalog drafts (logic): the form's draft <-> a models.json entry, in the file's own key order.

The backend decides what the page does not send: a weight row's resolved commit, size, sha256, and
target path (`folder/<file name>`); on edit the stored conversion blocks and ComfyUI launch arguments
are kept as they are. Keys keep the stored entry's order, so a save changes only what changed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from manager.catalog_comfy import CUSTOM_NODES_PREFIX, WORKFLOWS_PREFIX
from manager.contract import (
    CatalogEntryDraft,
    CatalogFileDraft,
    ComfyDraft,
    ComfySmokeDraft,
    ConversionView,
    EngineName,
    FileResolutionView,
    VllmDraft,
)

ENTRY_ORDER = (
    "id", "name", "kind", "engine", "served_name", "vram_gib", "disk_gib",
    "deploy_deadline_minutes", "note", "repo", "revision", "engine_args",
)
VLLM_ARGS_ORDER = ("max_model_len", "env", "extra_args")
COMFY_ARGS_ORDER = (
    "runtime", "extra_args", "max_run_minutes", "max_upload_mb", "files", "convert",
    "custom_nodes", "workflows", "smoke",
)
FILE_ORDER = ("role", "repo", "revision", "path", "sha256", "bytes", "target")


@dataclass(frozen=True)
class ResolvedFile:
    """A weight row of the draft (by its index there) with what HuggingFace or the stored entry says."""

    index: int
    role: str
    repo: str
    path: str
    folder: str
    commit: str
    size: int
    sha256: str

    @property
    def target(self) -> str:
        return file_target(self.folder, self.path)

    def entry_row(self) -> dict[str, Any]:
        return {
            "role": self.role, "repo": self.repo, "revision": self.commit, "path": self.path,
            "sha256": self.sha256, "bytes": self.size, "target": self.target,
        }

    def view(self) -> FileResolutionView:
        return FileResolutionView(index=self.index, revision=self.commit, bytes=self.size, sha256=self.sha256, target=self.target)


def file_target(folder: str, path: str) -> str:
    return f"{folder}/{PurePosixPath(path).name}"


def _ordered(values: Mapping[str, Any], template: Mapping[str, Any] | None, order: Iterable[str]) -> dict[str, Any]:
    """`values` with the stored entry's key order first, then the canonical order for new keys."""
    keys = [k for k in (template or {}) if k in values]
    keys += [k for k in order if k in values and k not in keys]
    keys += [k for k in values if k not in keys]
    return {k: values[k] for k in keys}


def _present(values: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in values.items() if v is not None and v != ""}


def entry_from_draft(
    draft: CatalogEntryDraft,
    *,
    stored: Mapping[str, Any] | None,
    files: list[ResolvedFile],
    vllm_revision: str | None,
) -> dict[str, Any]:
    """The models.json entry the draft describes. Missing fields stay missing, so the one validator
    reports them; `files` are the rows that are resolved, in draft order."""
    values = _present(
        {
            "id": draft.id, "name": draft.name, "kind": draft.kind, "engine": draft.engine,
            "served_name": draft.served_name, "vram_gib": draft.vram_gib, "disk_gib": draft.disk_gib,
            "deploy_deadline_minutes": draft.deploy_deadline_minutes, "note": draft.note,
        }
    )
    stored_args = (stored or {}).get("engine_args") or {}
    if draft.engine == EngineName.vllm.value:
        v = draft.vllm or VllmDraft()
        values.update(_present({"repo": v.repo, "revision": vllm_revision or v.revision}))
        args = _present({"max_model_len": v.max_model_len})
        args["env"] = dict(v.env or {})
        args["extra_args"] = list(v.extra_args or [])
        values["engine_args"] = _ordered(args, stored_args, VLLM_ARGS_ORDER)
    elif draft.engine == EngineName.comfyui.value:
        c = draft.comfyui or ComfyDraft()
        args = _present({"runtime": c.runtime, "max_run_minutes": c.max_run_minutes, "max_upload_mb": c.max_upload_mb})
        if "extra_args" in stored_args:  # not in the form: the stored value is kept on edit
            args["extra_args"] = stored_args["extra_args"]
        args["files"] = [f.entry_row() for f in files]
        if stored_args.get("convert"):  # read-only in the form (O1): kept as is
            args["convert"] = stored_args["convert"]
        if c.custom_nodes:
            args["custom_nodes"] = [{"name": n, "source": f"{CUSTOM_NODES_PREFIX}{n}"} for n in c.custom_nodes]
        if c.workflows:
            args["workflows"] = [{"name": n, "source": f"{WORKFLOWS_PREFIX}{n}"} for n in c.workflows]
        smoke = c.smoke or ComfySmokeDraft()
        args["smoke"] = _present({"timeout_s": smoke.timeout_s, "graph": smoke.graph})
        values["engine_args"] = _ordered(args, stored_args, COMFY_ARGS_ORDER)
    return _ordered(values, stored, ENTRY_ORDER)


def draft_from_entry(entry: Mapping[str, Any]) -> CatalogEntryDraft:
    """The form's draft for a stored entry (edit): what the page shows and sends back."""
    args = entry.get("engine_args") or {}
    vllm = comfy = None
    if entry.get("engine") == EngineName.vllm.value:
        vllm = VllmDraft(
            repo=entry.get("repo"),
            revision=entry.get("revision"),
            max_model_len=args.get("max_model_len"),
            env=args.get("env"),
            extra_args=args.get("extra_args"),
        )
    elif entry.get("engine") == EngineName.comfyui.value:
        smoke = args.get("smoke") or {}
        comfy = ComfyDraft(
            runtime=args.get("runtime"),
            max_run_minutes=args.get("max_run_minutes"),
            max_upload_mb=args.get("max_upload_mb"),
            files=[
                CatalogFileDraft(
                    role=f.get("role"),
                    repo=f.get("repo"),
                    path=f.get("path"),
                    folder=str(f.get("target", "")).split("/", 1)[0] or None,
                    revision=f.get("revision"),
                )
                for f in args.get("files") or []
            ],
            custom_nodes=[n["name"] for n in args.get("custom_nodes") or []],
            workflows=[w["name"] for w in args.get("workflows") or []],
            smoke=ComfySmokeDraft(timeout_s=smoke.get("timeout_s"), graph=smoke.get("graph")),
        )
    return CatalogEntryDraft(
        id=entry.get("id"),
        name=entry.get("name"),
        kind=entry.get("kind"),
        engine=entry.get("engine"),
        served_name=entry.get("served_name"),
        vram_gib=entry.get("vram_gib"),
        disk_gib=entry.get("disk_gib"),
        note=entry.get("note"),
        deploy_deadline_minutes=entry.get("deploy_deadline_minutes"),
        vllm=vllm,
        comfyui=comfy,
    )


def stored_file_views(entry: Mapping[str, Any]) -> list[FileResolutionView]:
    rows = (entry.get("engine_args") or {}).get("files") or []
    return [
        FileResolutionView(index=i, revision=f["revision"], bytes=f["bytes"], sha256=f["sha256"], target=f["target"])
        for i, f in enumerate(rows)
    ]


def conversion_views(entry: Mapping[str, Any]) -> list[ConversionView]:
    return [
        ConversionView(
            source=c["source"], target=c["target"], bytes=c["bytes"], sha256=c["sha256"],
            remove_source=c.get("remove_source", True),
        )
        for c in (entry.get("engine_args") or {}).get("convert") or []
    ]


def conversion_source_roles(entry: Mapping[str, Any] | None) -> set[str]:
    return {c["source"] for c in ((entry or {}).get("engine_args") or {}).get("convert") or []}


def locked_file_indexes(entry: Mapping[str, Any]) -> list[int]:
    """Rows used as a conversion source: not editable, not removable (a changed source fails only on
    the VM, after the download)."""
    sources = conversion_source_roles(entry)
    rows = (entry.get("engine_args") or {}).get("files") or []
    return [i for i, f in enumerate(rows) if f.get("role") in sources]
