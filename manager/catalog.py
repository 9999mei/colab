"""Model catalog: typed entries built from a validated models.json, and last-good retention."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from manager.catalog_doc import fingerprint as text_fingerprint
from manager.catalog_validate import validate_document
from manager.contract import (
    ActionView,
    CatalogErrorView,
    CatalogModelView,
    CatalogReasonView,
    CatalogUsageView,
    CatalogView,
    EngineName,
    GpuView,
    ModelKind,
    ROUTE_PREFIX,
)

# What the business layer decides per model for the catalog view: who uses it, and whether it can
# be edited / deleted (manager/catalog_edit.py).
ModelState = Callable[[str], tuple[CatalogUsageView, ActionView, ActionView]]


def reasons_summary(reasons: Sequence[CatalogReasonView]) -> str:
    """One line for places that show a single text (fit reasons, the todo list)."""
    first = reasons[0]
    loc = f"第 {first.line} 行：" if first.line else ""
    more = f"（另有 {len(reasons) - 1} 项问题）" if len(reasons) > 1 else ""
    return f"{loc}{first.message}{more}"


class CatalogLoadError(Exception):
    """The catalog cannot be loaded; carries every reason the validator found."""

    def __init__(self, reasons: Sequence[CatalogReasonView]) -> None:
        if not reasons:
            raise ValueError("CatalogLoadError needs at least one reason")
        self.reasons: tuple[CatalogReasonView, ...] = tuple(reasons)
        super().__init__(self.summary)

    @property
    def summary(self) -> str:
        return reasons_summary(self.reasons)

    def to_view(self) -> CatalogErrorView:
        return CatalogErrorView(reasons=list(self.reasons))


@dataclass(frozen=True)
class GpuSpec:
    id: str
    vram_gib: float
    disk_gib: float
    disk_estimated: bool
    high_mem_offered: bool = False  # a machine may ask for its high-memory shape (`colab new --high-mem`)


@dataclass(frozen=True)
class EngineSpec:
    name: EngineName
    disk_gib: float


@dataclass(frozen=True)
class RuntimeSpec:
    """A ComfyUI runtime defined once under engines.comfyui.runtimes and named by models."""

    name: str
    repo: str
    ref: str
    python: str
    torch_index: str
    torch_packages: tuple[str, ...]
    extra_packages: tuple[str, ...]

    def plan_args(self, extra_args: Sequence[str]) -> dict[str, Any]:
        """The runtime keys a plan carries (read by the VM agent, agent/engines/comfy.py)."""
        return {
            "comfyui": {"repo": self.repo, "ref": self.ref, "extra_args": list(extra_args)},
            "python": self.python,
            "torch": {"index": self.torch_index, "packages": list(self.torch_packages)},
            "extra_packages": list(self.extra_packages),
        }


@dataclass(frozen=True)
class ModelEntry:
    id: str
    name: str
    kind: ModelKind
    engine: EngineName
    served_name: str
    route_prefix: str
    vram_gib: float
    disk_gib: float
    engine_args: dict[str, Any]
    repo: str | None = None
    revision: str | None = None
    deploy_deadline_minutes: float | None = None
    note: str | None = None
    runtime: RuntimeSpec | None = None

    def to_plan_entry(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind.value,
            "engine": self.engine.value,
            "served_name": self.served_name,
            "vram_gib": self.vram_gib,
            "disk_gib": self.disk_gib,
            "repo": self.repo,
            "revision": self.revision,
            "engine_args": self._plan_engine_args(),
            "deploy_deadline_minutes": self.deploy_deadline_minutes,
        }

    def _plan_engine_args(self) -> dict[str, Any]:
        """The runtime reference is expanded here, when the plan is built and stored."""
        if self.runtime is None:
            return self.engine_args
        own = {k: v for k, v in self.engine_args.items() if k not in ("runtime", "extra_args")}
        return {**self.runtime.plan_args(self.engine_args.get("extra_args", [])), **own}


@dataclass(frozen=True)
class Catalog:
    gpus: dict[str, GpuSpec]
    engines: dict[EngineName, EngineSpec]
    models: dict[str, ModelEntry]
    models_by_served: dict[str, ModelEntry]
    model_order: tuple[str, ...]
    runtimes: dict[str, RuntimeSpec]

    def to_view(
        self,
        path: str,
        error: CatalogLoadError | None,
        fingerprint: str | None,
        model_state: ModelState,
    ) -> CatalogView:
        models: list[CatalogModelView] = []
        for mid in self.model_order:
            m = self.models[mid]
            usage, edit, delete = model_state(mid)
            models.append(
                CatalogModelView(
                    id=m.id,
                    name=m.name,
                    kind=m.kind,
                    engine=m.engine,
                    served_name=m.served_name,
                    route_prefix=m.route_prefix,
                    vram_gib=m.vram_gib,
                    disk_gib=m.disk_gib,
                    note=m.note,
                    usage=usage,
                    edit=edit,
                    delete=delete,
                )
            )
        return CatalogView(
            path=path,
            fingerprint=fingerprint,
            error=error.to_view() if error else None,
            gpus=[
                GpuView(
                    id=g.id, vram_gib=g.vram_gib, disk_gib=g.disk_gib, disk_estimated=g.disk_estimated,
                    high_mem_offered=g.high_mem_offered,
                )
                for g in self.gpus.values()
            ],
            models=models,
        )


def _runtime_specs(engines_doc: dict[str, Any]) -> dict[str, RuntimeSpec]:
    raw = engines_doc.get(EngineName.comfyui.value, {}).get("runtimes", {})
    return {
        name: RuntimeSpec(
            name=name,
            repo=spec["repo"],
            ref=spec["ref"],
            python=spec["python"],
            torch_index=spec["torch"]["index"],
            torch_packages=tuple(spec["torch"]["packages"]),
            extra_packages=tuple(spec.get("extra_packages", [])),
        )
        for name, spec in raw.items()
    }


def _high_mem_offered(spec: dict[str, Any]) -> bool:
    """A GPU's offer of its high-memory shape: `high_mem_offered`; a catalog written before the choice moved to each
    machine has `high_mem` (the shape always requested), read as the offer (README §5)."""
    return bool(spec.get("high_mem_offered", spec.get("high_mem", False)))


def _build_catalog(doc: dict[str, Any]) -> Catalog:
    """Typed catalog from a document `validate_document` accepted (no checks here)."""
    runtimes = _runtime_specs(doc["engines"])
    models: dict[str, ModelEntry] = {}
    for item in doc["models"]:
        kind = ModelKind(item["kind"])
        engine = EngineName(item["engine"])
        deadline = item.get("deploy_deadline_minutes")
        args = dict(item["engine_args"])
        models[item["id"]] = ModelEntry(
            id=item["id"],
            name=item["name"],
            kind=kind,
            engine=engine,
            served_name=item["served_name"],
            route_prefix=ROUTE_PREFIX[kind],
            vram_gib=float(item["vram_gib"]),
            disk_gib=float(item["disk_gib"]),
            repo=item.get("repo"),
            revision=item.get("revision"),
            engine_args=args,
            deploy_deadline_minutes=float(deadline) if deadline is not None else None,
            note=item.get("note"),
            runtime=runtimes[args["runtime"]] if engine == EngineName.comfyui else None,
        )
    return Catalog(
        gpus={
            gpu_id: GpuSpec(
                id=gpu_id,
                vram_gib=float(spec["vram_gib"]),
                disk_gib=float(spec["disk_gib"]),
                disk_estimated=spec.get("disk_estimated", False),
                high_mem_offered=_high_mem_offered(spec),
            )
            for gpu_id, spec in doc["gpus"].items()
        },
        engines={
            EngineName(key): EngineSpec(name=EngineName(key), disk_gib=float(spec["disk_gib"]))
            for key, spec in doc["engines"].items()
        },
        models=models,
        models_by_served={m.served_name: m for m in models.values()},
        model_order=tuple(models),
        runtimes=runtimes,
    )


def parse_catalog_text(raw_text: str, project_root: Path) -> Catalog:
    """Parse models.json text; any reason from the one validator fails the load with all reasons.

    `project_root` is the repository root holding comfy_assets/ (bundled nodes and workflows).
    """
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CatalogLoadError(
            [CatalogReasonView(message=f"JSON 语法错误：{exc.msg}", line=exc.lineno)]
        ) from exc
    reasons = validate_document(doc, text=raw_text, project_root=project_root)
    if reasons:
        raise CatalogLoadError(reasons)
    return _build_catalog(doc)


def _read_catalog_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CatalogLoadError([CatalogReasonView(message=f"无法读取目录文件：{exc}")]) from exc


def load_catalog(path: Path, project_root: Path) -> Catalog:
    """Read and validate a catalog JSON file from disk."""
    return parse_catalog_text(_read_catalog_text(path), project_root)


class CatalogStore:
    """Stateful catalog holder retaining the last valid catalog when reload fails."""

    def __init__(self, path: Path, project_root: Path) -> None:
        self.path = path
        self.project_root = project_root
        self._last_good: Catalog | None = None
        self._error: CatalogLoadError | None = None
        self._fingerprint: str | None = None

    @property
    def last_good(self) -> Catalog | None:
        return self._last_good

    @property
    def error(self) -> CatalogLoadError | None:
        return self._error

    @property
    def has_error(self) -> bool:
        return self._error is not None

    @property
    def fingerprint(self) -> str | None:
        """Fingerprint of the file text read by the last reload (None when it could not be read)."""
        return self._fingerprint

    def reload(self) -> Catalog | None:
        """Reload catalog from disk; on error retain last_good and record error."""
        try:
            raw_text = _read_catalog_text(self.path)
        except CatalogLoadError as exc:
            self._fingerprint = None
            self._error = exc
            return self._last_good
        self._fingerprint = text_fingerprint(raw_text)
        try:
            loaded = parse_catalog_text(raw_text, self.project_root)
        except CatalogLoadError as exc:
            self._error = exc
            return self._last_good
        self._last_good = loaded
        self._error = None
        return loaded

    def view(self, model_state: ModelState) -> CatalogView:
        if self._last_good is not None:
            return self._last_good.to_view(str(self.path), self._error, self._fingerprint, model_state)
        return CatalogView(
            path=str(self.path),
            fingerprint=self._fingerprint,
            error=self._error.to_view() if self._error else None,
            gpus=[],
            models=[],
        )
