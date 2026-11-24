"""Model catalog loader, per-engine validator dispatch, and last-good retention."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from manager.contract import (
    CatalogErrorView,
    CatalogModelView,
    CatalogView,
    EngineName,
    GpuView,
    ModelKind,
    ROUTE_PREFIX,
)

_RESERVED_VLLM_FLAGS: frozenset[str] = frozenset(
    {"--host", "--port", "--served-model-name", "--gpu-memory-utilization"}
)


class CatalogLoadError(Exception):
    """Structured catalog validation/parse error carrying optional line and entry id."""

    def __init__(
        self, message: str, *, line: int | None = None, entry: str | None = None
    ) -> None:
        super().__init__(message)
        self.message = message
        self.line = line
        self.entry = entry

    def to_view(self) -> CatalogErrorView:
        return CatalogErrorView(message=self.message, line=self.line, entry=self.entry)


@dataclass(frozen=True)
class PlatformSpec:
    max_machines_per_account: int


@dataclass(frozen=True)
class GpuSpec:
    id: str
    vram_gib: float
    disk_gib: float
    disk_estimated: bool


@dataclass(frozen=True)
class EngineSpec:
    name: EngineName
    disk_gib: float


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
            "engine_args": self.engine_args,
            "deploy_deadline_minutes": self.deploy_deadline_minutes,
        }


@dataclass(frozen=True)
class Catalog:
    platform: PlatformSpec
    gpus: dict[str, GpuSpec]
    engines: dict[EngineName, EngineSpec]
    models: dict[str, ModelEntry]
    models_by_served: dict[str, ModelEntry]
    model_order: tuple[str, ...]

    def to_view(self, path: str, error: CatalogLoadError | None = None) -> CatalogView:
        return CatalogView(
            path=path,
            error=error.to_view() if error else None,
            gpus=[
                GpuView(
                    id=g.id,
                    vram_gib=g.vram_gib,
                    disk_gib=g.disk_gib,
                    disk_estimated=g.disk_estimated,
                )
                for g in self.gpus.values()
            ],
            models=[
                CatalogModelView(
                    id=self.models[mid].id,
                    name=self.models[mid].name,
                    kind=self.models[mid].kind,
                    engine=self.models[mid].engine,
                    served_name=self.models[mid].served_name,
                    route_prefix=self.models[mid].route_prefix,
                    vram_gib=self.models[mid].vram_gib,
                    disk_gib=self.models[mid].disk_gib,
                    note=self.models[mid].note,
                )
                for mid in self.model_order
            ],
            max_machines_per_account=self.platform.max_machines_per_account,
        )


EngineValidator = Callable[[dict[str, Any], str, int | None], None]


def _is_positive_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0


def _is_nonneg_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _validate_vllm_entry(raw: dict[str, Any], entry_id: str, line: int | None) -> None:
    if raw.get("kind") != ModelKind.llm.value:
        raise CatalogLoadError(
            f"条目 {entry_id} 使用 vllm 引擎时 kind 必须为 llm",
            line=line,
            entry=entry_id,
        )
    repo = raw.get("repo")
    revision = raw.get("revision")
    if not isinstance(repo, str) or not repo.strip():
        raise CatalogLoadError(f"条目 {entry_id} 缺少 repo", line=line, entry=entry_id)
    if not isinstance(revision, str) or not revision.strip():
        raise CatalogLoadError(f"条目 {entry_id} 缺少 revision", line=line, entry=entry_id)
    args = raw.get("engine_args")
    if not isinstance(args, dict):
        raise CatalogLoadError(
            f"条目 {entry_id} 缺少 engine_args 对象", line=line, entry=entry_id
        )
    if not _is_positive_int(args.get("max_model_len")):
        raise CatalogLoadError(
            f"条目 {entry_id} 的 engine_args.max_model_len 必须为正整数",
            line=line,
            entry=entry_id,
        )
    extra = args.get("extra_args", [])
    if not isinstance(extra, list) or not all(isinstance(x, str) for x in extra):
        raise CatalogLoadError(
            f"条目 {entry_id} 的 engine_args.extra_args 必须为字符串数组",
            line=line,
            entry=entry_id,
        )
    for token in extra:
        flag = token.split("=", 1)[0]
        if flag in _RESERVED_VLLM_FLAGS:
            raise CatalogLoadError(
                f"条目 {entry_id} 的 extra_args 不允许覆盖托管参数 {flag}",
                line=line,
                entry=entry_id,
            )
    env = args.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        raise CatalogLoadError(
            f"条目 {entry_id} 的 engine_args.env 必须为字符串键值对象",
            line=line,
            entry=entry_id,
        )


# Phase 2 registers EngineName.comfyui validator here without modifying core catalog logic.
ENGINE_VALIDATORS: dict[EngineName, EngineValidator] = {
    EngineName.vllm: _validate_vllm_entry,
}


def register_engine_validator(engine: EngineName, validator: EngineValidator) -> None:
    ENGINE_VALIDATORS[engine] = validator


def _find_key_line(raw_text: str, key: str) -> int | None:
    pattern = re.compile(rf'"{re.escape(key)}"\s*:')
    for idx, line in enumerate(raw_text.splitlines(), start=1):
        if pattern.search(line):
            return idx
    return None


def _find_entry_line(raw_text: str, entry_id: str | None) -> int | None:
    if entry_id:
        pattern = re.compile(rf'"id"\s*:\s*"{re.escape(entry_id)}"')
        for idx, line in enumerate(raw_text.splitlines(), start=1):
            if pattern.search(line):
                return idx
    return _find_key_line(raw_text, "models")


def parse_catalog_text(raw_text: str) -> Catalog:
    """Parse and strictly validate models.json text."""
    try:
        doc = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise CatalogLoadError(f"JSON 语法错误：{exc.msg}", line=exc.lineno) from exc

    if not isinstance(doc, dict):
        raise CatalogLoadError("目录顶层必须是 JSON 对象", line=1)

    # 1. platform
    raw_platform = doc.get("platform")
    plat_line = _find_key_line(raw_text, "platform")
    if not isinstance(raw_platform, dict):
        raise CatalogLoadError("缺少 platform 段", line=plat_line)
    max_machines = raw_platform.get("max_machines_per_account")
    if not _is_positive_int(max_machines):
        raise CatalogLoadError(
            "platform.max_machines_per_account 必须为正整数",
            line=_find_key_line(raw_text, "max_machines_per_account") or plat_line,
        )
    platform = PlatformSpec(max_machines_per_account=max_machines)

    # 2. gpus
    raw_gpus = doc.get("gpus")
    gpus_line = _find_key_line(raw_text, "gpus")
    if not isinstance(raw_gpus, dict) or not raw_gpus:
        raise CatalogLoadError("缺少非空 gpus 表", line=gpus_line)
    gpus: dict[str, GpuSpec] = {}
    for gpu_id, spec in raw_gpus.items():
        g_line = _find_key_line(raw_text, gpu_id) or gpus_line
        if not isinstance(gpu_id, str) or not gpu_id.strip() or not isinstance(spec, dict):
            raise CatalogLoadError(f"GPU 条目 {gpu_id!r} 结构无效", line=g_line, entry=str(gpu_id))
        if not _is_positive_number(spec.get("vram_gib")):
            raise CatalogLoadError(
                f"GPU {gpu_id} 缺少正数 vram_gib", line=g_line, entry=gpu_id
            )
        if not _is_positive_number(spec.get("disk_gib")):
            raise CatalogLoadError(
                f"GPU {gpu_id} 缺少正数 disk_gib", line=g_line, entry=gpu_id
            )
        est = spec.get("disk_estimated", False)
        if not isinstance(est, bool):
            raise CatalogLoadError(
                f"GPU {gpu_id} 的 disk_estimated 必须为布尔值", line=g_line, entry=gpu_id
            )
        gpus[gpu_id] = GpuSpec(
            id=gpu_id,
            vram_gib=float(spec["vram_gib"]),
            disk_gib=float(spec["disk_gib"]),
            disk_estimated=est,
        )

    # 3. engines
    raw_engines = doc.get("engines")
    eng_line = _find_key_line(raw_text, "engines")
    if not isinstance(raw_engines, dict) or not raw_engines:
        raise CatalogLoadError("缺少非空 engines 表", line=eng_line)
    engines: dict[EngineName, EngineSpec] = {}
    for eng_key, spec in raw_engines.items():
        line = _find_key_line(raw_text, eng_key) or eng_line
        try:
            eng_enum = EngineName(eng_key)
        except ValueError as exc:
            raise CatalogLoadError(f"未知引擎 {eng_key!r}", line=line, entry=str(eng_key)) from exc
        if not isinstance(spec, dict) or not _is_nonneg_number(spec.get("disk_gib")):
            raise CatalogLoadError(
                f"引擎 {eng_key} 缺少非负数 disk_gib", line=line, entry=eng_key
            )
        engines[eng_enum] = EngineSpec(name=eng_enum, disk_gib=float(spec["disk_gib"]))

    # 4. models
    raw_models = doc.get("models")
    models_line = _find_key_line(raw_text, "models")
    if not isinstance(raw_models, list) or not raw_models:
        raise CatalogLoadError("缺少非空 models 列表", line=models_line)

    models: dict[str, ModelEntry] = {}
    models_by_served: dict[str, ModelEntry] = {}
    order: list[str] = []

    for idx, item in enumerate(raw_models):
        if not isinstance(item, dict):
            raise CatalogLoadError(f"models[{idx}] 必须是 JSON 对象", line=models_line)
        entry_id = item.get("id")
        if not isinstance(entry_id, str) or not entry_id.strip():
            raise CatalogLoadError(f"models[{idx}] 缺少非空 id", line=models_line)
        line = _find_entry_line(raw_text, entry_id)
        if entry_id in models:
            raise CatalogLoadError(f"条目 id 重复：{entry_id}", line=line, entry=entry_id)

        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise CatalogLoadError(f"条目 {entry_id} 缺少 name", line=line, entry=entry_id)

        raw_kind = item.get("kind")
        try:
            kind = ModelKind(raw_kind)
        except ValueError as exc:
            raise CatalogLoadError(
                f"条目 {entry_id} 的 kind 无效：{raw_kind!r}", line=line, entry=entry_id
            ) from exc

        raw_engine = item.get("engine")
        try:
            engine = EngineName(raw_engine)
        except ValueError as exc:
            raise CatalogLoadError(
                f"条目 {entry_id} 的 engine 未注册：{raw_engine!r}", line=line, entry=entry_id
            ) from exc
        if engine not in engines:
            raise CatalogLoadError(
                f"条目 {entry_id} 的 engine {engine.value!r} 未在 engines 表中声明",
                line=line,
                entry=entry_id,
            )
        if engine not in ENGINE_VALIDATORS:
            raise CatalogLoadError(
                f"条目 {entry_id} 的 engine {engine.value!r} 尚未注册校验器",
                line=line,
                entry=entry_id,
            )

        served_name = item.get("served_name")
        if not isinstance(served_name, str) or not served_name.strip():
            raise CatalogLoadError(
                f"条目 {entry_id} 缺少 served_name", line=line, entry=entry_id
            )
        if served_name in models_by_served:
            raise CatalogLoadError(
                f"条目 {entry_id} 的 served_name 重复：{served_name}",
                line=line,
                entry=entry_id,
            )

        if not _is_positive_number(item.get("vram_gib")):
            raise CatalogLoadError(
                f"条目 {entry_id} 缺少正数 vram_gib", line=line, entry=entry_id
            )
        if not _is_positive_number(item.get("disk_gib")):
            raise CatalogLoadError(
                f"条目 {entry_id} 缺少正数 disk_gib", line=line, entry=entry_id
            )

        repo = item.get("repo")
        revision = item.get("revision")
        if repo is not None and (not isinstance(repo, str) or not repo.strip()):
            raise CatalogLoadError(f"条目 {entry_id} 的 repo 必须为非空字符串", line=line, entry=entry_id)
        if revision is not None and (not isinstance(revision, str) or not revision.strip()):
            raise CatalogLoadError(
                f"条目 {entry_id} 的 revision 必须为非空字符串", line=line, entry=entry_id
            )

        deadline_min = item.get("deploy_deadline_minutes")
        if deadline_min is not None and not _is_positive_number(deadline_min):
            raise CatalogLoadError(
                f"条目 {entry_id} 的 deploy_deadline_minutes 必须为正数",
                line=line,
                entry=entry_id,
            )
        note = item.get("note")
        if note is not None and not isinstance(note, str):
            raise CatalogLoadError(
                f"条目 {entry_id} 的 note 必须为字符串", line=line, entry=entry_id
            )

        ENGINE_VALIDATORS[engine](item, entry_id, line)

        entry = ModelEntry(
            id=entry_id,
            name=name,
            kind=kind,
            engine=engine,
            served_name=served_name,
            route_prefix=ROUTE_PREFIX[kind],
            vram_gib=float(item["vram_gib"]),
            disk_gib=float(item["disk_gib"]),
            repo=repo,
            revision=revision,
            engine_args=dict(item["engine_args"]),
            deploy_deadline_minutes=float(deadline_min) if deadline_min is not None else None,
            note=note,
        )
        models[entry_id] = entry
        models_by_served[served_name] = entry
        order.append(entry_id)

    return Catalog(
        platform=platform,
        gpus=gpus,
        engines=engines,
        models=models,
        models_by_served=models_by_served,
        model_order=tuple(order),
    )


def load_catalog(path: Path) -> Catalog:
    """Read and validate a catalog JSON file from disk."""
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CatalogLoadError(f"无法读取目录文件：{exc}") from exc
    return parse_catalog_text(raw_text)


class CatalogStore:
    """Stateful catalog holder retaining the last valid catalog when reload fails."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._last_good: Catalog | None = None
        self._error: CatalogLoadError | None = None

    @property
    def last_good(self) -> Catalog | None:
        return self._last_good

    @property
    def error(self) -> CatalogLoadError | None:
        return self._error

    @property
    def has_error(self) -> bool:
        return self._error is not None

    def reload(self) -> Catalog | None:
        """Reload catalog from disk; on error retain last_good and record error."""
        try:
            loaded = load_catalog(self.path)
        except CatalogLoadError as exc:
            self._error = exc
            return self._last_good
        self._last_good = loaded
        self._error = None
        return loaded

    def view(self) -> CatalogView:
        if self._last_good is not None:
            return self._last_good.to_view(str(self.path), self._error)
        return CatalogView(
            path=str(self.path),
            error=self._error.to_view() if self._error else None,
            gpus=[],
            models=[],
            max_machines_per_account=1,
        )


# Auto-register built-in Phase 2 engine validator on catalog module load.
from manager import catalog_comfy as _catalog_comfy  # noqa: E402, F401
