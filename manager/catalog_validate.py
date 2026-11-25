"""The one catalog validator: a whole models.json document in, every reason out.

Loading the file, the form's check, and every write (add, edit, delete) call `validate_document`
on the resulting whole document, so a write can never produce a file that does not load.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from manager.catalog_comfy import (
    HEX40_RE,
    AddReason,
    runtime_problems,
    validate_comfyui_entry,
)
from manager.contract import CatalogReasonView, EngineName, ModelKind

_RESERVED_VLLM_FLAGS: frozenset[str] = frozenset(
    {"--host", "--port", "--served-model-name", "--gpu-memory-utilization"}
)


def find_key_line(text: str, key: str) -> int | None:
    pattern = re.compile(rf'"{re.escape(key)}"\s*:')
    for idx, line in enumerate(text.splitlines(), start=1):
        if pattern.search(line):
            return idx
    return None


def find_entry_line(text: str, entry_id: str | None) -> int | None:
    if entry_id:
        pattern = re.compile(rf'"id"\s*:\s*"{re.escape(entry_id)}"')
        for idx, line in enumerate(text.splitlines(), start=1):
            if pattern.search(line):
                return idx
    return find_key_line(text, "models")


def _is_positive_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0


def _is_nonneg_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _is_text(val: Any) -> bool:
    return isinstance(val, str) and bool(val.strip())


class _Reasons:
    def __init__(self, text: str) -> None:
        self.text = text
        self.items: list[CatalogReasonView] = []

    def add(self, message: str, *, line: int | None = None, entry: str | None = None) -> None:
        self.items.append(CatalogReasonView(message=message, entry=entry, line=line))

    def for_entry(self, entry_id: str) -> AddReason:
        line = find_entry_line(self.text, entry_id)

        def add(message: str, *, file_index: int | None = None) -> None:
            self.items.append(
                CatalogReasonView(
                    message=f"条目 {entry_id} {message}",
                    entry=entry_id,
                    line=line,
                    file_index=file_index,
                )
            )

        return add


def validate_document(doc: Any, *, text: str, project_root: Path) -> list[CatalogReasonView]:
    """All reasons the document `doc` (parsed from `text`) cannot be loaded; empty when valid.

    `project_root` is the repository root that holds comfy_assets/ (bundled nodes and workflows).
    """
    reasons = _Reasons(text)
    if not isinstance(doc, dict):
        reasons.add("目录顶层必须是 JSON 对象", line=1)
        return reasons.items
    _check_platform(doc.get("platform"), reasons)
    _check_gpus(doc.get("gpus"), reasons)
    engines, runtimes = _check_engines(doc.get("engines"), reasons)
    _check_models(doc.get("models"), reasons, engines=engines, runtimes=runtimes, project_root=project_root)
    return reasons.items


def _check_platform(raw: Any, reasons: _Reasons) -> None:
    line = find_key_line(reasons.text, "platform")
    if not isinstance(raw, dict):
        reasons.add("缺少 platform 段", line=line)
        return
    if not _is_positive_int(raw.get("max_machines_per_account")):
        reasons.add(
            "platform.max_machines_per_account 必须为正整数",
            line=find_key_line(reasons.text, "max_machines_per_account") or line,
        )


def _check_gpus(raw: Any, reasons: _Reasons) -> None:
    gpus_line = find_key_line(reasons.text, "gpus")
    if not isinstance(raw, dict) or not raw:
        reasons.add("缺少非空 gpus 表", line=gpus_line)
        return
    for gpu_id, spec in raw.items():
        line = find_key_line(reasons.text, gpu_id) or gpus_line
        if not _is_text(gpu_id) or not isinstance(spec, dict):
            reasons.add(f"GPU 条目 {gpu_id!r} 结构无效", line=line, entry=str(gpu_id))
            continue
        if not _is_positive_number(spec.get("vram_gib")):
            reasons.add(f"GPU {gpu_id} 缺少正数 vram_gib", line=line, entry=gpu_id)
        if not _is_positive_number(spec.get("disk_gib")):
            reasons.add(f"GPU {gpu_id} 缺少正数 disk_gib", line=line, entry=gpu_id)
        if not isinstance(spec.get("disk_estimated", False), bool):
            reasons.add(f"GPU {gpu_id} 的 disk_estimated 必须为布尔值", line=line, entry=gpu_id)
        if not isinstance(spec.get("high_mem", False), bool):
            reasons.add(f"GPU {gpu_id} 的 high_mem 必须为布尔值", line=line, entry=gpu_id)


def _check_engines(raw: Any, reasons: _Reasons) -> tuple[set[EngineName], Mapping[str, Any]]:
    """Declared engines and the ComfyUI runtimes (by name) that models may reference."""
    eng_line = find_key_line(reasons.text, "engines")
    if not isinstance(raw, dict) or not raw:
        reasons.add("缺少非空 engines 表", line=eng_line)
        return set(), {}
    engines: set[EngineName] = set()
    runtimes: Mapping[str, Any] = {}
    for eng_key, spec in raw.items():
        line = find_key_line(reasons.text, eng_key) or eng_line
        try:
            engine = EngineName(eng_key)
        except ValueError:
            reasons.add(f"未知引擎 {eng_key!r}", line=line, entry=str(eng_key))
            continue
        engines.add(engine)
        if not isinstance(spec, dict) or not _is_nonneg_number(spec.get("disk_gib")):
            reasons.add(f"引擎 {eng_key} 缺少非负数 disk_gib", line=line, entry=eng_key)
        if engine == EngineName.comfyui and isinstance(spec, dict):
            runtimes = _check_runtimes(spec.get("runtimes"), reasons)
    return engines, runtimes


def _check_runtimes(raw: Any, reasons: _Reasons) -> Mapping[str, Any]:
    line = find_key_line(reasons.text, "runtimes")
    if not isinstance(raw, dict):
        reasons.add("engines.comfyui.runtimes 必须为对象（运行时名称 → 定义）", line=line)
        return {}
    for name, spec in raw.items():
        name_line = find_key_line(reasons.text, name) or line
        if not _is_text(name):
            reasons.add(f"运行时名称 {name!r} 无效", line=name_line)
        for problem in runtime_problems(spec):
            reasons.add(f"运行时 {name} {problem}", line=name_line)
    return raw


def _check_models(
    raw: Any,
    reasons: _Reasons,
    *,
    engines: set[EngineName],
    runtimes: Mapping[str, Any],
    project_root: Path,
) -> None:
    models_line = find_key_line(reasons.text, "models")
    if not isinstance(raw, list) or not raw:
        reasons.add("缺少非空 models 列表", line=models_line)
        return
    seen_ids: set[str] = set()
    seen_served: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            reasons.add(f"models[{idx}] 必须是 JSON 对象", line=models_line)
            continue
        entry_id = item.get("id")
        if not _is_text(entry_id):
            reasons.add(f"models[{idx}] 缺少非空 id", line=models_line)
            continue
        add = reasons.for_entry(entry_id)
        if entry_id in seen_ids:
            add(f"id 重复：{entry_id}")
        seen_ids.add(entry_id)
        served_name = item.get("served_name")
        if _is_text(served_name):
            if served_name in seen_served:
                add(f"的 served_name 重复：{served_name}")
            seen_served.add(served_name)
        _check_common_fields(item, add=add, engines=engines)
        engine = item.get("engine")
        if engine == EngineName.vllm.value:
            _check_vllm_entry(item, add=add)
        elif engine == EngineName.comfyui.value:
            validate_comfyui_entry(item, add=add, runtimes=runtimes, project_root=project_root)


def _check_common_fields(item: dict[str, Any], *, add: AddReason, engines: set[EngineName]) -> None:
    if not _is_text(item.get("name")):
        add("缺少 name")
    raw_kind = item.get("kind")
    if raw_kind not in {k.value for k in ModelKind}:
        add(f"的 kind 无效：{raw_kind!r}")
    raw_engine = item.get("engine")
    if raw_engine not in {e.value for e in EngineName}:
        add(f"的 engine 未注册：{raw_engine!r}")
    elif EngineName(raw_engine) not in engines:
        add(f"的 engine {raw_engine!r} 未在 engines 表中声明")
    if not _is_text(item.get("served_name")):
        add("缺少 served_name")
    if not _is_positive_number(item.get("vram_gib")):
        add("缺少正数 vram_gib")
    if not _is_positive_number(item.get("disk_gib")):
        add("缺少正数 disk_gib")
    for key in ("repo", "revision"):
        if key in item and item[key] is not None and not _is_text(item[key]):
            add(f"的 {key} 必须为非空字符串")
    deadline = item.get("deploy_deadline_minutes")
    if deadline is not None and not _is_positive_number(deadline):
        add("的 deploy_deadline_minutes 必须为正数")
    note = item.get("note")
    if note is not None and not isinstance(note, str):
        add("的 note 必须为字符串")


def _check_vllm_entry(item: dict[str, Any], *, add: AddReason) -> None:
    if item.get("kind") != ModelKind.llm.value:
        add("使用 vllm 引擎时 kind 必须为 llm")
    if not _is_text(item.get("repo")):
        add("缺少 repo")
    revision = item.get("revision")
    if not _is_text(revision):
        add("缺少 revision")
    elif not HEX40_RE.match(revision):
        add("的 revision 必须为 40 位小写十六进制提交哈希")
    args = item.get("engine_args")
    if not isinstance(args, dict):
        add("缺少 engine_args 对象")
        return
    if not _is_positive_int(args.get("max_model_len")):
        add("的 engine_args.max_model_len 必须为正整数")
    extra = args.get("extra_args", [])
    if not isinstance(extra, list) or not all(isinstance(x, str) for x in extra):
        add("的 engine_args.extra_args 必须为字符串数组")
    else:
        for token in extra:
            flag = token.split("=", 1)[0]
            if flag in _RESERVED_VLLM_FLAGS:
                add(f"的 extra_args 不允许覆盖托管参数 {flag}")
    env = args.get("env", {})
    if not isinstance(env, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env.items()
    ):
        add("的 engine_args.env 必须为字符串键值对象")
