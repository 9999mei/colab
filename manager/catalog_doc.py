"""Raw `models.json` document I/O: read with fingerprint, change one entry, canonical text, atomic write.

The writer works on the raw JSON document, never on re-serialized typed entries (typed entries turn
`65` into `65.0`). The catalog file is kept in the canonical form `render()` produces
(`json.dumps(indent=2, ensure_ascii=False)` + newline), so changing one entry leaves every other
entry's text as it was. Logic layer: no validation, locking, or policy here.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from manager.atomic_file import write_atomic


class CatalogDocError(Exception):
    """The catalog file cannot be read, parsed, or changed as asked."""


@dataclass(frozen=True)
class CatalogDocument:
    text: str
    data: dict[str, Any]
    fingerprint: str


def fingerprint(text: str) -> str:
    """sha256 of the file's UTF-8 bytes: what a draft was checked against."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def render(data: dict[str, Any]) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def read_document(path: Path) -> CatalogDocument:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise CatalogDocError(f"无法读取目录文件 {path}：{exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CatalogDocError(f"目录文件 {path} 不是有效 JSON（第 {exc.lineno} 行）：{exc.msg}") from exc
    if not isinstance(data, dict):
        raise CatalogDocError(f"目录文件 {path} 顶层必须是 JSON 对象")
    return CatalogDocument(text=text, data=data, fingerprint=fingerprint(text))


def _models(data: dict[str, Any]) -> list[Any]:
    models = data.get("models")
    if not isinstance(models, list):
        raise CatalogDocError("目录缺少 models 列表")
    return models


def _index_of(models: list[Any], entry_id: str) -> int | None:
    for idx, item in enumerate(models):
        if isinstance(item, dict) and item.get("id") == entry_id:
            return idx
    return None


def with_entry(data: dict[str, Any], entry: dict[str, Any], *, replace_id: str | None) -> dict[str, Any]:
    """A copy of `data` with `entry` replacing the model `replace_id` in place, or appended when None."""
    out = copy.deepcopy(data)
    models = _models(out)
    if replace_id is None:
        models.append(copy.deepcopy(entry))
        return out
    idx = _index_of(models, replace_id)
    if idx is None:
        raise CatalogDocError(f"目录中没有条目 {replace_id}")
    models[idx] = copy.deepcopy(entry)
    return out


def without_entry(data: dict[str, Any], entry_id: str) -> dict[str, Any]:
    """A copy of `data` without the model `entry_id`."""
    out = copy.deepcopy(data)
    models = _models(out)
    idx = _index_of(models, entry_id)
    if idx is None:
        raise CatalogDocError(f"目录中没有条目 {entry_id}")
    del models[idx]
    return out


def write_document(path: Path, text: str) -> None:
    """Replace `path` atomically with `text`, keeping the file's permission bits."""
    write_atomic(path, text, mode=path.stat().st_mode & 0o777 if path.exists() else 0o644)
