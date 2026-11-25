"""The one rule for how a bundled ComfyUI workflow file marks its entry node and progress stages.

A workflow file is an API-format prompt: every top-level key is a node `{class_type, inputs, _meta}`.
ComfyUI reads only `_meta.title` (execution.py:1176-1222 at the pinned commit), so the marks live in
each node's `_meta`:
  _meta.colab_entry: true      on the one node whose inputs are the workflow's user parameters
  _meta.colab_stage: "<name>"  on nodes, naming the progress stage they belong to
Builders write the marks; the catalog validator, 生成, and tests read them. Stdlib only.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

ENTRY_KEY = "colab_entry"
STAGE_KEY = "colab_stage"


class WorkflowFormatError(ValueError):
    """Raised when a workflow's marks are malformed (several entries, a non-boolean mark, ...)."""


@dataclass(frozen=True)
class EntryRef:
    node_id: str
    class_type: str


def _meta(node: dict[str, Any]) -> dict[str, Any]:
    meta = node.setdefault("_meta", {})
    if not isinstance(meta, dict):
        raise WorkflowFormatError(f"node _meta must be an object, got {type(meta).__name__}")
    return meta


def mark_entry(node: dict[str, Any]) -> dict[str, Any]:
    """Mark `node` as the workflow's entry node (builders only)."""
    _meta(node)[ENTRY_KEY] = True
    return node


def set_stage(node: dict[str, Any], stage: str) -> dict[str, Any]:
    """Name the progress stage `node` belongs to (builders only)."""
    if not isinstance(stage, str) or not stage.strip():
        raise WorkflowFormatError("stage name must be a non-empty string")
    _meta(node)[STAGE_KEY] = stage
    return node


def _node_meta(node_id: str, node: Any) -> Mapping[str, Any]:
    if not isinstance(node, Mapping):
        raise WorkflowFormatError(f"node {node_id!r} must be an object")
    meta = node.get("_meta", {})
    if not isinstance(meta, Mapping):
        raise WorkflowFormatError(f"node {node_id!r} _meta must be an object")
    return meta


def find_entry(workflow: Mapping[str, Any]) -> EntryRef | None:
    """The node marked as entry, or None when the workflow has none; more than one is an error."""
    found: list[EntryRef] = []
    for node_id, node in workflow.items():
        meta = _node_meta(node_id, node)
        if ENTRY_KEY not in meta:
            continue
        if meta[ENTRY_KEY] is not True:
            raise WorkflowFormatError(f"node {node_id!r} _meta.{ENTRY_KEY} must be true, got {meta[ENTRY_KEY]!r}")
        class_type = node.get("class_type")
        if not isinstance(class_type, str) or not class_type.strip():
            raise WorkflowFormatError(f"entry node {node_id!r} has no class_type")
        found.append(EntryRef(node_id=str(node_id), class_type=class_type))
    if len(found) > 1:
        ids = ", ".join(ref.node_id for ref in found)
        raise WorkflowFormatError(f"workflow marks {len(found)} entry nodes ({ids}); at most one is allowed")
    return found[0] if found else None


def stages(workflow: Mapping[str, Any]) -> tuple[list[str], dict[str, str]]:
    """Stage names in first-appearance order, and node id -> stage for every node that has one."""
    order: list[str] = []
    by_node: dict[str, str] = {}
    for node_id, node in workflow.items():
        meta = _node_meta(node_id, node)
        if STAGE_KEY not in meta:
            continue
        stage = meta[STAGE_KEY]
        if not isinstance(stage, str) or not stage.strip():
            raise WorkflowFormatError(f"node {node_id!r} _meta.{STAGE_KEY} must be a non-empty string")
        by_node[str(node_id)] = stage
        if stage not in order:
            order.append(stage)
    return order, by_node
