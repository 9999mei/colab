"""The one rule for how a bundled ComfyUI workflow file marks its entry node, progress stages, and weights.

A workflow file is an API-format prompt: every top-level key is a node `{class_type, inputs, _meta}`.
ComfyUI reads only `_meta.title` (execution.py:1176-1222 at the pinned commit), so the marks live in
each node's `_meta`:
  _meta.colab_entry: true      on the one node whose inputs are the workflow's user parameters
  _meta.colab_stage: "<name>"  on nodes, naming the progress stage they belong to
  _meta.colab_weight: {"role", "input", "label"}
                               on every loader node: the catalog file role, the loader input that holds
                               the file name, and the Chinese label of the role
Builders write the marks; the catalog validator, 生成, and tests read them. Stdlib only.

A graph is checked by ComfyUI as a whole: every linked loader is validated, lazy branches included, and a
file name the instance does not list rejects the prompt. `with_weights` and `prune_roles` therefore make
the graph for an instance that has other file names, or lacks the files of some roles, before it is sent.
"""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

ENTRY_KEY = "colab_entry"
STAGE_KEY = "colab_stage"
WEIGHT_KEY = "colab_weight"
# A lazy switch (comfy_extras/nodes_logic.py): both branches are optional links of the same type.
SWITCH_CLASS = "ComfySwitchNode"
_BRANCHES = ("on_true", "on_false")


class WorkflowFormatError(ValueError):
    """Raised when a workflow's marks are malformed (several entries, a non-boolean mark, ...)."""


@dataclass(frozen=True)
class EntryRef:
    node_id: str
    class_type: str


@dataclass(frozen=True)
class WeightRef:
    """One marked loader: the role it serves, the input that holds its file, and the file the workflow names."""

    node_id: str
    class_type: str
    role: str
    input: str
    label: str
    expected: str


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


def mark_weight(node: dict[str, Any], role: str, input: str, label: str) -> dict[str, Any]:  # noqa: A002
    """Mark `node` as the loader of catalog file `role`; its file name is the literal `node.inputs[input]` (builders only)."""
    for what, value in (("role", role), ("input", input), ("label", label)):
        if not isinstance(value, str) or not value.strip():
            raise WorkflowFormatError(f"weight {what} must be a non-empty string")
    if not isinstance(node.get("inputs", {}).get(input), str):
        raise WorkflowFormatError(f"weight input {input!r} of {node.get('class_type')!r} must hold a file name")
    _meta(node)[WEIGHT_KEY] = {"role": role, "input": input, "label": label}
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


def weights(workflow: Mapping[str, Any]) -> list[WeightRef]:
    """Every marked loader, in file order; a role may be marked once."""
    refs: list[WeightRef] = []
    for node_id, node in workflow.items():
        meta = _node_meta(node_id, node)
        if WEIGHT_KEY not in meta:
            continue
        mark = meta[WEIGHT_KEY]
        if not isinstance(mark, Mapping) or set(mark) != {"role", "input", "label"} or not all(
            isinstance(v, str) and v.strip() for v in mark.values()
        ):
            raise WorkflowFormatError(
                f"node {node_id!r} _meta.{WEIGHT_KEY} must be {{role, input, label}} of non-empty strings, got {mark!r}"
            )
        expected = (node.get("inputs") or {}).get(mark["input"])
        if not isinstance(expected, str) or not expected:
            raise WorkflowFormatError(
                f"node {node_id!r} marks input {mark['input']!r} as a weight file, but it holds {expected!r}"
            )
        if any(ref.role == mark["role"] for ref in refs):
            raise WorkflowFormatError(f"role {mark['role']!r} is marked on more than one node (second: {node_id!r})")
        refs.append(
            WeightRef(str(node_id), str(node.get("class_type")), mark["role"], mark["input"], mark["label"], expected)
        )
    return refs


def _refs_of(workflow: Mapping[str, Any], roles: Collection[str]) -> list[WeightRef]:
    refs = weights(workflow)
    unknown = sorted(set(roles) - {ref.role for ref in refs})
    if unknown:
        raise WorkflowFormatError(f"the workflow marks no loader for role(s) {', '.join(unknown)}")
    return [ref for ref in refs if ref.role in roles]


def with_weights(workflow: Mapping[str, Any], names: Mapping[str, str]) -> dict[str, Any]:
    """A copy whose loaders take the file named for their role in `names` (role -> file); other loaders keep theirs."""
    copied = copy.deepcopy(dict(workflow))
    for ref in _refs_of(workflow, names):
        copied[ref.node_id]["inputs"][ref.input] = names[ref.role]
    return copied


def is_link(value: Any) -> bool:
    """An input wired to another node's output: [node id, output index]."""
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)


def _lost_links(node: Mapping[str, Any], removed: set[str]) -> list[str]:
    """The inputs of `node` that link to a removed node."""
    return [name for name, value in (node.get("inputs") or {}).items() if is_link(value) and value[0] in removed]


def _keeps_other_branch(node: Mapping[str, Any], lost: list[str]) -> bool:
    """A lazy switch that lost exactly one branch while the other one is still wired."""
    return (
        node.get("class_type") == SWITCH_CLASS
        and len(lost) == 1
        and lost[0] in _BRANCHES
        and any(branch != lost[0] and branch in node["inputs"] for branch in _BRANCHES)
    )


def _reached(workflow: Mapping[str, Any], roots: Collection[str]) -> set[str]:
    """The roots and every node they link to, directly or through others."""
    reached: set[str] = set()
    todo = list(roots)
    while todo:
        node_id = todo.pop()
        if node_id in reached:
            continue
        reached.add(node_id)
        todo += [value[0] for value in (workflow[node_id].get("inputs") or {}).values() if is_link(value)]
    return reached


def prune_roles(workflow: Mapping[str, Any], roles: Collection[str]) -> dict[str, Any]:
    """A copy without the loaders of `roles` and every node that depends on one of them.

    A node depends on a removed node when one of its inputs links to it, and is removed with it. The
    exception is a lazy switch that loses exactly one of its two branches: it stays, with the other
    branch on both inputs, so it still answers whichever way it is switched. The entry node and the
    output nodes (nodes nothing links to) must survive; when one would not, the roles cannot be dropped.
    Last, a node that no longer feeds an output (it fed only removed nodes, e.g. the resize before a
    removed upscaler) goes too; the entry node always stays.
    """
    removed = {ref.node_id for ref in _refs_of(workflow, roles)}
    pending = True
    while pending:
        pending = False
        for node_id, node in workflow.items():
            if node_id in removed:
                continue
            lost = _lost_links(node, removed)
            if not lost or _keeps_other_branch(node, lost):
                continue
            removed.add(node_id)
            pending = True

    linked = {value[0] for node in workflow.values() for value in (node.get("inputs") or {}).values() if is_link(value)}
    entry = find_entry(workflow)
    for node_id in workflow:  # in file order, so that the node named is always the same
        if node_id in removed and ((entry is not None and node_id == entry.node_id) or node_id not in linked):
            raise WorkflowFormatError(
                f"dropping role(s) {', '.join(sorted(roles))} would remove node {node_id!r}, "
                "which the workflow needs (its entry or an output)"
            )

    pruned = {node_id: copy.deepcopy(node) for node_id, node in workflow.items() if node_id not in removed}
    for node in pruned.values():
        lost = _lost_links(node, removed)
        if lost:  # a switch that lost one branch: the other branch answers for both
            kept = next(branch for branch in _BRANCHES if branch != lost[0])
            node["inputs"][lost[0]] = copy.deepcopy(node["inputs"][kept])
    roots = [node_id for node_id in pruned if node_id not in linked]
    if entry is not None:
        roots.append(entry.node_id)
    needed = _reached(pruned, roots)
    return {node_id: node for node_id, node in pruned.items() if node_id in needed}
