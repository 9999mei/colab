"""生成 schema and fill for a bundled workflow, from the entry node as the instance defines it.

The entry node's classic INPUT_TYPES (returned verbatim by the instance's /object_info) is the single
source of the parameters; the workflow file's marks give the entry node and the progress stages
(comfy_assets/workflows/workflow_format.py); the upload limit comes from the machine's stored plan.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

from comfy_assets.custom_nodes.colab_routers.media import join_specs
from comfy_assets.workflows.workflow_format import WorkflowFormatError, find_entry, stages
from manager.contract import ParamMediaView, ParamOptionView, ParamView, WorkflowSchemaView

_SCALAR_TYPES = {"STRING": "string", "INT": "int", "FLOAT": "float", "BOOLEAN": "bool"}
_MEDIA_KINDS = ("image", "video", "audio")


class WorkflowSchemaError(ValueError):
    """The workflow or the entry node definition cannot be turned into a form (names what is wrong)."""


def max_upload_bytes(plan_entry: Mapping[str, Any]) -> int | None:
    """The limit the instance was launched with (agent passes --max-upload-size MB), or None when the
    model sets none and ComfyUI keeps its own default, which the manager does not repeat."""
    mb = plan_entry.get("engine_args", {}).get("max_upload_mb")
    if mb is None:
        return None
    return round(mb * 1024 * 1024)  # ComfyUI: client_max_size = round(MB * 1024 * 1024)


def _number(opts: Mapping[str, Any], key: str) -> int | float | None:
    value = opts.get(key)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _param(name: str, spec: Any) -> ParamView:
    if not isinstance(spec, list) or not spec:
        raise WorkflowSchemaError(f"入口参数 {name} 的定义无效：{spec!r}")
    kind = spec[0]
    opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
    if "default" not in opts:
        raise WorkflowSchemaError(f"入口参数 {name} 没有默认值")
    common = {
        "name": name,
        "label": str(opts.get("display_name") or name),  # ComfyUI shows the input name when unset
        "default": opts["default"],
        "tooltip": opts.get("tooltip"),
        "advanced": bool(opts.get("advanced", False)),
    }
    if isinstance(kind, list):
        labels = opts.get("colab_option_labels") or {}
        options = [ParamOptionView(value=v, label=str(labels.get(v, v))) for v in kind]
        return ParamView(type="enum", options=options, **common)
    media = opts.get("colab_media")
    if media is not None:
        if kind != "STRING" or not isinstance(media, dict) or media.get("kind") not in _MEDIA_KINDS:
            raise WorkflowSchemaError(f"入口参数 {name} 的 colab_media 无效：{media!r}")
        return ParamView(type="media", media=ParamMediaView(kind=media["kind"], max=media["max"]), **common)
    if kind not in _SCALAR_TYPES:
        raise WorkflowSchemaError(f"入口参数 {name} 的类型 {kind!r} 不能由表单填写")
    return ParamView(
        type=_SCALAR_TYPES[kind],
        min=_number(opts, "min"),
        max=_number(opts, "max"),
        step=_number(opts, "step"),
        multiline=bool(opts.get("multiline", False)),
        **common,
    )


def build_schema(
    workflow_name: str,
    workflow: Mapping[str, Any],
    node_info: Mapping[str, Any],
    plan_entry: Mapping[str, Any],
) -> WorkflowSchemaView:
    """workflow: the bundled file the machine was deployed with; node_info: the instance's
    /object_info entry for the entry class; plan_entry: the machine's stored plan entry."""
    try:
        entry = find_entry(workflow)
        stage_order, by_node = stages(workflow)
    except WorkflowFormatError as exc:
        raise WorkflowSchemaError(f"工作流 {workflow_name} 的标记无效：{exc}") from exc
    if entry is None:
        raise WorkflowSchemaError(f"工作流 {workflow_name} 没有入口节点")
    inputs = node_info.get("input")
    if not isinstance(inputs, dict):
        raise WorkflowSchemaError(f"实例上的节点 {entry.class_type} 没有输入定义")
    specs = {**inputs.get("required", {}), **inputs.get("optional", {})}
    return WorkflowSchemaView(
        workflow=workflow_name,
        entry_node=entry.node_id,
        entry_class=entry.class_type,
        params=[_param(name, spec) for name, spec in specs.items()],
        stages=stage_order,
        node_stages={node_id: stage_order.index(stage) for node_id, stage in by_node.items()},
        max_upload_bytes=max_upload_bytes(plan_entry),
    )


def _media_value(name: str, value: Any) -> str:
    """A media parameter arrives as the uploaded file names, in order (encoded as the router reads them)."""
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise WorkflowSchemaError(f"参数 {name} 应为上传后返回的文件名列表，收到 {value!r}")
    return join_specs(value)


def fill(workflow: Mapping[str, Any], schema: WorkflowSchemaView, params: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of `workflow` whose entry node takes `params`; no other node changes.

    The keys must be exactly the entry node's inputs; values are checked by the instance on submit.
    """
    names = [p.name for p in schema.params]
    missing = [n for n in names if n not in params]
    unknown = [k for k in params if k not in names]
    if missing or unknown:
        raise WorkflowSchemaError(
            "参数必须正好是入口节点的输入"
            + (f"；缺少 {', '.join(missing)}" if missing else "")
            + (f"；多出 {', '.join(unknown)}" if unknown else "")
        )
    media = {p.name for p in schema.params if p.type == "media"}
    filled = copy.deepcopy(dict(workflow))
    filled[schema.entry_node]["inputs"] = {
        name: _media_value(name, params[name]) if name in media else params[name] for name in names
    }
    return filled
