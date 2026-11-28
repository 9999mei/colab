"""生成 schema and fill for a bundled workflow, from the entry node as the instance defines it.

The entry node's classic INPUT_TYPES (returned verbatim by the instance's /object_info) is the single
source of the parameters; the workflow file's marks give the entry node and the progress stages
(comfy_assets/workflows/workflow_format.py); the upload limit comes from the machine's stored plan.

A bool param may declare `colab_requires`: weights (by role) it needs, optionally only while a media
param has items (or has none). A target that lacks weights says so in `unavailable` (role -> what is
missing), which the schema turns into the reason of each requirement, and `fill` refuses to switch such
a param on, so a request the target cannot run is refused before it is queued.
"""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from comfy_assets.custom_nodes.colab_routers.media import join_specs
from comfy_assets.workflows.workflow_format import WorkflowFormatError, find_entry, stages
from manager.contract import (
    ParamMediaView,
    ParamOptionView,
    ParamRequireView,
    ParamView,
    WorkflowSchemaView,
)

_SCALAR_TYPES = {"STRING": "string", "INT": "int", "FLOAT": "float", "BOOLEAN": "bool"}
_MEDIA_KINDS = ("image", "video", "audio", "mask")


class WorkflowSchemaError(ValueError):
    """The workflow or the entry node definition cannot be turned into a form (names what is wrong)."""


def max_upload_bytes(plan_entry: Mapping[str, Any]) -> int | None:
    """The limit the instance was launched with (agent passes --max-upload-size MB), or None when the
    model sets none and ComfyUI keeps its own default, which the manager does not repeat."""
    mb = plan_entry.get("engine_args", {}).get("max_upload_mb")
    if mb is None:
        return None
    return round(mb * 1024 * 1024)  # ComfyUI: client_max_size = round(MB * 1024 * 1024)


def missing_weights_reason(missing: Sequence[str]) -> str:
    """The one sentence for weights a target lacks: the first item ("<label>需要 <file>") and how many more."""
    more = f"（另有 {len(missing) - 1} 项）" if len(missing) > 1 else ""
    return f"本机缺少权重：{missing[0]}{more}，可在本机设置里改选"


def _number(opts: Mapping[str, Any], key: str) -> int | float | None:
    value = opts.get(key)
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _media_view(name: str, media: Any) -> ParamMediaView:
    if not isinstance(media, dict) or media.get("kind") not in _MEDIA_KINDS:
        raise WorkflowSchemaError(f"入口参数 {name} 的 colab_media 无效：{media!r}")
    maximum, base = media.get("max"), media.get("base")
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
        raise WorkflowSchemaError(f"入口参数 {name} 的 colab_media.max 必须是正整数：{media!r}")
    if media["kind"] == "mask":
        if maximum != 1 or not isinstance(base, str) or not base:
            raise WorkflowSchemaError(f"入口参数 {name} 的遮罩 colab_media 必须是 max 1，并用 base 指明所画的图片参数：{media!r}")
    elif base is not None:
        raise WorkflowSchemaError(f"入口参数 {name} 的 colab_media 只有遮罩可以带 base：{media!r}")
    tag = media.get("tag")
    if tag is not None and media["kind"] == "mask":
        raise WorkflowSchemaError(f"入口参数 {name} 的遮罩 colab_media 不能带 tag：{media!r}")
    # the page puts the item's position where "{n}" is, so the text must hold exactly one
    if tag is not None and (not isinstance(tag, str) or tag.count("{n}") != 1):
        raise WorkflowSchemaError(f"入口参数 {name} 的 colab_media.tag 必须是正好含一个 {{n}} 的文字：{media!r}")
    return ParamMediaView(kind=media["kind"], max=maximum, base=base, tag=tag)


def _requires(name: str, raw: Any, unavailable: Mapping[str, str]) -> list[ParamRequireView]:
    """The param's `colab_requires`, each with why this target cannot meet it (None when it can)."""
    if raw is None:
        return []
    if not isinstance(raw, list) or not raw:
        raise WorkflowSchemaError(f"入口参数 {name} 的 colab_requires 必须是非空列表：{raw!r}")
    out = []
    for item in raw:
        roles = item.get("roles") if isinstance(item, dict) else None
        media_param, media_present = (item.get("media_param"), item.get("media_present")) if isinstance(item, dict) else (None, None)
        if (
            not isinstance(item, dict)
            or set(item) - {"roles", "media_param", "media_present"}
            or not isinstance(roles, list)
            or not roles
            or not all(isinstance(r, str) and r for r in roles)
            or (media_param is None) != (media_present is None)
            or (media_param is not None and (not isinstance(media_param, str) or not isinstance(media_present, bool)))
        ):
            raise WorkflowSchemaError(f"入口参数 {name} 的 colab_requires 项无效：{item!r}")
        missing = [unavailable[r] for r in roles if r in unavailable]
        out.append(
            ParamRequireView(
                roles=roles,
                media_param=media_param,
                media_present=media_present,
                reason=missing_weights_reason(missing) if missing else None,
            )
        )
    return out


def _param(name: str, spec: Any, unavailable: Mapping[str, str]) -> ParamView:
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
        "requires": _requires(name, opts.get("colab_requires"), unavailable),
        "seed": opts.get("colab_seed", False),
        "steps": opts.get("colab_steps", False),
    }
    if common["requires"] and kind != "BOOLEAN":
        raise WorkflowSchemaError(f"入口参数 {name} 不是开关，不能带 colab_requires")
    for flag in ("seed", "steps"):  # an integer param's own meaning (colab_seed / colab_steps)
        if not isinstance(common[flag], bool) or (common[flag] and kind != "INT"):
            raise WorkflowSchemaError(f"入口参数 {name} 的 colab_{flag} 必须是 true 且参数是整数：{opts.get(f'colab_{flag}')!r}")
    if isinstance(kind, list):
        labels = opts.get("colab_option_labels") or {}
        options = [ParamOptionView(value=v, label=str(labels.get(v, v))) for v in kind]
        return ParamView(type="enum", options=options, **common)
    media = opts.get("colab_media")
    if media is not None:
        if kind != "STRING":
            raise WorkflowSchemaError(f"入口参数 {name} 的 colab_media 无效：{media!r}")
        return ParamView(type="media", media=_media_view(name, media), **common)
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


def _check_references(params: list[ParamView]) -> None:
    """A mask is drawn on an image param, and a requirement's condition names a media param of the form."""
    media = {p.name: p.media for p in params if p.media is not None}
    for p in params:
        if p.media is not None and p.media.kind == "mask":
            base = media.get(p.media.base or "")
            if base is None or base.kind != "image":
                raise WorkflowSchemaError(f"入口参数 {p.name} 的 colab_media.base {p.media.base!r} 不是图片参数")
        for req in p.requires:
            if req.media_param is not None and req.media_param not in media:
                raise WorkflowSchemaError(f"入口参数 {p.name} 的 colab_requires 引用了不是素材的参数 {req.media_param!r}")


def build_schema(
    workflow_name: str,
    workflow: Mapping[str, Any],
    node_info: Mapping[str, Any],
    *,
    max_upload_bytes: int | None,
    unavailable: Mapping[str, str] | None = None,
) -> WorkflowSchemaView:
    """workflow: the file the target runs (the bundled file, or its form for a target that lacks some
    weights); node_info: the instance's /object_info entry for the entry class; max_upload_bytes: the
    limit the instance was launched with (None: none declared); unavailable: role -> what the target lacks
    of it, which the requirements of the params that need the role report as their reason."""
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
    params = [_param(name, spec, unavailable or {}) for name, spec in specs.items()]
    _check_references(params)
    return WorkflowSchemaView(
        workflow=workflow_name,
        entry_node=entry.node_id,
        entry_class=entry.class_type,
        params=params,
        stages=stage_order,
        node_stages={node_id: stage_order.index(stage) for node_id, stage in by_node.items()},
        max_upload_bytes=max_upload_bytes,
    )


def _media_value(name: str, value: Any) -> str:
    """A media parameter arrives as the uploaded file names, in order (encoded as the router reads them)."""
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise WorkflowSchemaError(f"参数 {name} 应为上传后返回的文件名列表，收到 {value!r}")
    return join_specs(value)


def _applies(req: ParamRequireView, params: Mapping[str, Any]) -> bool:
    """Whether the requirement is in force for these values: always, or while its media param has items / none."""
    if req.media_param is None:
        return True
    value = params.get(req.media_param)
    return (isinstance(value, list) and len(value) > 0) == req.media_present


def fill(
    workflow: Mapping[str, Any],
    schema: WorkflowSchemaView,
    params: Mapping[str, Any],
    *,
    ignored: Collection[str] = (),
) -> dict[str, Any]:
    """A copy of `workflow` whose entry node takes `params`; no other node changes.

    The keys must be exactly the entry node's inputs and every one is sent, also the ones `ignored` names (the
    params that have no effect in the request's mode: the entry node itself treats them as absent). Values are
    checked by the instance on submit, except that a switch the target cannot run (an applicable requirement
    with a reason) stays off; the requirements of an ignored param are not asked.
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
    for param in schema.params:
        if params[param.name] is True and param.name not in ignored:
            for req in param.requires:
                if req.reason is not None and _applies(req, params):
                    raise WorkflowSchemaError(req.reason)
    return filled
