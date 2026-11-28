"""ComfyUI catalog rules: runtimes, one model entry, bundled assets, and loader file names.

Every rule reports through `add` and keeps going, so the one validator (`manager/catalog_validate.py`)
returns all reasons at once. Messages start after "条目 <id> ", which the caller prefixes.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from comfy_assets.workflows.workflow_format import EntryRef, WorkflowFormatError, find_entry
from manager.contract import ModelKind

HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

COMFY_ASSETS_DIRNAME = "comfy_assets"
CUSTOM_NODES_PREFIX = "comfy_assets/custom_nodes/"
WORKFLOWS_PREFIX = "comfy_assets/workflows/"

# Keys a model carried before runtimes were defined once under engines.comfyui.runtimes.
_INLINE_RUNTIME_KEYS: tuple[str, ...] = ("comfyui", "python", "torch", "extra_packages")

_RESERVED_COMFY_FLAGS: frozenset[str] = frozenset(
    {
        "--listen",
        "--port",
        "--models-directory",
        "--user-directory",
        "--input-directory",
        "--output-directory",
        "--temp-directory",
        "--disable-auto-launch",
        "--max-upload-size",  # set only from engine_args.max_upload_mb
    }
)

# Unambiguous field-level loader prefixes under --models-directory.
_LOADER_FIELD_PREFIXES: dict[str, tuple[str, ...]] = {
    "unet_name": ("diffusion_models/", "unet/"),
    "clip_name": ("text_encoders/", "clip/"),
    "vae_name": ("vae/",),
    "lora_name": ("loras/",),
}

# Node-class-scoped loader prefixes for shared field names ("model_name", "name").
_NODE_LOADER_FIELD_PREFIXES: dict[tuple[str, str], tuple[str, ...]] = {
    ("LoadDA3Model", "model_name"): ("geometry_estimation/",),
    ("LatentUpscaleModelLoader", "model_name"): ("latent_upscale_models/",),
    ("ModelPatchLoader", "name"): ("model_patches/",),
}

# Model folders loaders read from: the choices for a weight row's target folder in the form.
TARGET_FOLDERS: tuple[str, ...] = tuple(
    sorted(
        {
            prefix.rstrip("/")
            for prefixes in (*_LOADER_FIELD_PREFIXES.values(), *_NODE_LOADER_FIELD_PREFIXES.values())
            for prefix in prefixes
        }
    )
)


class AddReason(Protocol):
    def __call__(self, message: str, *, file_index: int | None = None) -> None: ...


def _is_positive_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _is_str_list(val: Any, *, non_empty_items: bool = False) -> bool:
    return isinstance(val, list) and all(
        isinstance(x, str) and (x.strip() or not non_empty_items) for x in val
    )


def _is_safe_rel_path(val: Any) -> bool:
    if not isinstance(val, str) or not val.strip():
        return False
    if val.startswith("/") or val.startswith("\\") or "\\" in val or "://" in val:
        return False
    parts = PurePosixPath(val).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return False
    return True


def _is_safe_asset_name(val: Any) -> bool:
    return isinstance(val, str) and bool(_SAFE_ASSET_NAME_RE.match(val)) and val not in (".", "..")


def resolve_asset_path(project_root: Path, rel_source: str, expected_prefix: str) -> Path:
    """The one containment rule for bundled assets: under `expected_prefix`, resolving inside comfy_assets/."""
    if (
        not isinstance(rel_source, str)
        or not rel_source.startswith(expected_prefix)
        or rel_source.startswith("/")
        or "\\" in rel_source
        or "://" in rel_source
    ):
        raise ValueError(f"非法 ComfyUI 资产路径：{rel_source!r}（必须位于 {expected_prefix} 下）")
    assets_root = (project_root / COMFY_ASSETS_DIRNAME).resolve()
    resolved = (project_root / rel_source).resolve()
    if not resolved.is_relative_to(assets_root):
        raise ValueError(f"ComfyUI 资产路径逃逸 {COMFY_ASSETS_DIRNAME} 目录：{rel_source!r}")
    return resolved


def load_entry_workflow(project_root: Path, source: str) -> tuple[bytes, dict[str, Any], EntryRef] | None:
    """The bundled workflow file at `source` (its bytes, its document, its entry node) when it can be read
    and marks an entry node; None for a file that is missing, unreadable, malformed, or has no entry
    (not a workflow 生成 can use)."""
    try:
        path = resolve_asset_path(project_root, source, WORKFLOWS_PREFIX)
        raw = path.read_bytes()
        doc = json.loads(raw.decode("utf-8"))
        entry = find_entry(doc) if isinstance(doc, dict) else None
    except (ValueError, OSError, WorkflowFormatError):
        return None
    return (raw, doc, entry) if entry is not None else None


def _allowed_names_for_prefixes(targets: Sequence[str], prefixes: tuple[str, ...]) -> set[str]:
    allowed: set[str] = set()
    for target in targets:
        for prefix in prefixes:
            if target.startswith(prefix):
                rel = target[len(prefix) :]
                if rel:
                    allowed.add(rel)
    return allowed


def validate_comfy_graph_loaders(
    graph: Any,
    declared_targets: Sequence[str],
    *,
    context: str,
) -> list[str]:
    """Every ComfyUI loader file name in `graph` must be one of the model's declared targets.

    Shared by the catalog validator and the bundle builder (`manager/vm.py`); returns all problems.
    """
    if not isinstance(graph, Mapping) or not graph:
        return [f"的 {context} 必须为非空节点对象"]

    field_allowed: dict[str, set[str]] = {
        field: _allowed_names_for_prefixes(declared_targets, prefixes)
        for field, prefixes in _LOADER_FIELD_PREFIXES.items()
    }
    node_allowed: dict[tuple[str, str], set[str]] = {
        key: _allowed_names_for_prefixes(declared_targets, prefixes)
        for key, prefixes in _NODE_LOADER_FIELD_PREFIXES.items()
    }

    problems: list[str] = []
    for node_id, node in graph.items():
        if not isinstance(node_id, str) or not node_id or not isinstance(node, Mapping):
            problems.append(f"的 {context} 节点 {node_id!r} 结构无效")
            continue
        class_type = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(class_type, str) or not class_type.strip():
            problems.append(f"的 {context} 节点 {node_id!r} 缺少 class_type")
            continue
        if not isinstance(inputs, Mapping):
            problems.append(f"的 {context} 节点 {node_id!r} 缺少 inputs 对象")
            continue

        for field, allowed_set in field_allowed.items():
            val = inputs.get(field)
            if isinstance(val, str) and val not in allowed_set:
                problems.append(
                    f"的 {context} 节点 {node_id!r} 引用了未声明的 {field}={val!r}（未命中 files[]/convert[] 目标）"
                )

        for (req_cls, field), allowed_set in node_allowed.items():
            if class_type != req_cls:
                continue
            val = inputs.get(field)
            if isinstance(val, str) and val not in allowed_set:
                problems.append(
                    f"的 {context} 节点 {node_id!r} ({class_type}) 引用了未声明的 {field}={val!r}（未命中 files[]/convert[] 目标）"
                )
    return problems


def runtime_problems(spec: Any) -> list[str]:
    """Problems of one runtime under engines.comfyui.runtimes (messages follow "运行时 <name> ")."""
    if not isinstance(spec, dict):
        return ["必须是对象"]
    problems: list[str] = []
    repo = spec.get("repo")
    if not isinstance(repo, str) or not repo.strip():
        problems.append("的 repo 必须为非空字符串")
    if not isinstance(spec.get("ref"), str) or not HEX40_RE.match(spec["ref"]):
        problems.append("的 ref 必须为 40 位小写十六进制提交哈希")
    py_ver = spec.get("python")
    if not isinstance(py_ver, str) or not py_ver.strip():
        problems.append("的 python 必须为非空版本字符串")
    torch_cfg = spec.get("torch")
    if not isinstance(torch_cfg, dict):
        problems.append("缺少 torch 对象")
    else:
        t_index = torch_cfg.get("index")
        if not isinstance(t_index, str) or not t_index.startswith(("https://", "http://")):
            problems.append("的 torch.index 必须为 http(s) URL")
        t_pkgs = torch_cfg.get("packages")
        if not _is_str_list(t_pkgs, non_empty_items=True) or not t_pkgs:
            problems.append("的 torch.packages 必须为非空字符串数组")
    if not _is_str_list(spec.get("extra_packages", []), non_empty_items=True):
        problems.append("的 extra_packages 必须为字符串数组")
    return problems


def validate_comfyui_entry(
    raw: dict[str, Any],
    *,
    add: AddReason,
    runtimes: Mapping[str, Any],
    project_root: Path,
) -> None:
    """All rules of one ComfyUI model entry, including its bundled assets and declared workflows."""
    raw_kind = raw.get("kind")
    if raw_kind not in (ModelKind.image.value, ModelKind.video.value):
        add("使用 comfyui 引擎时 kind 必须为 image 或 video")

    args = raw.get("engine_args")
    if not isinstance(args, dict):
        add("缺少 engine_args 对象")
        return

    _check_runtime_ref(args, add=add, runtimes=runtimes)
    _check_launch_options(args, add=add)
    targets = _check_weights(args, add=add)
    _check_custom_nodes(args.get("custom_nodes"), add=add, project_root=project_root)
    workflows = _load_workflows(args.get("workflows"), add=add, project_root=project_root)
    smoke_graph = _check_smoke(args.get("smoke"), add=add, targets=targets, kind=raw_kind)
    _check_workflows(workflows, add=add, targets=targets, smoke_graph=smoke_graph)


def _check_runtime_ref(args: dict[str, Any], *, add: AddReason, runtimes: Mapping[str, Any]) -> None:
    inline = [key for key in _INLINE_RUNTIME_KEYS if key in args]
    if inline:
        add(
            "使用了旧的内联运行时格式（engine_args."
            + "/".join(inline)
            + "）：请删除这些键，改为 engine_args.runtime 引用 engines.comfyui.runtimes 中的名称"
        )
    name = args.get("runtime")
    if name is None and inline:
        return
    if not isinstance(name, str) or name not in runtimes:
        add(f"的 engine_args.runtime {name!r} 未在 engines.comfyui.runtimes 中定义")


def _check_launch_options(args: dict[str, Any], *, add: AddReason) -> None:
    extra_args = args.get("extra_args", [])
    if not _is_str_list(extra_args):
        add("的 engine_args.extra_args 必须为字符串数组")
    else:
        for token in extra_args:
            flag = token.split("=", 1)[0]
            if flag in _RESERVED_COMFY_FLAGS:
                add(f"的 engine_args.extra_args 不允许覆盖托管参数 {flag}")
    if not _is_positive_number(args.get("max_run_minutes")):
        add("的 engine_args.max_run_minutes 必须为正数")
    if "max_upload_mb" in args and not _is_positive_int(args["max_upload_mb"]):
        add("的 engine_args.max_upload_mb 必须为正整数（MB），不限制时删除该键")


def _check_weights(args: dict[str, Any], *, add: AddReason) -> list[str]:
    """files[] and convert[]; returns every declared target (for loader checks)."""
    targets: list[str] = []
    roles: set[str] = set()
    files = args.get("files")
    if not isinstance(files, list) or not files:
        add("缺少非空 engine_args.files 列表")
        files = []
    for idx, fitem in enumerate(files):
        _check_file_row(idx, fitem, add=add, roles=roles, targets=targets)

    converts = args.get("convert", [])
    if not isinstance(converts, list):
        add("的 engine_args.convert 必须为数组")
        converts = []
    for idx, citem in enumerate(converts):
        _check_convert_row(idx, citem, add=add, roles=roles, targets=targets)
    return targets


def _check_file_row(
    idx: int, fitem: Any, *, add: AddReason, roles: set[str], targets: list[str]
) -> None:
    if not isinstance(fitem, dict):
        add(f"的 engine_args.files[{idx}] 必须是对象", file_index=idx)
        return
    role = fitem.get("role")
    label = f"engine_args.files[{idx}] ({role})"
    if not isinstance(role, str) or not role.strip():
        add(f"的 engine_args.files[{idx}] 缺少非空 role", file_index=idx)
    elif role in roles:
        add(f"的 engine_args.files role 重复：{role!r}", file_index=idx)
    else:
        roles.add(role)
    f_repo = fitem.get("repo")
    if not isinstance(f_repo, str) or not f_repo.strip():
        add(f"的 {label} 缺少非空 repo", file_index=idx)
    f_rev = fitem.get("revision")
    if not isinstance(f_rev, str) or not HEX40_RE.match(f_rev):
        add(f"的 {label} revision 必须为 40 位小写十六进制哈希", file_index=idx)
    if not _is_safe_rel_path(fitem.get("path")):
        add(f"的 {label} path 必须为安全相对路径", file_index=idx)
    f_sha = fitem.get("sha256")
    if not isinstance(f_sha, str) or not _HEX64_RE.match(f_sha):
        add(f"的 {label} sha256 必须为 64 位小写十六进制哈希", file_index=idx)
    if not _is_positive_int(fitem.get("bytes")):
        add(f"的 {label} bytes 必须为正整数", file_index=idx)
    f_target = fitem.get("target")
    if not _is_safe_rel_path(f_target):
        add(f"的 {label} target 必须为安全相对路径", file_index=idx)
    elif f_target in targets:
        add(f"的 engine_args.files target 重复：{f_target!r}", file_index=idx)
    else:
        targets.append(f_target)


def _check_convert_row(
    idx: int, citem: Any, *, add: AddReason, roles: set[str], targets: list[str]
) -> None:
    if not isinstance(citem, dict):
        add(f"的 engine_args.convert[{idx}] 必须是对象")
        return
    c_src = citem.get("source")
    if not isinstance(c_src, str) or c_src not in roles:
        add(f"的 engine_args.convert[{idx}].source ({c_src!r}) 未命中 files[].role")
    c_target = citem.get("target")
    if not _is_safe_rel_path(c_target):
        add(f"的 engine_args.convert[{idx}].target 必须为安全相对路径")
    elif c_target in targets:
        add(f"的 engine_args.convert target 重复：{c_target!r}")
    else:
        targets.append(c_target)
    if not _is_positive_int(citem.get("bytes")):
        add(f"的 engine_args.convert[{idx}].bytes 必须为正整数")
    c_sha = citem.get("sha256")
    if not isinstance(c_sha, str) or not _HEX64_RE.match(c_sha):
        add(f"的 engine_args.convert[{idx}].sha256 必须为 64 位小写十六进制哈希")
    if not isinstance(citem.get("remove_source", True), bool):
        add(f"的 engine_args.convert[{idx}].remove_source 必须为布尔值")


def _asset_items(
    raw_items: Any, *, field_name: str, prefix: str, json_suffix: bool, add: AddReason
) -> list[tuple[str, str]]:
    """Well-formed (name, source) pairs of custom_nodes[] / workflows[]; problems go to `add`."""
    if raw_items is None:
        return []
    if not isinstance(raw_items, list):
        add(f"的 engine_args.{field_name} 必须为数组")
        return []
    items: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            add(f"的 engine_args.{field_name}[{idx}] 必须是对象")
            continue
        name = item.get("name")
        source = item.get("source")
        ok = True
        if not _is_safe_asset_name(name):
            add(f"的 engine_args.{field_name}[{idx}].name 必须为单段安全名称")
            ok = False
        elif json_suffix and not name.endswith(".json"):
            add(f"的 engine_args.{field_name}[{idx}].name 必须以 .json 结尾")
            ok = False
        elif name in seen_names:
            add(f"的 engine_args.{field_name} name 重复：{name!r}")
            ok = False
        else:
            seen_names.add(name)
        if not _is_safe_rel_path(source) or not source.startswith(prefix) or source == prefix:
            add(f"的 engine_args.{field_name}[{idx}].source 必须为 {prefix} 下的安全相对路径")
            ok = False
        if ok:
            items.append((name, source))
    return items


def _check_custom_nodes(raw_items: Any, *, add: AddReason, project_root: Path) -> None:
    for name, source in _asset_items(
        raw_items, field_name="custom_nodes", prefix=CUSTOM_NODES_PREFIX, json_suffix=False, add=add
    ):
        try:
            src_dir = resolve_asset_path(project_root, source, CUSTOM_NODES_PREFIX)
        except ValueError as exc:
            add(f"的 custom_node {name}：{exc}")
            continue
        if not (src_dir / "__init__.py").is_file():
            add(f"的 custom_node {name} 在仓库中不存在或缺少 __init__.py：{source}")


def _load_workflows(
    raw_items: Any, *, add: AddReason, project_root: Path
) -> list[tuple[str, dict[str, Any]]]:
    """Declared workflow files that exist in the repository and parse as an API-format object."""
    loaded: list[tuple[str, dict[str, Any]]] = []
    for name, source in _asset_items(
        raw_items, field_name="workflows", prefix=WORKFLOWS_PREFIX, json_suffix=True, add=add
    ):
        try:
            path = resolve_asset_path(project_root, source, WORKFLOWS_PREFIX)
        except ValueError as exc:
            add(f"的 workflow {name}：{exc}")
            continue
        if not path.is_file():
            add(f"的 workflow {name} 在仓库中不存在：{source}")
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            add(f"的 workflow {name} 不是有效 JSON：{exc}")
            continue
        if not isinstance(doc, dict):
            add(f"的 workflow {name} 顶层必须是 JSON 对象")
            continue
        loaded.append((name, doc))
    return loaded


def _check_smoke(
    smoke: Any, *, add: AddReason, targets: list[str], kind: Any
) -> Mapping[str, Any] | None:
    """smoke.timeout_s, loader names, and the kind's save node; returns the graph when it is an object."""
    if not isinstance(smoke, dict):
        add("缺少 engine_args.smoke 对象")
        return None
    if not _is_positive_number(smoke.get("timeout_s")):
        add("的 engine_args.smoke.timeout_s 必须为正数")
    graph = smoke.get("graph")
    for problem in validate_comfy_graph_loaders(graph, targets, context="smoke.graph"):
        add(problem)
    if not isinstance(graph, dict) or not graph:
        return None
    if kind in (ModelKind.image.value, ModelKind.video.value):
        required_save = "SaveVideo" if kind == ModelKind.video.value else "SaveImage"
        if not any(isinstance(n, dict) and n.get("class_type") == required_save for n in graph.values()):
            add(f"的 engine_args.smoke.graph（kind={kind}）至少需要一个 {required_save} 节点")
    return graph


def _check_workflows(
    workflows: list[tuple[str, dict[str, Any]]],
    *,
    add: AddReason,
    targets: list[str],
    smoke_graph: Mapping[str, Any] | None,
) -> None:
    """Loader names of every declared workflow; at most one marks an entry node, whose class the
    smoke graph must use."""
    entry_workflows: list[tuple[str, str]] = []
    for name, doc in workflows:
        for problem in validate_comfy_graph_loaders(doc, targets, context=f"workflow:{name}"):
            add(problem)
        try:
            entry = find_entry(doc)
        except WorkflowFormatError as exc:
            add(f"的 workflow {name} 入口标记无效：{exc}")
            continue
        if entry is not None:
            entry_workflows.append((name, entry.class_type))
    if len(entry_workflows) > 1:
        names = "、".join(name for name, _ in entry_workflows)
        add(f"最多只能声明一个带入口节点的工作流，当前有：{names}")
    if smoke_graph is None:
        return
    smoke_classes = {n.get("class_type") for n in smoke_graph.values() if isinstance(n, Mapping)}
    for name, class_type in entry_workflows:
        if class_type not in smoke_classes:
            add(f"的 smoke.graph 必须使用工作流 {name} 的入口节点 {class_type}")
