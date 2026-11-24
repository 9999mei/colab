"""ComfyUI catalog entry validator (registered into manager.catalog.ENGINE_VALIDATORS)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from manager.catalog import CatalogLoadError, register_engine_validator
from manager.contract import EngineName, ModelKind

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_SAFE_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

_CUSTOM_NODES_SRC_PREFIX = "comfy_assets/custom_nodes/"
_WORKFLOWS_SRC_PREFIX = "comfy_assets/workflows/"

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


def _is_positive_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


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


def _err(entry_id: str | None, line: int | None, msg: str) -> CatalogLoadError:
    prefix = f"条目 {entry_id} " if entry_id else ""
    return CatalogLoadError(f"{prefix}{msg}", line=line, entry=entry_id)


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
    graph: Mapping[str, Any],
    declared_targets: Sequence[str],
    *,
    context: str = "smoke.graph",
    entry_id: str | None = None,
    line: int | None = None,
) -> None:
    """Single shared validator checking every ComfyUI loader filename in a graph against declared targets."""
    if not isinstance(graph, Mapping) or not graph:
        raise _err(entry_id, line, f"的 {context} 必须为非空节点对象")

    field_allowed: dict[str, set[str]] = {
        field: _allowed_names_for_prefixes(declared_targets, prefixes)
        for field, prefixes in _LOADER_FIELD_PREFIXES.items()
    }
    node_allowed: dict[tuple[str, str], set[str]] = {
        key: _allowed_names_for_prefixes(declared_targets, prefixes)
        for key, prefixes in _NODE_LOADER_FIELD_PREFIXES.items()
    }

    for node_id, node in graph.items():
        if not isinstance(node_id, str) or not node_id or not isinstance(node, Mapping):
            raise _err(entry_id, line, f"的 {context} 节点 {node_id!r} 结构无效")
        class_type = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(class_type, str) or not class_type.strip():
            raise _err(entry_id, line, f"的 {context} 节点 {node_id!r} 缺少 class_type")
        if not isinstance(inputs, Mapping):
            raise _err(entry_id, line, f"的 {context} 节点 {node_id!r} 缺少 inputs 对象")

        for field, allowed_set in field_allowed.items():
            val = inputs.get(field)
            if isinstance(val, str) and val not in allowed_set:
                raise _err(
                    entry_id,
                    line,
                    f"的 {context} 节点 {node_id!r} 引用了未声明的 {field}={val!r}（未命中 files[]/convert[] 目标）",
                )

        for (req_cls, field), allowed_set in node_allowed.items():
            if class_type != req_cls:
                continue
            val = inputs.get(field)
            if isinstance(val, str) and val not in allowed_set:
                raise _err(
                    entry_id,
                    line,
                    f"的 {context} 节点 {node_id!r} ({class_type}) 引用了未声明的 {field}={val!r}（未命中 files[]/convert[] 目标）",
                )


def _validate_asset_list(
    raw_items: Any,
    *,
    field_name: str,
    required_prefix: str,
    require_json_suffix: bool,
    entry_id: str,
    line: int | None,
) -> None:
    if raw_items is None:
        return
    if not isinstance(raw_items, list):
        raise _err(entry_id, line, f"的 engine_args.{field_name} 必须为数组")
    seen_names: set[str] = set()
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise _err(entry_id, line, f"的 engine_args.{field_name}[{idx}] 必须是对象")
        name = item.get("name")
        if not _is_safe_asset_name(name):
            raise _err(entry_id, line, f"的 engine_args.{field_name}[{idx}].name 必须为单段安全名称")
        if require_json_suffix and not name.endswith(".json"):
            raise _err(entry_id, line, f"的 engine_args.{field_name}[{idx}].name 必须以 .json 结尾")
        if name in seen_names:
            raise _err(entry_id, line, f"的 engine_args.{field_name} name 重复：{name!r}")
        seen_names.add(name)

        source = item.get("source")
        if not _is_safe_rel_path(source) or not str(source).startswith(required_prefix):
            raise _err(
                entry_id,
                line,
                f"的 engine_args.{field_name}[{idx}].source 必须为 {required_prefix} 下的安全相对路径",
            )
        suffix = str(source)[len(required_prefix) :]
        if not suffix:
            raise _err(
                entry_id,
                line,
                f"的 engine_args.{field_name}[{idx}].source 缺少具体资产路径",
            )


def validate_comfyui_entry(raw: dict[str, Any], entry_id: str, line: int | None) -> None:
    """Strictly validate a ComfyUI catalog entry including smoke.graph & asset whitelist checks."""
    raw_kind = raw.get("kind")
    if raw_kind not in (ModelKind.image.value, ModelKind.video.value):
        raise _err(entry_id, line, "使用 comfyui 引擎时 kind 必须为 image 或 video")

    args = raw.get("engine_args")
    if not isinstance(args, dict):
        raise _err(entry_id, line, "缺少 engine_args 对象")

    # 1. comfyui repo + pinned 40-hex commit ref
    comfyui = args.get("comfyui")
    if not isinstance(comfyui, dict):
        raise _err(entry_id, line, "缺少 engine_args.comfyui 对象")
    c_repo = comfyui.get("repo")
    c_ref = comfyui.get("ref")
    if not isinstance(c_repo, str) or not c_repo.strip():
        raise _err(entry_id, line, "的 engine_args.comfyui.repo 必须为非空字符串")
    if not isinstance(c_ref, str) or not _HEX40_RE.match(c_ref):
        raise _err(entry_id, line, "的 engine_args.comfyui.ref 必须为 40 位小写十六进制提交哈希")
    extra_args = comfyui.get("extra_args", [])
    if not isinstance(extra_args, list) or not all(isinstance(x, str) for x in extra_args):
        raise _err(entry_id, line, "的 engine_args.comfyui.extra_args 必须为字符串数组")
    for token in extra_args:
        flag = token.split("=", 1)[0]
        if flag in _RESERVED_COMFY_FLAGS:
            raise _err(entry_id, line, f"的 engine_args.comfyui.extra_args 不允许覆盖托管参数 {flag}")

    # 2. python + torch + extra_packages + max_run_minutes
    py_ver = args.get("python")
    if not isinstance(py_ver, str) or not py_ver.strip():
        raise _err(entry_id, line, "的 engine_args.python 必须为非空版本字符串")

    torch_cfg = args.get("torch")
    if not isinstance(torch_cfg, dict):
        raise _err(entry_id, line, "缺少 engine_args.torch 对象")
    t_index = torch_cfg.get("index")
    if not isinstance(t_index, str) or not (
        t_index.startswith("https://") or t_index.startswith("http://")
    ):
        raise _err(entry_id, line, "的 engine_args.torch.index 必须为 http(s) URL")
    t_pkgs = torch_cfg.get("packages")
    if (
        not isinstance(t_pkgs, list)
        or not t_pkgs
        or not all(isinstance(p, str) and p.strip() for p in t_pkgs)
    ):
        raise _err(entry_id, line, "的 engine_args.torch.packages 必须为非空字符串数组")

    extra_pkgs = args.get("extra_packages", [])
    if not isinstance(extra_pkgs, list) or not all(
        isinstance(p, str) and p.strip() for p in extra_pkgs
    ):
        raise _err(entry_id, line, "的 engine_args.extra_packages 必须为字符串数组")

    if not _is_positive_number(args.get("max_run_minutes")):
        raise _err(entry_id, line, "的 engine_args.max_run_minutes 必须为正数")

    # 3. files[]
    files = args.get("files")
    if not isinstance(files, list) or not files:
        raise _err(entry_id, line, "缺少非空 engine_args.files 列表")

    roles: set[str] = set()
    targets: set[str] = set()
    all_targets: list[str] = []
    for idx, fitem in enumerate(files):
        if not isinstance(fitem, dict):
            raise _err(entry_id, line, f"的 engine_args.files[{idx}] 必须是对象")
        role = fitem.get("role")
        if not isinstance(role, str) or not role.strip():
            raise _err(entry_id, line, f"的 engine_args.files[{idx}] 缺少非空 role")
        if role in roles:
            raise _err(entry_id, line, f"的 engine_args.files role 重复：{role!r}")
        roles.add(role)

        f_repo = fitem.get("repo")
        if not isinstance(f_repo, str) or not f_repo.strip():
            raise _err(entry_id, line, f"的 engine_args.files[{idx}] ({role}) 缺少非空 repo")
        f_rev = fitem.get("revision")
        if not isinstance(f_rev, str) or not _HEX40_RE.match(f_rev):
            raise _err(
                entry_id,
                line,
                f"的 engine_args.files[{idx}] ({role}) revision 必须为 40 位小写十六进制哈希",
            )
        if not _is_safe_rel_path(fitem.get("path")):
            raise _err(entry_id, line, f"的 engine_args.files[{idx}] ({role}) path 必须为安全相对路径")
        f_sha = fitem.get("sha256")
        if not isinstance(f_sha, str) or not _HEX64_RE.match(f_sha):
            raise _err(
                entry_id,
                line,
                f"的 engine_args.files[{idx}] ({role}) sha256 必须为 64 位小写十六进制哈希",
            )
        if not _is_positive_int(fitem.get("bytes")):
            raise _err(entry_id, line, f"的 engine_args.files[{idx}] ({role}) bytes 必须为正整数")
        f_target = fitem.get("target")
        if not _is_safe_rel_path(f_target):
            raise _err(entry_id, line, f"的 engine_args.files[{idx}] ({role}) target 必须为安全相对路径")
        if f_target in targets:
            raise _err(entry_id, line, f"的 engine_args.files target 重复：{f_target!r}")
        targets.add(f_target)
        all_targets.append(f_target)

    # 4. convert[] (optional)
    converts = args.get("convert", [])
    if not isinstance(converts, list):
        raise _err(entry_id, line, "的 engine_args.convert 必须为数组")
    for idx, citem in enumerate(converts):
        if not isinstance(citem, dict):
            raise _err(entry_id, line, f"的 engine_args.convert[{idx}] 必须是对象")
        c_src = citem.get("source")
        if not isinstance(c_src, str) or c_src not in roles:
            raise _err(
                entry_id,
                line,
                f"的 engine_args.convert[{idx}].source ({c_src!r}) 未命中 files[].role",
            )
        c_target = citem.get("target")
        if not _is_safe_rel_path(c_target):
            raise _err(entry_id, line, f"的 engine_args.convert[{idx}].target 必须为安全相对路径")
        if c_target in targets:
            raise _err(entry_id, line, f"的 engine_args.convert target 重复：{c_target!r}")
        targets.add(c_target)
        all_targets.append(c_target)
        if not _is_positive_int(citem.get("bytes")):
            raise _err(entry_id, line, f"的 engine_args.convert[{idx}].bytes 必须为正整数")
        c_sha = citem.get("sha256")
        if not isinstance(c_sha, str) or not _HEX64_RE.match(c_sha):
            raise _err(
                entry_id,
                line,
                f"的 engine_args.convert[{idx}].sha256 必须为 64 位小写十六进制哈希",
            )
        rm_src = citem.get("remove_source", True)
        if not isinstance(rm_src, bool):
            raise _err(entry_id, line, f"的 engine_args.convert[{idx}].remove_source 必须为布尔值")

    # 5. optional custom_nodes[] and workflows[] repo asset whitelists
    _validate_asset_list(
        args.get("custom_nodes"),
        field_name="custom_nodes",
        required_prefix=_CUSTOM_NODES_SRC_PREFIX,
        require_json_suffix=False,
        entry_id=entry_id,
        line=line,
    )
    _validate_asset_list(
        args.get("workflows"),
        field_name="workflows",
        required_prefix=_WORKFLOWS_SRC_PREFIX,
        require_json_suffix=True,
        entry_id=entry_id,
        line=line,
    )

    # 6. smoke + shared loader cross-check + kind-bound save node check (B-3)
    smoke = args.get("smoke")
    if not isinstance(smoke, dict):
        raise _err(entry_id, line, "缺少 engine_args.smoke 对象")
    if not _is_positive_number(smoke.get("timeout_s")):
        raise _err(entry_id, line, "的 engine_args.smoke.timeout_s 必须为正数")
    graph = smoke.get("graph")
    if not isinstance(graph, dict) or not graph:
        raise _err(entry_id, line, "的 engine_args.smoke.graph 必须为非空节点对象")

    validate_comfy_graph_loaders(
        graph,
        all_targets,
        context="smoke.graph",
        entry_id=entry_id,
        line=line,
    )

    required_save = "SaveVideo" if raw_kind == ModelKind.video.value else "SaveImage"
    has_required_save = any(
        isinstance(node, dict) and node.get("class_type") == required_save
        for node in graph.values()
    )
    if not has_required_save:
        raise _err(
            entry_id,
            line,
            f"的 engine_args.smoke.graph（kind={raw_kind}）至少需要一个 {required_save} 节点",
        )


register_engine_validator(EngineName.comfyui, validate_comfyui_entry)
