"""ComfyUI catalog entry validator (registered into manager.catalog.ENGINE_VALIDATORS)."""

from __future__ import annotations

import re
from pathlib import PurePosixPath
from typing import Any

from manager.catalog import CatalogLoadError, register_engine_validator
from manager.contract import EngineName, ModelKind

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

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

# ComfyUI loader input field -> allowed relative directory prefixes under --models-directory.
_LOADER_FIELD_PREFIXES: dict[str, tuple[str, ...]] = {
    "unet_name": ("diffusion_models/", "unet/"),
    "clip_name": ("text_encoders/", "clip/"),
    "vae_name": ("vae/",),
}


def _is_positive_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0


def _is_positive_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _is_safe_rel_path(val: Any) -> bool:
    if not isinstance(val, str) or not val.strip():
        return False
    if val.startswith("/") or val.startswith("\\") or "\\" in val:
        return False
    parts = PurePosixPath(val).parts
    if not parts or any(p in ("", ".", "..") for p in parts):
        return False
    return True


def _err(entry_id: str, line: int | None, msg: str) -> CatalogLoadError:
    return CatalogLoadError(f"条目 {entry_id} {msg}", line=line, entry=entry_id)


def _allowed_loader_names(targets: list[str]) -> dict[str, set[str]]:
    allowed: dict[str, set[str]] = {field: set() for field in _LOADER_FIELD_PREFIXES}
    for target in targets:
        for field, prefixes in _LOADER_FIELD_PREFIXES.items():
            for prefix in prefixes:
                if target.startswith(prefix):
                    rel = target[len(prefix) :]
                    if rel:
                        allowed[field].add(rel)
    return allowed


def validate_comfyui_entry(raw: dict[str, Any], entry_id: str, line: int | None) -> None:
    """Strictly validate a ComfyUI catalog entry including smoke.graph loader cross-checks."""
    if raw.get("kind") not in (ModelKind.image.value, ModelKind.video.value):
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

    # 5. smoke + B6 loader-filename cross-check
    smoke = args.get("smoke")
    if not isinstance(smoke, dict):
        raise _err(entry_id, line, "缺少 engine_args.smoke 对象")
    if not _is_positive_number(smoke.get("timeout_s")):
        raise _err(entry_id, line, "的 engine_args.smoke.timeout_s 必须为正数")
    graph = smoke.get("graph")
    if not isinstance(graph, dict) or not graph:
        raise _err(entry_id, line, "的 engine_args.smoke.graph 必须为非空节点对象")

    allowed = _allowed_loader_names(all_targets)
    has_save_image = False
    for node_id, node in graph.items():
        if not isinstance(node_id, str) or not node_id or not isinstance(node, dict):
            raise _err(entry_id, line, f"的 smoke.graph 节点 {node_id!r} 结构无效")
        class_type = node.get("class_type")
        inputs = node.get("inputs")
        if not isinstance(class_type, str) or not class_type.strip():
            raise _err(entry_id, line, f"的 smoke.graph 节点 {node_id!r} 缺少 class_type")
        if not isinstance(inputs, dict):
            raise _err(entry_id, line, f"的 smoke.graph 节点 {node_id!r} 缺少 inputs 对象")
        if class_type == "SaveImage":
            has_save_image = True
        for field, allowed_set in allowed.items():
            val = inputs.get(field)
            if isinstance(val, str) and val not in allowed_set:
                raise _err(
                    entry_id,
                    line,
                    f"的 smoke.graph 节点 {node_id!r} 引用了未声明的 {field}={val!r}（未命中 files[]/convert[] 目标）",
                )
    if not has_save_image:
        raise _err(entry_id, line, "的 engine_args.smoke.graph 至少需要一个 SaveImage 节点")


register_engine_validator(EngineName.comfyui, validate_comfyui_entry)
