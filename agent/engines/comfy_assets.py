"""ComfyUI VM-side asset manifest sync, MP4 header check, and safe process invalidation.

Pure Python standard library only — runs inside the Colab VM agent and must NEVER import `manager/`.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import re
import shutil
import signal
import struct
from pathlib import Path
from typing import Any, Callable

from agent.plan import InstancePlan
from agent.protocol import _validate_path_token

MANIFEST_REL_PATH = Path("comfy_assets") / ".manifest.json"
SMOKE_PREFIXES: tuple[str, ...] = ("consolesmoke_", "agentsmoke_")
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
_BACKEND_LINE_RE = re.compile(r"Found comfy_kitchen backend (\w+):\s*(\{[^\r\n]*\})")
_BACKEND_PRIORITY: tuple[str, ...] = ("ascend", "cuda", "triton", "eager")


def parse_compute_backend(log_text: str) -> str | None:
    """Strip ANSI codes and pick first available+enabled comfy_kitchen backend by priority."""
    clean = _ANSI_ESCAPE_RE.sub("", log_text)
    available: set[str] = set()
    for match in _BACKEND_LINE_RE.finditer(clean):
        name = match.group(1).strip().lower()
        try:
            info = ast.literal_eval(match.group(2))
        except (ValueError, SyntaxError):
            continue
        if isinstance(info, dict) and bool(info.get("available")) and not bool(info.get("disabled")):
            available.add(name)
    for preferred in _BACKEND_PRIORITY:
        if preferred in available:
            return preferred
    return sorted(available)[0] if available else None


def argv_has_flag_value(argv: list[str], flag: str, expected: str) -> bool:
    """Single source checking whether CLI argv contains `flag expected` or `flag=expected`."""
    prefix = f"{flag}="
    for idx, token in enumerate(argv):
        if token == flag and idx + 1 < len(argv) and argv[idx + 1] == expected:
            return True
        if token == f"{prefix}{expected}":
            return True
    return False


def is_smoke_job(job: dict[str, Any]) -> bool:
    """Return True when a ComfyUI /api/jobs record belongs to consolesmoke_ or agentsmoke_."""
    preview = job.get("preview_output")
    if isinstance(preview, dict):
        fname = preview.get("filename")
        if isinstance(fname, str) and fname.startswith(SMOKE_PREFIXES):
            return True
    outputs = job.get("outputs")
    if isinstance(outputs, dict):
        for node_out in outputs.values():
            if not isinstance(node_out, dict):
                continue
            for items in node_out.values():
                if not isinstance(items, list):
                    continue
                for item in items:
                    if isinstance(item, dict):
                        fname = item.get("filename")
                        if isinstance(fname, str) and fname.startswith(SMOKE_PREFIXES):
                            return True
    return False


def extract_first_media_output(job: dict[str, Any]) -> dict[str, str] | None:
    """Extract first saved image/video output descriptor from a ComfyUI job payload."""
    preview = job.get("preview_output")
    if isinstance(preview, dict) and isinstance(preview.get("filename"), str):
        return {
            "filename": str(preview["filename"]),
            "subfolder": str(preview.get("subfolder") or ""),
            "type": str(preview.get("type") or "output"),
        }
    outputs = job.get("outputs")
    if isinstance(outputs, dict):
        for node_out in outputs.values():
            if not isinstance(node_out, dict):
                continue
            for key in ("images", "videos", "gifs"):
                items = node_out.get(key)
                if isinstance(items, list):
                    for item in items:
                        if isinstance(item, dict) and isinstance(item.get("filename"), str):
                            return {
                                "filename": str(item["filename"]),
                                "subfolder": str(item.get("subfolder") or ""),
                                "type": str(item.get("type") or "output"),
                            }
    return None


def is_valid_mp4_bytes(data: bytes) -> bool:
    """Independent strict leading top-level ISO BMFF `ftyp` box validation (stdlib only)."""
    if len(data) < 16:
        return False
    raw_size, box_type = struct.unpack(">I4s", data[:8])
    if box_type != b"ftyp":
        return False
    if raw_size == 1:
        if len(data) < 24:
            return False
        box_size = struct.unpack(">Q", data[8:16])[0]
        hdr_len = 16
        if box_size < 24:
            return False
    elif raw_size == 0:
        box_size = len(data)
        hdr_len = 8
    elif raw_size < 16:
        return False
    else:
        box_size = raw_size
        hdr_len = 8
    if box_size > len(data):
        return False
    return (box_size - hdr_len) >= 8


def _load_bundle_manifest(bundle_root: Path) -> dict[str, Any]:
    mpath = bundle_root / MANIFEST_REL_PATH
    if not mpath.is_file():
        raise RuntimeError(f"缺少随包资产清单 {mpath}")
    try:
        doc = json.loads(mpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"无法解析资产清单 {mpath}：{exc}") from exc
    if not isinstance(doc, dict):
        raise RuntimeError(f"资产清单格式无效：{mpath}")
    return doc


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_rel_subpath(rel: str) -> Path:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        raise RuntimeError(f"资产清单含非法相对路径：{rel!r}")
    p = Path(rel)
    if any(part in ("", ".", "..") for part in p.parts):
        raise RuntimeError(f"资产清单含路径穿越：{rel!r}")
    return p


def _verified_custom_node_files(
    bundle_root: Path, manifest: dict[str, Any], name: str
) -> dict[str, str]:
    _validate_path_token(name, "custom_node.name")
    cn_map = manifest.get("custom_nodes")
    if not isinstance(cn_map, dict) or not isinstance(cn_map.get(name), dict) or not cn_map[name]:
        raise RuntimeError(f"资产清单缺少 custom_node {name!r}")
    file_hashes: dict[str, str] = {}
    src_root = bundle_root / "comfy_assets" / "custom_nodes" / name
    for rel, expected_sha in cn_map[name].items():
        rel_path = _safe_rel_subpath(str(rel))
        src_file = src_root / rel_path
        if not src_file.is_file():
            raise RuntimeError(f"随包 custom_node {name} 缺少文件：{src_file}")
        actual_sha = _sha256_file(src_file)
        if not isinstance(expected_sha, str) or actual_sha != expected_sha.lower():
            raise RuntimeError(f"随包 custom_node {name}/{rel} SHA-256 校验失败")
        file_hashes[str(rel)] = actual_sha
    return file_hashes


def compute_custom_nodes_digest(entry: dict[str, Any], bundle_root: Path) -> str:
    """Compute deterministic SHA-256 digest of an instance's declared custom_nodes ('' if none)."""
    declared = entry.get("engine_args", {}).get("custom_nodes") or []
    if not declared:
        return ""
    manifest = _load_bundle_manifest(bundle_root)
    canonical: list[list[Any]] = []
    seen: set[str] = set()
    for item in declared:
        name = str(item["name"])
        if name in seen:
            continue
        seen.add(name)
        hashes = _verified_custom_node_files(bundle_root, manifest, name)
        canonical.append([name, sorted(hashes.items())])
    canonical.sort(key=lambda pair: pair[0])
    payload = json.dumps(canonical, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sync_custom_nodes(
    instances: list[InstancePlan],
    bundle_root: Path,
    comfy_dir: Path,
    log_fn: Callable[[str], None],
) -> dict[str, str]:
    """Mirror-sync declared custom_nodes by manifest with two-step atomic swap + rollback."""
    declared_names: list[str] = []
    seen: set[str] = set()
    for inst in instances:
        for item in inst.entry.get("engine_args", {}).get("custom_nodes") or []:
            name = str(item["name"])
            if name not in seen:
                seen.add(name)
                declared_names.append(name)

    if not declared_names:
        return {inst.entry_id: "" for inst in instances}

    manifest = _load_bundle_manifest(bundle_root)
    custom_root = comfy_dir / "custom_nodes"
    custom_root.mkdir(parents=True, exist_ok=True)
    pid = os.getpid()

    for name in declared_names:
        file_hashes = _verified_custom_node_files(bundle_root, manifest, name)
        src_dir = bundle_root / "comfy_assets" / "custom_nodes" / name
        target = custom_root / name
        staging = custom_root / f".{name}.tmp.{pid}"
        backup = custom_root / f".{name}.old.{pid}"
        shutil.rmtree(staging, ignore_errors=True)
        shutil.rmtree(backup, ignore_errors=True)

        try:
            staging.mkdir(parents=True, exist_ok=True)
            for rel in sorted(file_hashes):
                rel_path = _safe_rel_subpath(rel)
                dst_file = staging / rel_path
                dst_file.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_dir / rel_path, dst_file)

            moved_old = False
            if target.exists():
                os.replace(target, backup)
                moved_old = True
            try:
                os.replace(staging, target)
            except OSError:
                if moved_old and backup.exists() and not target.exists():
                    os.replace(backup, target)
                raise
            if moved_old:
                shutil.rmtree(backup, ignore_errors=True)
        finally:
            if staging.exists():
                shutil.rmtree(staging, ignore_errors=True)
        log_fn(f"已按清单镜像同步 custom_node：{name}（{len(file_hashes)} 份文件）")

    return {
        inst.entry_id: compute_custom_nodes_digest(inst.entry, bundle_root)
        for inst in instances
    }


def sync_workflows(
    inst: InstancePlan,
    bundle_root: Path,
    user_dir: Path,
    log_fn: Callable[[str], None],
) -> None:
    """Verify & atomically copy declared workflows into `<user_dir>/default/workflows/`."""
    declared = inst.entry.get("engine_args", {}).get("workflows") or []
    if not declared:
        return
    manifest = _load_bundle_manifest(bundle_root)
    wf_map = manifest.get("workflows")
    if not isinstance(wf_map, dict):
        raise RuntimeError("资产清单缺少 workflows 段")
    dst_dir = user_dir / "default" / "workflows"
    dst_dir.mkdir(parents=True, exist_ok=True)

    for item in declared:
        name = str(item["name"])
        _validate_path_token(name, "workflow.name")
        expected_sha = wf_map.get(name)
        src_file = bundle_root / "comfy_assets" / "workflows" / name
        if not src_file.is_file():
            raise RuntimeError(f"随包 workflow 不存在：{src_file}")
        actual_sha = _sha256_file(src_file)
        if not isinstance(expected_sha, str) or actual_sha != expected_sha.lower():
            raise RuntimeError(f"随包 workflow {name} SHA-256 校验失败")
        dst_file = dst_dir / name
        tmp_file = dst_dir / f".{name}.tmp.{os.getpid()}"
        shutil.copy2(src_file, tmp_file)
        os.replace(tmp_file, dst_file)
        log_fn(f"已同步 workflow 至 {dst_file}")


def read_proc_cmdline(pid: int) -> list[str] | None:
    """Read `/proc/<pid>/cmdline` split by NUL bytes; return None if process does not exist."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return None
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return [tok.decode("utf-8", errors="replace") for tok in raw.split(b"\x00") if tok]


def terminate_verified_comfy_process(
    *,
    pid: int | None,
    expected_user_dir: str,
    port: int,
    is_healthy_fn: Callable[[], bool],
    read_cmdline_fn: Callable[[int], list[str] | None] = read_proc_cmdline,
    kill_fn: Callable[[int, int], None] = os.kill,
    clock_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
    term_timeout_s: float = 10.0,
    kill_timeout_s: float = 5.0,
) -> None:
    """Verify `/proc/<pid>/cmdline` owns `--user-directory` then SIGTERM -> SIGKILL and wait."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise RuntimeError(
            f"端口 {port} 的旧 ComfyUI custom_nodes 已变更，但缺少有效 PID（拒绝静默复用旧代码）"
        )
    cmdline = read_cmdline_fn(pid)
    if not cmdline or not argv_has_flag_value(cmdline, "--user-directory", expected_user_dir):
        raise RuntimeError(
            f"端口 {port} 的旧 ComfyUI PID={pid} cmdline 未匹配 --user-directory={expected_user_dir}（拒绝误杀与静默复用）"
        )

    try:
        kill_fn(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass

    term_deadline = clock_fn() + term_timeout_s
    while True:
        if not is_healthy_fn() and read_cmdline_fn(pid) is None:
            return
        if clock_fn() >= term_deadline:
            break
        sleep_fn(0.5)

    try:
        kill_fn(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    kill_deadline = clock_fn() + kill_timeout_s
    while True:
        if not is_healthy_fn() and read_cmdline_fn(pid) is None:
            return
        if clock_fn() >= kill_deadline:
            break
        sleep_fn(0.5)

    if is_healthy_fn():
        raise RuntimeError(f"终止旧 ComfyUI 进程 {pid} 后端口 {port} 仍未关闭")


def _atomic_write_json(path: Path, doc: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def write_started_assets_marker(
    base_dir: Path,
    *,
    pid: Any,
    entry_id: str,
    user_dir: Path,
    custom_nodes_digest: str,
) -> None:
    clean_pid = int(pid) if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None
    _atomic_write_json(
        base_dir / ".started_assets.json",
        {
            "pid": clean_pid,
            "entry_id": entry_id,
            "user_dir": str(user_dir),
            "custom_nodes_digest": custom_nodes_digest,
        },
    )


def check_started_assets_match(
    base_dir: Path,
    *,
    entry_id: str,
    user_dir: Path,
    expected_digest: str,
) -> tuple[bool, int | None]:
    """Check whether `.started_assets.json` matches expected custom_nodes_digest."""
    sdata = _read_json_dict(base_dir / ".started_assets.json")
    started_pid = sdata.get("pid") if sdata is not None else None
    if (
        sdata is not None
        and sdata.get("entry_id") == entry_id
        and sdata.get("user_dir") == str(user_dir)
    ):
        return str(sdata.get("custom_nodes_digest") or "") == expected_digest, started_pid
    return expected_digest == "", started_pid


def read_reusable_smoke_backend(
    base_dir: Path, *, entry_id: str, expected_digest: str
) -> tuple[bool, str | None]:
    """Return (can_skip, compute_backend) when `.smoke_ok.json` matches entry_id & digest."""
    mdata = _read_json_dict(base_dir / ".smoke_ok.json")
    if (
        mdata is not None
        and mdata.get("entry_id") == entry_id
        and str(mdata.get("custom_nodes_digest") or "") == expected_digest
    ):
        backend = mdata.get("compute_backend")
        return True, backend if isinstance(backend, str) else None
    return False, None


def write_smoke_marker(
    base_dir: Path,
    *,
    entry_id: str,
    compute_backend: str | None,
    custom_nodes_digest: str,
) -> None:
    _atomic_write_json(
        base_dir / ".smoke_ok.json",
        {
            "entry_id": entry_id,
            "compute_backend": compute_backend,
            "custom_nodes_digest": custom_nodes_digest,
        },
    )


def prepare_smoke_graph(raw_graph: dict[str, Any], *, kind: str, prefix: str) -> dict[str, Any]:
    """Deep-copy smoke graph and inject filename_prefix into required SaveImage/SaveVideo node."""
    graph = copy.deepcopy(raw_graph)
    required_save = "SaveVideo" if kind == "video" else "SaveImage"
    injected = 0
    for node in graph.values():
        if isinstance(node, dict) and node.get("class_type") == required_save:
            node.setdefault("inputs", {})["filename_prefix"] = prefix
            injected += 1
    if injected == 0:
        raise ValueError(f"ComfyUI 冒烟图（kind={kind}）缺少必需保存节点 {required_save}")
    return graph


def validate_smoke_media_bytes(media_bytes: bytes, *, kind: str) -> str | None:
    """Return error message if smoke output bytes are invalid for kind, else None."""
    if kind == "video":
        if not is_valid_mp4_bytes(media_bytes):
            return f"冒烟输出视频不是有效非空 MP4（{len(media_bytes)} B）"
        return None
    if len(media_bytes) < 24 or not media_bytes.startswith(_PNG_MAGIC):
        return f"冒烟输出图不是有效非空 PNG（{len(media_bytes)} B）"
    return None
