"""VM remote operations (bundle upload, strict status probe, offset log read, idle-minutes write).

This module is the manager's single integration point importing `agent.protocol`.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import re
import shlex
import tarfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent import protocol
from manager.catalog_comfy import validate_comfy_graph_loaders
from manager.contract import ALLOWED_IDLE_MINUTES
from manager.ssh_link import MachineSshTarget, SshLink

_SAFE_LOG_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_SMOKE_PREFIX_RE = re.compile(r"^consolesmoke_[0-9a-f]{8,}$")
_COMFY_ASSETS_DIRNAME = "comfy_assets"
_COMFY_MANIFEST_ARCNAME = "comfy_assets/.manifest.json"

_REMOTE_CLEANUP_SMOKE_SCRIPT = "\n".join(
    [
        "import json, os, sys",
        "d, prefix = sys.argv[1], sys.argv[2]",
        "removed = 0",
        "if os.path.isdir(d):",
        "    for name in os.listdir(d):",
        "        if name.startswith(prefix):",
        "            p = os.path.join(d, name)",
        "            if os.path.isfile(p):",
        "                os.unlink(p)",
        "                removed += 1",
        "print(json.dumps({'removed': removed}))",
    ]
)

comfy_user_dir = protocol.comfy_user_dir
comfy_output_dir = protocol.comfy_output_dir

_REMOTE_READ_LOG_SCRIPT = "\n".join(
    [
        "import json, os, sys",
        "p, off, lim = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])",
        "st = os.stat(p) if os.path.exists(p) else None",
        "off = 0 if (st is None or st.st_size < off) else off",
        "data = b''",
        "if st is not None:",
        "    with open(p, 'rb') as f:",
        "        f.seek(off)",
        "        data = f.read(lim)",
        "print(json.dumps({'text': data.decode('utf-8', 'replace'), 'next': off + len(data)}))",
    ]
)


class VmProtocolError(ValueError):
    """Raised when VM status.json or remote response violates agent.protocol."""


@dataclass(frozen=True)
class VmStatus:
    deployment_id: str
    updated_at: float
    phase: str
    steps: tuple[dict[str, Any], ...]
    instances: tuple[dict[str, Any], ...]
    resources: dict[str, Any] | None
    idle: dict[str, Any] | None
    error: str | None
    deterministic: bool
    release_reason: str | None
    release_error: str | None


def protocol_keys() -> dict[str, frozenset[str]]:
    """Expose protocol key sets for contract verification without leaking agent imports."""
    return {
        "status": protocol.STATUS_KEYS,
        "step": protocol.STEP_KEYS,
        "instance": protocol.INSTANCE_KEYS,
        "resources": protocol.RESOURCES_KEYS,
        "idle": protocol.IDLE_KEYS,
    }


def _validate_resources(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise VmProtocolError(f"status.resources must be an object, got {type(obj).__name__}")
    actual = set(obj.keys())
    missing = protocol.RESOURCES_REQUIRED_KEYS - actual
    extra = actual - protocol.RESOURCES_KEYS
    if missing or extra:
        raise VmProtocolError(
            f"status.resources key mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    if "cpu_percent" in obj and obj["cpu_percent"] is not None:
        cp = obj["cpu_percent"]
        if (
            isinstance(cp, bool)
            or not isinstance(cp, (int, float))
            or not math.isfinite(float(cp))
            or not (0.0 <= float(cp) <= 100.0)
        ):
            raise VmProtocolError(f"invalid status.resources.cpu_percent: {cp!r}")
    if "cpu_cores" in obj and obj["cpu_cores"] is not None:
        cc = obj["cpu_cores"]
        if isinstance(cc, bool) or not isinstance(cc, int) or cc < 1:
            raise VmProtocolError(f"invalid status.resources.cpu_cores: {cc!r}")
    return dict(obj)


def _check_exact_keys(obj: Any, expected: frozenset[str], label: str) -> dict[str, Any]:
    if not isinstance(obj, dict):
        raise VmProtocolError(f"{label} must be an object, got {type(obj).__name__}")
    actual = set(obj.keys())
    missing = expected - actual
    extra = actual - expected
    if missing or extra:
        raise VmProtocolError(
            f"{label} key mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
        )
    return obj


def parse_status(raw_text: str) -> VmStatus:
    """Strictly parse and validate status.json against agent.protocol.STATUS_KEYS."""
    try:
        raw = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise VmProtocolError(f"invalid status.json JSON: {exc}") from exc

    doc = _check_exact_keys(raw, protocol.STATUS_KEYS, "status")
    if not isinstance(doc["deployment_id"], str) or not doc["deployment_id"]:
        raise VmProtocolError("status.deployment_id must be a non-empty string")
    if isinstance(doc["updated_at"], bool) or not isinstance(doc["updated_at"], (int, float)):
        raise VmProtocolError("status.updated_at must be numeric")
    if doc["phase"] not in protocol.STATUS_PHASES:
        raise VmProtocolError(f"invalid status.phase: {doc['phase']!r}")
    if not isinstance(doc["deterministic"], bool):
        raise VmProtocolError("status.deterministic must be bool")

    if not isinstance(doc["steps"], list):
        raise VmProtocolError("status.steps must be a list")
    steps: list[dict[str, Any]] = []
    for idx, step in enumerate(doc["steps"]):
        s = _check_exact_keys(step, protocol.STEP_KEYS, f"status.steps[{idx}]")
        if s["state"] not in protocol.STEP_STATES:
            raise VmProtocolError(f"invalid step state: {s['state']!r}")
        steps.append(dict(s))

    if not isinstance(doc["instances"], list):
        raise VmProtocolError("status.instances must be a list")
    instances: list[dict[str, Any]] = []
    for idx, inst in enumerate(doc["instances"]):
        i = _check_exact_keys(inst, protocol.INSTANCE_KEYS, f"status.instances[{idx}]")
        if i["state"] not in protocol.INSTANCE_STATES:
            raise VmProtocolError(f"invalid instance state: {i['state']!r}")
        if not isinstance(i["port"], int) or isinstance(i["port"], bool):
            raise VmProtocolError(f"status.instances[{idx}].port must be int")
        instances.append(dict(i))

    resources = doc["resources"]
    if resources is not None:
        resources = _validate_resources(resources)

    idle = doc["idle"]
    if idle is not None:
        idle = dict(_check_exact_keys(idle, protocol.IDLE_KEYS, "status.idle"))
        if idle["kind"] not in protocol.IDLE_KINDS:
            raise VmProtocolError(f"invalid status.idle.kind: {idle['kind']!r}")

    return VmStatus(
        deployment_id=doc["deployment_id"],
        updated_at=float(doc["updated_at"]),
        phase=doc["phase"],
        steps=tuple(steps),
        instances=tuple(instances),
        resources=resources,
        idle=idle,
        error=doc["error"],
        deterministic=doc["deterministic"],
        release_reason=doc["release_reason"],
        release_error=doc["release_error"],
    )


def build_bundle_tar(
    agent_pkg_dir: Path,
    plan: Mapping[str, Any],
    *,
    extra_files: Mapping[str, bytes] | None = None,
) -> bytes:
    """Build tar archive containing `agent/*.py`, `plan.json`, and optional extra files."""
    if not agent_pkg_dir.is_dir():
        raise FileNotFoundError(f"agent package directory not found: {agent_pkg_dir}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for path in sorted(agent_pkg_dir.rglob("*.py")):
            rel = path.relative_to(agent_pkg_dir)
            if "__pycache__" in rel.parts:
                continue
            data = path.read_bytes()
            info = tarfile.TarInfo(name=f"agent/{rel.as_posix()}")
            info.size = len(data)
            info.mode = 0o644
            tf.addfile(info, io.BytesIO(data))

        plan_bytes = (json.dumps(dict(plan), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        p_info = tarfile.TarInfo(name=protocol.PLAN_FILENAME)
        p_info.size = len(plan_bytes)
        p_info.mode = 0o644
        tf.addfile(p_info, io.BytesIO(plan_bytes))

        if extra_files:
            for arcname, raw in sorted(extra_files.items()):
                e_info = tarfile.TarInfo(name=arcname)
                e_info.size = len(raw)
                e_info.mode = 0o644
                tf.addfile(e_info, io.BytesIO(raw))
    return buf.getvalue()


def _resolve_comfy_asset_path(project_root: Path, rel_source: str, expected_prefix: str) -> Path:
    if (
        not isinstance(rel_source, str)
        or not rel_source.startswith(expected_prefix)
        or rel_source.startswith("/")
        or "\\" in rel_source
        or "://" in rel_source
    ):
        raise ValueError(f"非法 ComfyUI 资产路径：{rel_source!r}（必须位于 {expected_prefix} 下）")
    assets_root = (project_root / _COMFY_ASSETS_DIRNAME).resolve()
    resolved = (project_root / rel_source).resolve()
    if not resolved.is_relative_to(assets_root):
        raise ValueError(f"ComfyUI 资产路径逃逸 {_COMFY_ASSETS_DIRNAME} 目录：{rel_source!r}")
    return resolved


def collect_comfy_bundle_files(
    project_root: Path,
    plan: Mapping[str, Any],
) -> dict[str, bytes]:
    """Collect declared ComfyUI custom_nodes/workflows + manifest for upload_bundle(extra_files=...).

    Validates symlink containment, __init__.py presence, workflow JSON validity, and runs the
    shared `validate_comfy_graph_loaders` cross-check against each instance's declared weights.
    """
    extra: dict[str, bytes] = {}
    manifest_nodes: dict[str, dict[str, str]] = {}
    manifest_workflows: dict[str, str] = {}

    for inst in plan.get("instances", []):
        if not isinstance(inst, Mapping) or inst.get("engine") != "comfyui":
            continue
        entry = inst.get("entry")
        if not isinstance(entry, Mapping):
            continue
        entry_id = str(inst.get("entry_id") or entry.get("id") or "")
        args = entry.get("engine_args")
        if not isinstance(args, Mapping):
            continue

        declared_targets: list[str] = []
        for fitem in args.get("files") or []:
            if isinstance(fitem, Mapping) and isinstance(fitem.get("target"), str):
                declared_targets.append(fitem["target"])
        for citem in args.get("convert") or []:
            if isinstance(citem, Mapping) and isinstance(citem.get("target"), str):
                declared_targets.append(citem["target"])

        for cn in args.get("custom_nodes") or []:
            if not isinstance(cn, Mapping):
                raise ValueError(f"实例 {entry_id} 的 custom_nodes 条目无效")
            name = str(cn.get("name") or "")
            if not _SAFE_LOG_NAME_RE.match(name) or name in (".", ".."):
                raise ValueError(f"非法 custom_node 名称：{name!r}")
            src_dir = _resolve_comfy_asset_path(
                project_root, str(cn.get("source") or ""), "comfy_assets/custom_nodes/"
            )
            if not src_dir.is_dir():
                raise FileNotFoundError(f"custom_node 源码目录不存在：{src_dir}")
            if not (src_dir / "__init__.py").is_file():
                raise FileNotFoundError(f"custom_node {name} 缺少 __init__.py：{src_dir}")

            file_hashes: dict[str, str] = {}
            for py_path in sorted(src_dir.rglob("*.py")):
                rel = py_path.relative_to(src_dir)
                if "__pycache__" in rel.parts:
                    continue
                resolved_file = py_path.resolve()
                if not resolved_file.is_relative_to(src_dir):
                    raise ValueError(f"custom_node {name} 内文件符号链接逃逸：{py_path}")
                raw = resolved_file.read_bytes()
                rel_posix = rel.as_posix()
                arcname = f"comfy_assets/custom_nodes/{name}/{rel_posix}"
                extra[arcname] = raw
                file_hashes[rel_posix] = hashlib.sha256(raw).hexdigest()
            manifest_nodes[name] = file_hashes

        for wf in args.get("workflows") or []:
            if not isinstance(wf, Mapping):
                raise ValueError(f"实例 {entry_id} 的 workflows 条目无效")
            name = str(wf.get("name") or "")
            if not _SAFE_LOG_NAME_RE.match(name) or name in (".", "..") or not name.endswith(".json"):
                raise ValueError(f"非法 workflow 文件名：{name!r}")
            src_file = _resolve_comfy_asset_path(
                project_root, str(wf.get("source") or ""), "comfy_assets/workflows/"
            )
            if not src_file.is_file():
                raise FileNotFoundError(f"workflow 文件不存在：{src_file}")
            raw = src_file.read_bytes()
            try:
                wf_doc = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"workflow {name} 不是有效 JSON：{exc}") from exc
            if not isinstance(wf_doc, dict):
                raise ValueError(f"workflow {name} 顶层必须是 JSON 对象")
            validate_comfy_graph_loaders(
                wf_doc,
                declared_targets,
                context=f"workflow:{name}",
                entry_id=entry_id or None,
            )
            extra[f"comfy_assets/workflows/{name}"] = raw
            manifest_workflows[name] = hashlib.sha256(raw).hexdigest()

    if extra:
        manifest_doc = {
            "version": 1,
            "custom_nodes": manifest_nodes,
            "workflows": manifest_workflows,
        }
        extra[_COMFY_MANIFEST_ARCNAME] = (
            json.dumps(manifest_doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        ).encode("utf-8")
    return extra


def upload_bundle(
    ssh: SshLink,
    target: MachineSshTarget,
    agent_pkg_dir: Path,
    plan: Mapping[str, Any],
    *,
    extra_files: Mapping[str, bytes] | None = None,
) -> None:
    tar_bytes = build_bundle_tar(agent_pkg_dir, plan, extra_files=extra_files)
    ssh.upload(target, tar_bytes, protocol.AGENT_DIR)


def probe(ssh: SshLink, target: MachineSshTarget) -> VmStatus:
    remote_path = f"{protocol.AGENT_DIR}/{protocol.STATUS_FILENAME}"
    raw = ssh.run(target, f"cat {shlex.quote(remote_path)}", timeout=15.0)
    return parse_status(raw)


def read_log(
    ssh: SshLink,
    target: MachineSshTarget,
    filename: str = protocol.AGENT_LOG_FILENAME,
    *,
    offset: int = 0,
    max_bytes: int = 256 * 1024,
) -> tuple[str, int]:
    """Read new bytes from /content/colab-agent/<filename> starting at byte offset."""
    if not _SAFE_LOG_NAME_RE.match(filename) or filename in (".", ".."):
        raise ValueError(f"invalid VM log filename: {filename!r}")
    if offset < 0:
        raise ValueError(f"offset must be >= 0, got {offset}")
    remote_path = f"{protocol.AGENT_DIR}/{filename}"
    cmd = (
        f"python3 -c {shlex.quote(_REMOTE_READ_LOG_SCRIPT)} "
        f"{shlex.quote(remote_path)} {offset} {max_bytes}"
    )
    out = ssh.run(target, cmd, timeout=15.0)
    try:
        parsed = json.loads(out)
        return str(parsed["text"]), int(parsed["next"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise VmProtocolError(f"malformed read_log response: {exc}") from exc


def write_idle_minutes(ssh: SshLink, target: MachineSshTarget, minutes: int) -> None:
    """Atomically write /content/colab-agent/idle-minutes on the VM."""
    if isinstance(minutes, bool) or minutes not in ALLOWED_IDLE_MINUTES:
        raise ValueError(
            f"idle_minutes must be one of {ALLOWED_IDLE_MINUTES}, got {minutes!r}"
        )
    dest = f"{protocol.AGENT_DIR}/{protocol.IDLE_MINUTES_FILENAME}"
    tmp = f"{dest}.tmp"
    cmd = (
        f"printf '%d\\n' {minutes} > {shlex.quote(tmp)} && "
        f"mv -f {shlex.quote(tmp)} {shlex.quote(dest)}"
    )
    ssh.run(target, cmd, timeout=15.0)


def cleanup_smoke_outputs(
    ssh: SshLink,
    target: MachineSshTarget,
    deployment_id: str,
    entry_id: str,
    prefix: str,
) -> int:
    """Delete consolesmoke_<hex>* artifacts strictly under isolated ComfyUI output directory."""
    if not isinstance(prefix, str) or not _SAFE_SMOKE_PREFIX_RE.match(prefix):
        raise ValueError(f"invalid smoke output prefix: {prefix!r}")
    out_dir = protocol.comfy_output_dir(deployment_id, entry_id)
    cmd = (
        f"python3 -c {shlex.quote(_REMOTE_CLEANUP_SMOKE_SCRIPT)} "
        f"{shlex.quote(out_dir)} {shlex.quote(prefix)}"
    )
    out = ssh.run(target, cmd, timeout=15.0)
    try:
        parsed = json.loads(out)
        return int(parsed["removed"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise VmProtocolError(f"malformed cleanup_smoke_outputs response: {exc}") from exc
