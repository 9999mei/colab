"""VM remote operations (bundle upload, strict status probe, offset log read, idle-minutes write).

This module is the manager's single integration point importing `agent.protocol`.
"""

from __future__ import annotations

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
from manager.contract import ALLOWED_IDLE_MINUTES
from manager.ssh_link import MachineSshTarget, SshLink

_SAFE_LOG_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_SMOKE_PREFIX_RE = re.compile(r"^consolesmoke_[0-9a-f]{8,}$")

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
