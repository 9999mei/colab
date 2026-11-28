"""VM remote operations (bundle upload, strict status probe, offset log read, idle-minutes write, stop request
and its withdrawal).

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
from manager.catalog_comfy import resolve_asset_path, validate_comfy_graph_loaders
from manager.contract import ALLOWED_IDLE_MINUTES
from manager.ssh_link import MachineSshTarget, SshLink

_SAFE_LOG_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_SMOKE_PREFIX_RE = re.compile(r"^consolesmoke_[0-9a-f]{8,}$")
COMFY_MANIFEST_ARCNAME = "comfy_assets/.manifest.json"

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
# The agent's directory on the VM and what lives in it or beside it (agent/protocol.py), for the other VM
# readers (manager/vm_inspect.py) that reach agent code only through this module.
AGENT_DIR = protocol.AGENT_DIR
AGENT_LOCK_PATH = f"{protocol.AGENT_DIR}/{protocol.LOCK_FILENAME}"
AGENT_STATUS_PATH = f"{protocol.AGENT_DIR}/{protocol.STATUS_FILENAME}"
# Paths outside the agent's directory that earlier deployments fill: weights, the shared ComfyUI runtime, and
# ComfyUI's per-deployment I/O (agent/protocol.py:18-22).
MODEL_CACHE_ROOTS = (
    protocol.VLLM_MODELS_ROOT.rsplit("/", 1)[0],
    protocol.COMFY_RUNTIME_ROOT,
    protocol.COMFY_IO_ROOT,
)

# Run on the VM, inside other scripts: the pid holding the agent's exclusive flock, read from the kernel's
# lock table (`/proc/locks`, Linux), never by taking the lock: a lock held even for an instant would make an
# agent starting at that moment exit (agent/main.py acquire_lock). A line reads
# `5: FLOCK  ADVISORY  WRITE 1234 00:40:293279 0 EOF` (major and minor in hex, inode in decimal); a waiter's
# line reads `5: -> FLOCK …`, so its second field is `->` and it is never taken for the holder. None when the
# lock file is missing (no agent ever started) or no one holds it. Reading the table can raise; the caller
# reports that.
LOCK_HOLDER_SRC = "\n".join(
    [
        "def lock_holder(lock_path, locks_path):",
        "    try:",
        "        st = os.stat(lock_path)",
        "    except FileNotFoundError:",
        "        return None",
        "    key = '%02x:%02x:%d' % (os.major(st.st_dev), os.minor(st.st_dev), st.st_ino)",
        "    with open(locks_path) as f:",
        "        for line in f:",
        "            fields = line.split()",
        "            if len(fields) < 6:",
        "                continue",
        "            if fields[1] == 'FLOCK' and fields[3] == 'WRITE' and fields[5] == key:",
        "                return int(fields[4])",
        "    return None",
    ]
)
# The plan a model switch deploys (更换模型): its agent releases nothing until every instance is ready, then puts the
# plan's idle minutes in force itself (agent/protocol.py RELEASE_AFTER_READY).
RELEASE_AFTER_READY = protocol.RELEASE_AFTER_READY
# The one ComfyUI job rule (agent/protocol.py), re-exported so the manager reaches agent code only here.
SMOKE_PREFIXES = protocol.SMOKE_PREFIXES
is_smoke_job = protocol.is_smoke_job
job_media_output = protocol.job_media_output
smoke_prompt_body = protocol.smoke_prompt_body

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
            src_dir = resolve_asset_path(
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
            src_file = resolve_asset_path(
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
            problems = validate_comfy_graph_loaders(wf_doc, declared_targets, context=f"workflow:{name}")
            if problems:
                raise ValueError(f"实例 {entry_id} " + "；".join(problems))
            extra[f"comfy_assets/workflows/{name}"] = raw
            manifest_workflows[name] = hashlib.sha256(raw).hexdigest()

    if extra:
        manifest_doc = {
            "version": 1,
            "custom_nodes": manifest_nodes,
            "workflows": manifest_workflows,
        }
        extra[COMFY_MANIFEST_ARCNAME] = (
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


# Run on the VM: write one line into a file of the agent's directory, or remove that file ("-" as the text), only
# when its plan names this deployment, so nothing of a deployment is ever written beside another deployment's
# state (clear_other_deployment's recognition depends on it). Prints {"written": true} or {"written": false,
# "plan_deployment_id": <id or null>}.
_REMOTE_GUARDED_WRITE_SCRIPT = "\n".join(
    [
        "import json, os, sys",
        "plan_path, dest, text, dep = sys.argv[1:5]",
        "try:",
        "    with open(plan_path) as f:",
        "        doc = json.load(f)",
        "    owner = doc.get('deployment_id') if isinstance(doc, dict) else None",
        "except (OSError, ValueError):",
        "    owner = None",
        "if owner != dep:",
        "    print(json.dumps({'written': False, 'plan_deployment_id': owner if isinstance(owner, str) else None}))",
        "    sys.exit(0)",
        "if text == '-':",
        "    try:",
        "        os.remove(dest)",
        "    except FileNotFoundError:",
        "        pass",
        "else:",
        "    tmp = dest + '.tmp'",
        "    with open(tmp, 'w') as f:",
        "        f.write(text + '\\n')",
        "    os.replace(tmp, dest)",
        "print(json.dumps({'written': True}))",
    ]
)
_REMOVE = "-"  # the guarded script's text that removes the file instead


class AgentNotUploaded(VmProtocolError):
    """The VM's agent directory does not (yet) hold this deployment's plan, so nothing of it is written there."""


def _guarded_write(ssh: SshLink, target: MachineSshTarget, filename: str, text: str, deployment_id: str) -> None:
    """Atomically write `text` as /content/colab-agent/<filename> on the VM (remove it for _REMOVE), only when the
    plan there is this deployment's; otherwise AgentNotUploaded."""
    dest = f"{protocol.AGENT_DIR}/{filename}"
    plan = f"{protocol.AGENT_DIR}/{protocol.PLAN_FILENAME}"
    cmd = (
        f"python3 -c {shlex.quote(_REMOTE_GUARDED_WRITE_SCRIPT)} "
        f"{shlex.quote(plan)} {shlex.quote(dest)} {shlex.quote(text)} {shlex.quote(deployment_id)}"
    )
    out = ssh.run(target, cmd, timeout=15.0)
    try:
        doc = json.loads(out)
        written = doc["written"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise VmProtocolError(f"malformed write of {filename} response: {exc}; output: {out[:200]!r}") from exc
    if written is not True:
        raise AgentNotUploaded(
            f"VM 上的代理目录还不是部署 {deployment_id} 的（plan.json 属于 {doc.get('plan_deployment_id')!r}）"
        )


def write_idle_minutes(ssh: SshLink, target: MachineSshTarget, minutes: int, deployment_id: str) -> None:
    """Atomically write /content/colab-agent/idle-minutes on the VM, only when the plan there is this
    deployment's; otherwise AgentNotUploaded."""
    if isinstance(minutes, bool) or minutes not in ALLOWED_IDLE_MINUTES:
        raise ValueError(
            f"idle_minutes must be one of {ALLOWED_IDLE_MINUTES}, got {minutes!r}"
        )
    _guarded_write(ssh, target, protocol.IDLE_MINUTES_FILENAME, str(int(minutes)), deployment_id)


def request_agent_stop(ssh: SshLink, target: MachineSshTarget, deployment_id: str) -> None:
    """Ask this deployment's agent to end its instances and return without releasing the machine (更换模型):
    write its stop request (agent/protocol.py STOP_REQUEST_FILENAME), only when the plan there is this
    deployment's; otherwise AgentNotUploaded. Writing it again is harmless; the agent answers with phase
    "stopped" in its status file."""
    _guarded_write(ssh, target, protocol.STOP_REQUEST_FILENAME, deployment_id, deployment_id)


def withdraw_agent_stop(ssh: SshLink, target: MachineSshTarget, deployment_id: str) -> None:
    """Remove this deployment's stop request (a switch that gave up waiting), only when the plan there is this
    deployment's; otherwise AgentNotUploaded. An agent that read the request before it was removed still stops."""
    _guarded_write(ssh, target, protocol.STOP_REQUEST_FILENAME, _REMOVE, deployment_id)


# Run on the VM before a deployment's first launch: empty the agent's directory when what is there belongs to
# a different deployment, i.e. its plan.json names another deployment or there is none. Kept: the directory
# of this deployment (its plan names it), and everything outside the directory (the model caches). Never
# removes anything under an agent that still holds its lock. Prints one JSON object with "result":
# absent | own | foreign_agent (+ pid) | cleared (+ removed: names) | error (+ error).
_REMOTE_CLEAR_OTHER_SCRIPT = "\n".join(
    [
        "import json, os, shutil, sys",
        LOCK_HOLDER_SRC,
        "agent_dir, plan_path, lock_path, locks_path, dep = sys.argv[1:6]",
        "if not os.path.isdir(agent_dir):",
        "    print(json.dumps({'result': 'absent'}))",
        "    sys.exit(0)",
        "try:",
        "    with open(plan_path) as f:",
        "        doc = json.load(f)",
        "    owner = doc.get('deployment_id') if isinstance(doc, dict) else None",
        "except (OSError, ValueError):",
        "    owner = None",
        "if owner == dep:",
        "    print(json.dumps({'result': 'own'}))",
        "    sys.exit(0)",
        "try:",
        "    pid = lock_holder(lock_path, locks_path)",
        "except (OSError, ValueError) as e:",
        "    print(json.dumps({'result': 'error', 'error': 'cannot read the lock table: %s' % e}))",
        "    sys.exit(0)",
        "if pid is not None:",
        "    print(json.dumps({'result': 'foreign_agent', 'pid': pid}))",
        "    sys.exit(0)",
        "removed = []",
        "for name in sorted(os.listdir(agent_dir)):",
        "    path = os.path.join(agent_dir, name)",
        "    if os.path.isdir(path) and not os.path.islink(path):",
        "        shutil.rmtree(path)",
        "    else:",
        "        os.unlink(path)",
        "    removed.append(name)",
        "print(json.dumps({'result': 'cleared', 'removed': removed}))",
    ]
)


@dataclass(frozen=True)
class ClearResult:
    result: str  # absent | own | foreign_agent | cleared
    pid: int | None = None  # foreign_agent: the pid holding the agent's lock
    removed: tuple[str, ...] = ()  # cleared: the entries removed from the agent's directory


def clear_other_deployment(ssh: SshLink, target: MachineSshTarget, deployment_id: str) -> ClearResult:
    """Remove from the VM's agent directory whatever a different deployment left there (see the script's
    comment). Raises VmProtocolError when the lock table could not be read or the answer is malformed."""
    cmd = (
        f"python3 -c {shlex.quote(_REMOTE_CLEAR_OTHER_SCRIPT)} "
        + " ".join(
            shlex.quote(a)
            for a in (
                protocol.AGENT_DIR,
                f"{protocol.AGENT_DIR}/{protocol.PLAN_FILENAME}",
                AGENT_LOCK_PATH,
                "/proc/locks",
                deployment_id,
            )
        )
    )
    out = ssh.run(target, cmd, timeout=30.0)
    try:
        doc = json.loads(out)
        result = doc["result"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        raise VmProtocolError(f"malformed clear_other_deployment response: {exc}; output: {out[:200]!r}") from exc
    if result in ("absent", "own"):
        return ClearResult(result=result)
    if result == "foreign_agent" and isinstance(doc.get("pid"), int):
        return ClearResult(result=result, pid=doc["pid"])
    if result == "cleared" and isinstance(doc.get("removed"), list) and all(isinstance(n, str) for n in doc["removed"]):
        return ClearResult(result=result, removed=tuple(doc["removed"]))
    if result == "error":
        raise VmProtocolError(f"无法判断 VM 上的代理目录是否可以清理：{doc.get('error')}")
    raise VmProtocolError(f"malformed clear_other_deployment response: {out[:200]!r}")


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
