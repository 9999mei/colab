"""Authoritative manager <-> VM protocol constants and status.json schema keys.

Pure Python standard library only (runs both on Colab VM and on local manager via vm.py).
"""

from __future__ import annotations

import re
from typing import Any

AGENT_DIR = "/content/colab-agent"
PLAN_FILENAME = "plan.json"
IDLE_MINUTES_FILENAME = "idle-minutes"
# Written by the manager to end this deployment without releasing the machine (更换模型): its content is the
# deployment id; the agent ends its instances, writes phase "stopped", releases its lock, and returns. A launch
# that finds it naming its plan's deployment does not start at all (a launch the kernel queued behind the agent
# it stopped must not start that deployment again).
STOP_REQUEST_FILENAME = "stop-request"
LOCK_FILENAME = "agent.lock"
STATUS_FILENAME = "status.json"
AGENT_LOG_FILENAME = "agent.log"

# Decision #13: fixed shared cache/runtime roots on the Colab VM (single source of truth).
VLLM_MODELS_ROOT = "/content/models/vllm"
COMFY_MODELS_ROOT = "/content/models/comfyui"
COMFY_RUNTIME_ROOT = "/content/comfy-runtime"
COMFY_IO_ROOT = "/content/comfy-io"

_SAFE_PATH_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _validate_path_token(value: str, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_PATH_TOKEN_RE.match(value) or value in (".", ".."):
        raise ValueError(f"invalid {label} for VM path: {value!r}")
    return value


def comfy_io_dir(deployment_id: str, entry_id: str, *, root: str = COMFY_IO_ROOT) -> str:
    """Return isolated ComfyUI per-deployment I/O root `/content/comfy-io/<dep>/<entry>`."""
    dep = _validate_path_token(deployment_id, "deployment_id")
    ent = _validate_path_token(entry_id, "entry_id")
    return f"{root.rstrip('/')}/{dep}/{ent}"


def comfy_user_dir(deployment_id: str, entry_id: str, *, root: str = COMFY_IO_ROOT) -> str:
    return f"{comfy_io_dir(deployment_id, entry_id, root=root)}/user"


def comfy_input_dir(deployment_id: str, entry_id: str, *, root: str = COMFY_IO_ROOT) -> str:
    return f"{comfy_io_dir(deployment_id, entry_id, root=root)}/input"


def comfy_output_dir(deployment_id: str, entry_id: str, *, root: str = COMFY_IO_ROOT) -> str:
    return f"{comfy_io_dir(deployment_id, entry_id, root=root)}/output"


def comfy_temp_dir(deployment_id: str, entry_id: str, *, root: str = COMFY_IO_ROOT) -> str:
    return f"{comfy_io_dir(deployment_id, entry_id, root=root)}/temp"

# A plan's release policy (plan.json "release_policy", absent = RELEASE_FROM_START). from_start: the plan's
# idle minutes govern every self-release from the agent's start. after_ready (更换模型's new deployment): no
# self-release of any kind until every instance has been ready once; the agent then puts the plan's idle minutes
# in force itself, so a switch's idle release does not depend on the manager.
RELEASE_FROM_START = "from_start"
RELEASE_AFTER_READY = "after_ready"
RELEASE_POLICIES: tuple[str, ...] = (RELEASE_FROM_START, RELEASE_AFTER_READY)

BASE_PORT = 8001
HEARTBEAT_INTERVAL_S = 15.0
DETERMINISTIC_GRACE_S = 30.0
UNASSIGN_RETRY_INTERVAL_S = 60.0

# stopped: the agent ended its instances on a stop request and has returned (or is about to: its lock is free);
# its error names what still answers on an instance port or holds GPU memory, else null.
STATUS_PHASES: tuple[str, ...] = ("preparing", "ready", "failed", "releasing", "stopped")
STEP_STATES: tuple[str, ...] = ("done", "current", "pending", "failed")
INSTANCE_STATES: tuple[str, ...] = (
    "pending",
    "downloading",
    "starting",
    "ready",
    "failed",
    "stopped",
    "unknown",
)
IDLE_KINDS: tuple[str | None, ...] = ("serving_idle", "not_serving", None)

STATUS_KEYS: frozenset[str] = frozenset(
    {
        "deployment_id",
        "updated_at",
        "phase",
        "steps",
        "instances",
        "resources",
        "idle",
        "error",
        "deterministic",
        "release_reason",
        "release_error",
    }
)

STEP_KEYS: frozenset[str] = frozenset({"key", "state", "progress"})

INSTANCE_KEYS: frozenset[str] = frozenset(
    {"entry_id", "port", "state", "error", "busy", "activity", "view"}
)

RESOURCES_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "vram_used_gib",
        "vram_total_gib",
        "ram_used_gib",
        "ram_total_gib",
        "disk_used_gib",
        "disk_total_gib",
        "at",
    }
)

RESOURCES_OPTIONAL_KEYS: frozenset[str] = frozenset({"cpu_percent", "cpu_cores"})

RESOURCES_KEYS: frozenset[str] = RESOURCES_REQUIRED_KEYS | RESOURCES_OPTIONAL_KEYS

IDLE_KEYS: frozenset[str] = frozenset({"minutes", "idle_seconds", "kind", "since"})


# ---------------------------------------------------------------- ComfyUI job rules
# The one rule for "is this a self-test (smoke) job" and "what is this job's media output", used by
# the VM agent, the gateway self-test, and 生成. A smoke submitter tags its prompt with its prefix as
# `extra_data.extra_pnginfo.workflow.id`, which ComfyUI's job list reports as `workflow_id` for pending,
# running, and finished jobs (comfy_execution/jobs.py:130-139 at the pinned commit); output file
# names carry the same prefix once the job has finished.

SMOKE_PREFIXES: tuple[str, ...] = ("consolesmoke_", "agentsmoke_")
JOB_MEDIA_KEYS: tuple[str, ...] = ("images", "videos", "gifs")


def smoke_prompt_body(graph: dict[str, Any], prefix: str) -> dict[str, Any]:
    """The /prompt body of a smoke job: the graph plus the tag `is_smoke_job` reads."""
    if not prefix.startswith(SMOKE_PREFIXES):
        raise ValueError(f"smoke prefix must start with one of {SMOKE_PREFIXES}: {prefix!r}")
    return {"prompt": graph, "extra_data": {"extra_pnginfo": {"workflow": {"id": prefix}}}}


def _output_items(job: dict[str, Any], keys: tuple[str, ...] | None) -> list[dict[str, Any]]:
    """preview_output, then output items under `keys` of every node (every key when None)."""
    items: list[dict[str, Any]] = []
    preview = job.get("preview_output")
    if isinstance(preview, dict):
        items.append(preview)
    outputs = job.get("outputs")
    if isinstance(outputs, dict):
        for node_out in outputs.values():
            if not isinstance(node_out, dict):
                continue
            for key, values in node_out.items():
                if isinstance(values, list) and (keys is None or key in keys):
                    items.extend(v for v in values if isinstance(v, dict))
    return items


def is_smoke_job(job: dict[str, Any]) -> bool:
    """True for a ComfyUI job record (/api/jobs) that a smoke submitter queued, in any state."""
    workflow_id = job.get("workflow_id")
    if isinstance(workflow_id, str) and workflow_id.startswith(SMOKE_PREFIXES):
        return True
    return any(
        isinstance(item.get("filename"), str) and item["filename"].startswith(SMOKE_PREFIXES)
        for item in _output_items(job, None)
    )


def job_media_output(job: dict[str, Any]) -> dict[str, str] | None:
    """The first saved image / video output of a ComfyUI job record, as /view query fields."""
    for item in _output_items(job, JOB_MEDIA_KEYS):
        if isinstance(item.get("filename"), str):
            return {
                "filename": str(item["filename"]),
                "subfolder": str(item.get("subfolder") or ""),
                "type": str(item.get("type") or "output"),
            }
    return None
