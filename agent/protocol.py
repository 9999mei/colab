"""Authoritative manager <-> VM protocol constants and status.json schema keys.

Pure Python standard library only (runs both on Colab VM and on local manager via vm.py).
"""

from __future__ import annotations

import re

AGENT_DIR = "/content/colab-agent"
PLAN_FILENAME = "plan.json"
IDLE_MINUTES_FILENAME = "idle-minutes"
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

BASE_PORT = 8001
HEARTBEAT_INTERVAL_S = 15.0
DETERMINISTIC_GRACE_S = 30.0
UNASSIGN_RETRY_INTERVAL_S = 60.0

STATUS_PHASES: tuple[str, ...] = ("preparing", "ready", "failed", "releasing")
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
