"""Authoritative manager <-> VM protocol constants and status.json schema keys.

Pure Python standard library only (runs both on Colab VM and on local manager via vm.py).
"""

from __future__ import annotations

AGENT_DIR = "/content/colab-agent"
PLAN_FILENAME = "plan.json"
IDLE_MINUTES_FILENAME = "idle-minutes"
LOCK_FILENAME = "agent.lock"
STATUS_FILENAME = "status.json"
AGENT_LOG_FILENAME = "agent.log"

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

RESOURCES_KEYS: frozenset[str] = frozenset(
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

IDLE_KEYS: frozenset[str] = frozenset({"minutes", "idle_seconds", "kind", "since"})
