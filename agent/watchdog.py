"""Idle/not-serving watchdog decision logic, idle-minutes file, and 60s unassign retry loop."""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agent.protocol import DETERMINISTIC_GRACE_S, UNASSIGN_RETRY_INTERVAL_S


def write_idle_minutes_file(path: Path, minutes: int) -> None:
    """Atomically write the idle-minutes file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(f"{max(0, int(minutes))}\n", encoding="utf-8")
    os.replace(tmp, path)


def init_idle_minutes_file(path: Path, initial_minutes: int) -> int:
    """Ensure idle-minutes exists (initialized from plan once); return authoritative file value."""
    if not path.exists():
        write_idle_minutes_file(path, initial_minutes)
    return read_idle_minutes(path, initial_minutes)


def read_idle_minutes(path: Path, fallback: int) -> int:
    """Read authoritative runtime idle minutes from file."""
    try:
        raw = path.read_text(encoding="utf-8").strip()
        val = int(raw)
        return max(0, val)
    except (OSError, ValueError):
        return max(0, int(fallback))


@dataclass(frozen=True)
class WatchdogDecision:
    should_release: bool
    reason: str | None
    idle_view: dict[str, Any]


class Watchdog:
    """Pure state machine for VM self-release (logic §4.1-2/3)."""

    def __init__(self, deploy_started_at: float) -> None:
        self.deploy_started_at = float(deploy_started_at)
        self.idle_kind: str | None = None
        self.idle_since: float | None = None
        self.deterministic_failed_at: float | None = None

    def decide(
        self,
        *,
        now: float,
        idle_minutes: int,
        deploy_deadline_s: float,
        phase: str,
        all_ready: bool,
        any_busy: bool,
        any_failed: bool,
        deterministic_failure: bool,
    ) -> WatchdogDecision:
        minutes = max(0, int(idle_minutes))

        # N=0 disables ALL self-release (idle, not_serving, and deterministic failure).
        if minutes == 0:
            self.idle_kind = None
            self.idle_since = None
            return WatchdogDecision(
                should_release=False,
                reason=None,
                idle_view={"minutes": 0, "idle_seconds": None, "kind": None, "since": None},
            )

        # Deterministic failure: write reason first, release after 30s grace.
        if deterministic_failure:
            if self.deterministic_failed_at is None:
                self.deterministic_failed_at = now
            elapsed = max(0.0, now - self.deterministic_failed_at)
            should = elapsed >= DETERMINISTIC_GRACE_S
            return WatchdogDecision(
                should_release=should,
                reason="deterministic_failure" if should else None,
                idle_view={
                    "minutes": minutes,
                    "idle_seconds": round(elapsed, 2),
                    "kind": "not_serving",
                    "since": self.deterministic_failed_at,
                },
            )

        limit_s = minutes * 60.0

        # Case 1: all instances ready -> count serving_idle only when no active requests.
        if phase == "ready" and all_ready and not any_failed:
            if any_busy:
                self.idle_kind = None
                self.idle_since = None
                return WatchdogDecision(
                    should_release=False,
                    reason=None,
                    idle_view={
                        "minutes": minutes,
                        "idle_seconds": 0.0,
                        "kind": None,
                        "since": None,
                    },
                )
            if self.idle_kind != "serving_idle":
                self.idle_kind = "serving_idle"
                self.idle_since = now
            assert self.idle_since is not None
            elapsed = max(0.0, now - self.idle_since)
            should = elapsed >= limit_s
            return WatchdogDecision(
                should_release=should,
                reason="idle" if should else None,
                idle_view={
                    "minutes": minutes,
                    "idle_seconds": round(elapsed, 2),
                    "kind": "serving_idle",
                    "since": self.idle_since,
                },
            )

        # Case 2: not serving -> ONLY starts at instance failure or deploy deadline.
        deadline_at = self.deploy_started_at + deploy_deadline_s
        failed_now = any_failed or phase == "failed"
        past_deadline = now >= deadline_at
        if not failed_now and not past_deadline:
            self.idle_kind = None
            self.idle_since = None
            return WatchdogDecision(
                should_release=False,
                reason=None,
                idle_view={
                    "minutes": minutes,
                    "idle_seconds": None,
                    "kind": None,
                    "since": None,
                },
            )

        if self.idle_kind != "not_serving":
            self.idle_kind = "not_serving"
            self.idle_since = now if failed_now else deadline_at
        assert self.idle_since is not None
        elapsed = max(0.0, now - self.idle_since)
        should = elapsed >= limit_s
        return WatchdogDecision(
            should_release=should,
            reason="not_serving" if should else None,
            idle_view={
                "minutes": minutes,
                "idle_seconds": round(elapsed, 2),
                "kind": "not_serving",
                "since": self.idle_since,
            },
        )


def release_loop(
    unassign_fn: Callable[[], None],
    *,
    on_error: Callable[[Exception], None],
    sleep_fn: Callable[[float], None] = time.sleep,
    retry_interval_s: float = UNASSIGN_RETRY_INTERVAL_S,
    stop_event: threading.Event | None = None,
) -> None:
    """Retry unassign every 60s forever until it succeeds (logic §4.1-4)."""
    while stop_event is None or not stop_event.is_set():
        try:
            unassign_fn()
            return
        except Exception as exc:  # noqa: BLE001
            on_error(exc)
            if stop_event is not None:
                if stop_event.wait(retry_interval_s):
                    return
            else:
                sleep_fn(retry_interval_s)
