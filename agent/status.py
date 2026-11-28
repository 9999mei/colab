"""Thread-safe single writer for /content/colab-agent/status.json (stdlib only)."""

from __future__ import annotations

import copy
import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from agent.protocol import STATUS_KEYS, STATUS_PHASES

_PHASE_RANK: dict[str, int] = {
    "preparing": 0,
    "ready": 1,
    "failed": 2,
    "releasing": 3,
    "stopped": 4,
}


class StatusStore:
    """Serialized, atomic writer for status.json preventing concurrent state regression."""

    def __init__(
        self,
        path: Path,
        *,
        deployment_id: str,
        steps: list[dict[str, Any]],
        instances: list[dict[str, Any]],
        idle_minutes: int,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._path = path
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "deployment_id": deployment_id,
            "updated_at": float(self._clock()),
            "phase": "preparing",
            "steps": copy.deepcopy(steps),
            "instances": copy.deepcopy(instances),
            "resources": None,
            "idle": {
                "minutes": int(idle_minutes),
                "idle_seconds": None,
                "kind": None,
                "since": None,
            },
            "error": None,
            "deterministic": False,
            "release_reason": None,
            "release_error": None,
        }
        assert set(self._state) == STATUS_KEYS
        self._flush_locked()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._state)

    def update(self, mutator: Callable[[dict[str, Any]], None]) -> dict[str, Any]:
        """Run mutator under lock, enforce non-regressing phase/updated_at, and flush atomically."""
        with self._lock:
            prev_phase = self._state["phase"]
            prev_ts = float(self._state["updated_at"])
            mutator(self._state)
            new_phase = self._state["phase"]
            if new_phase not in STATUS_PHASES:
                raise ValueError(f"invalid status phase: {new_phase!r}")
            # Never regress from releasing or stopped back to an earlier phase, or from failed to preparing.
            if _PHASE_RANK[new_phase] < _PHASE_RANK[prev_phase] and prev_phase in {
                "failed",
                "releasing",
                "stopped",
            }:
                self._state["phase"] = prev_phase
            now = float(self._clock())
            self._state["updated_at"] = max(now, prev_ts)
            self._flush_locked()
            return copy.deepcopy(self._state)

    def heartbeat(
        self,
        *,
        resources: dict[str, Any] | None = None,
        idle: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        def _apply(st: dict[str, Any]) -> None:
            if resources is not None:
                st["resources"] = copy.deepcopy(resources)
            if idle is not None:
                st["idle"] = copy.deepcopy(idle)

        return self.update(_apply)

    def _flush_locked(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".json.tmp")
        payload = json.dumps(self._state, ensure_ascii=False, indent=2) + "\n"
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, self._path)
