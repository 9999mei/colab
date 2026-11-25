"""Thread-safe atomic 0600 JSON persistence store."""

from __future__ import annotations

import copy
import json
import threading
from pathlib import Path
from typing import Any, Callable, TypeVar

from manager.atomic_file import write_atomic

T = TypeVar("T")


class JsonStore:
    """Single-lock JSON state store with atomic 0600 replacement."""

    def __init__(
        self,
        path: Path,
        default_factory: Callable[[], dict[str, Any]] = dict,
    ) -> None:
        self.path = path
        self._default_factory = default_factory
        self._lock = threading.RLock()

    def _load_locked(self) -> dict[str, Any]:
        if not self.path.is_file():
            return copy.deepcopy(self._default_factory())
        raw = self.path.read_text(encoding="utf-8")
        if not raw.strip():
            return copy.deepcopy(self._default_factory())
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError(f"state file {self.path} must contain a JSON object")
        return data

    def _save_locked(self, data: dict[str, Any]) -> None:
        write_atomic(self.path, json.dumps(data, ensure_ascii=False, indent=2) + "\n", mode=0o600)

    def read(self) -> dict[str, Any]:
        with self._lock:
            return copy.deepcopy(self._load_locked())

    def write(self, data: dict[str, Any]) -> None:
        with self._lock:
            self._save_locked(data)

    def update(self, mutator: Callable[[dict[str, Any]], T]) -> T:
        with self._lock:
            data = self._load_locked()
            result = mutator(data)
            self._save_locked(data)
            return result
