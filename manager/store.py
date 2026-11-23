"""Thread-safe atomic 0600 JSON persistence store."""

from __future__ import annotations

import copy
import json
import os
import secrets
import threading
from pathlib import Path
from typing import Any, Callable, TypeVar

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
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        tmp = self.path.with_name(f".{self.path.name}.{secrets.token_hex(4)}.tmp")
        fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fp:
                fp.write(payload)
                fp.flush()
                os.fsync(fp.fileno())
            os.chmod(tmp, 0o600)
            os.replace(tmp, self.path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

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
