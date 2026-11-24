"""Per-machine bounded log store with 5 MiB rotation and seq-based incremental polling."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable

from manager.contract import LogLineView, LogSource, LogView

DEFAULT_MAX_BYTES = 5 * 1024 * 1024
DEFAULT_INITIAL_LINES = 300


class MachineLogBook:
    """Thread-safe NDJSON logbook supporting size rotation and incremental `after=<seq>` reads."""

    def __init__(
        self,
        path: Path,
        *,
        max_bytes: int = DEFAULT_MAX_BYTES,
        max_initial_lines: int = DEFAULT_INITIAL_LINES,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self.max_initial_lines = max_initial_lines
        self._clock = clock_fn
        self._lock = threading.Lock()
        self._seq = self._scan_last_seq()

    def _scan_last_seq(self) -> int:
        if not self.path.is_file():
            return 0
        last = 0
        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as fp:
                for raw in fp:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        seq = int(json.loads(raw)["seq"])
                        if seq > last:
                            last = seq
                    except (ValueError, KeyError, TypeError):
                        continue
        except OSError:
            return 0
        return last

    def _rotate_locked(self) -> None:
        if not self.path.is_file():
            return
        if self.path.stat().st_size < self.max_bytes:
            return
        backup = self.path.with_suffix(self.path.suffix + ".1")
        os.replace(self.path, backup)

    def append(self, src: LogSource, tag: str, text: str) -> list[LogLineView]:
        lines_text = text.splitlines() or [text]
        now_str = time.strftime("%H:%M:%S", time.localtime(self._clock()))
        created: list[LogLineView] = []
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._rotate_locked()
            with open(self.path, "a", encoding="utf-8") as fp:
                for raw_line in lines_text:
                    self._seq += 1
                    item = LogLineView(
                        seq=self._seq,
                        time=now_str,
                        src=src,
                        tag=tag,
                        text=raw_line,
                    )
                    fp.write(json.dumps(item.model_dump(mode="json"), ensure_ascii=False) + "\n")
                    created.append(item)
                fp.flush()
        return created

    def _load_all_locked(self) -> list[LogLineView]:
        if not self.path.is_file():
            return []
        entries: list[LogLineView] = []
        try:
            with open(self.path, "r", encoding="utf-8", errors="replace") as fp:
                for raw in fp:
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        entries.append(LogLineView.model_validate(json.loads(raw)))
                    except Exception:  # noqa: BLE001
                        continue
        except FileNotFoundError:
            return []
        return entries

    def delete_files(self) -> None:
        """Delete primary and rotated log files under lock (safe with concurrent readers)."""
        backup = self.path.with_suffix(self.path.suffix + ".1")
        with self._lock:
            for target in (self.path, backup):
                try:
                    target.unlink()
                except FileNotFoundError:
                    pass
            self._seq = 0

    def read(self, *, after: int = 0) -> LogView:
        with self._lock:
            entries = self._load_all_locked()
            cur_seq = self._seq
        if not entries:
            return LogView(lines=[], next=max(after, cur_seq), truncated=False)

        if after <= 0:
            truncated = len(entries) > self.max_initial_lines or entries[0].seq > 1
            visible = entries[-self.max_initial_lines :]
            return LogView(lines=visible, next=visible[-1].seq, truncated=truncated)

        # If rotation dropped records after `after`, flag truncated.
        truncated = entries[0].seq > (after + 1)
        visible = [e for e in entries if e.seq > after]
        nxt = visible[-1].seq if visible else after
        return LogView(lines=visible, next=nxt, truncated=truncated)

    def tail(self, n: int = 20) -> list[LogLineView]:
        with self._lock:
            entries = self._load_all_locked()
        return entries[-n:] if n > 0 else []
