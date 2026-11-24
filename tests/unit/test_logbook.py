"""Unit tests for manager/logbook.py rotation, seq offsets, and truncation flags."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from manager.contract import LogSource
from manager.logbook import MachineLogBook
from tests.fixtures.fakes import FakeClock


class TestLogbook(unittest.TestCase):
    def test_append_incremental_after_and_initial_truncation(self) -> None:
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as td:
            book = MachineLogBook(
                Path(td) / "m1.log", max_initial_lines=3, clock_fn=clock.now
            )
            for i in range(1, 6):
                book.append(LogSource.local, "本机", f"msg-{i}")

            # First screen (after=0) truncates to last 3 lines.
            v0 = book.read(after=0)
            self.assertTrue(v0.truncated)
            self.assertEqual([l.seq for l in v0.lines], [3, 4, 5])
            self.assertEqual(v0.next, 5)

            # Incremental poll with after=5 returns empty, not truncated.
            v1 = book.read(after=5)
            self.assertFalse(v1.truncated)
            self.assertEqual(v1.lines, [])
            self.assertEqual(v1.next, 5)

            book.append(LogSource.gateway, "网关", "POST /v1/chat/completions 200")
            v2 = book.read(after=5)
            self.assertFalse(v2.truncated)
            self.assertEqual([l.seq for l in v2.lines], [6])
            self.assertEqual(v2.next, 6)

    def test_rotation_at_max_bytes_marks_truncated_for_stale_cursor(self) -> None:
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "m1.log"
            book = MachineLogBook(log_path, max_bytes=220, clock_fn=clock.now)
            for i in range(1, 10):
                book.append(LogSource.agent, "部署", f"line-{i}-" + "x" * 40)

            backup = log_path.with_suffix(".log.1")
            self.assertTrue(backup.is_file())
            # Reading from an old cursor (after=1) sees gap -> truncated=True.
            view = book.read(after=1)
            self.assertTrue(view.truncated)
            self.assertGreater(view.lines[0].seq, 2)
            self.assertEqual(view.next, 9)

    def test_delete_files_and_concurrent_read_returns_empty(self) -> None:
        from unittest.mock import patch

        clock = FakeClock()
        with tempfile.TemporaryDirectory() as td:
            log_path = Path(td) / "m1.log"
            book = MachineLogBook(log_path, max_bytes=220, clock_fn=clock.now)
            for i in range(1, 10):
                book.append(LogSource.agent, "部署", f"line-{i}-" + "x" * 40)

            backup = log_path.with_suffix(".log.1")
            self.assertTrue(log_path.is_file())
            self.assertTrue(backup.is_file())

            book.delete_files()
            self.assertFalse(log_path.exists())
            self.assertFalse(backup.exists())
            # Idempotent second delete and clean empty read.
            book.delete_files()
            self.assertEqual(book.read(after=0).lines, [])

            # Simulate TOCTOU race: file unlinked between is_file() and open() -> empty list, no FileNotFoundError.
            with patch.object(Path, "is_file", return_value=True):
                self.assertEqual(book.read(after=0).lines, [])


if __name__ == "__main__":
    unittest.main()
