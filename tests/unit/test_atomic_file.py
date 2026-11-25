"""Unit tests for manager/atomic_file.py, the one atomic replacement the manager's writers share."""

from __future__ import annotations

import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from manager.atomic_file import write_atomic


class TestAtomicFile(unittest.TestCase):
    def test_replaces_with_the_given_mode_and_creates_the_folder(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            secret = Path(td) / "cfg" / "gateway.key"
            write_atomic(secret, "sk-1\n", mode=0o600)
            self.assertEqual(secret.read_text(encoding="utf-8"), "sk-1\n")
            self.assertEqual(stat.S_IMODE(secret.stat().st_mode), 0o600)
            shared = Path(td) / "models.json"
            write_atomic(shared, "{}\n", mode=0o644)
            write_atomic(shared, '{"a": 1}\n', mode=0o640)
            self.assertEqual(shared.read_text(encoding="utf-8"), '{"a": 1}\n')
            self.assertEqual(stat.S_IMODE(shared.stat().st_mode), 0o640)

    def test_failure_leaves_the_file_and_no_temporary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.json"
            write_atomic(path, "old\n", mode=0o600)
            for failing in ("manager.atomic_file.os.replace", "manager.atomic_file.os.fsync"):
                with self.subTest(failing=failing), mock.patch(failing, side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        write_atomic(path, "new\n", mode=0o600)
                self.assertEqual(path.read_text(encoding="utf-8"), "old\n")
                self.assertEqual(sorted(p.name for p in Path(td).iterdir()), ["state.json"])


if __name__ == "__main__":
    unittest.main()
