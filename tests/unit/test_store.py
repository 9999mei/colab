"""Unit tests for manager/store.py atomic 0600 JSON persistence and concurrent updates."""

from __future__ import annotations

import json
import stat
import tempfile
import threading
import unittest
from pathlib import Path

from manager.store import JsonStore


class TestStore(unittest.TestCase):
    def test_atomic_write_and_0600_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "sub" / "state.json"
            store = JsonStore(path, lambda: {"items": []})
            self.assertEqual(store.read(), {"items": []})

            store.write({"items": ["a"], "count": 1})
            self.assertTrue(path.is_file())
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            # Read raw file directly from disk (not only via store.read).
            on_disk = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(on_disk, {"items": ["a"], "count": 1})
            self.assertEqual(list(path.parent.glob(".*.tmp")), [])

    def test_concurrent_read_modify_write_no_lost_updates(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.json"
            store = JsonStore(path, lambda: {"n": 0})
            n_threads = 10
            per_thread = 15

            def worker() -> None:
                for _ in range(per_thread):
                    store.update(lambda d: d.__setitem__("n", d["n"] + 1))

            threads = [threading.Thread(target=worker) for _ in range(n_threads)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            on_disk = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(on_disk["n"], n_threads * per_thread)

    def test_failed_mutator_leaves_disk_unchanged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "state.json"
            store = JsonStore(path, lambda: {"v": 1})
            store.write({"v": 42})

            def bad(d: dict) -> None:
                d["v"] = 999
                raise RuntimeError("boom")

            with self.assertRaises(RuntimeError):
                store.update(bad)

            on_disk = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(on_disk, {"v": 42})


if __name__ == "__main__":
    unittest.main()
