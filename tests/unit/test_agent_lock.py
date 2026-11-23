"""Unit tests for VM single-instance flock lock (logic §4.1-5, N5)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from agent.main import acquire_lock, run_agent
from agent.protocol import AGENT_LOG_FILENAME, LOCK_FILENAME


class TestAgentLock(unittest.TestCase):
    def test_second_agent_exits_immediately_when_lock_held(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            holder = acquire_lock(agent_dir / LOCK_FILENAME)
            self.assertIsNotNone(holder)
            try:
                # Even without a valid plan.json, second agent sees held lock and exits cleanly.
                rc = run_agent(agent_dir / "plan.json", agent_dir=agent_dir)
                self.assertEqual(rc, 0)
                log_text = (agent_dir / AGENT_LOG_FILENAME).read_text(encoding="utf-8")
                self.assertIn("agent.lock", log_text)
                self.assertFalse((agent_dir / "status.json").exists())
            finally:
                assert holder is not None
                holder.close()

    def test_lock_released_allows_subsequent_acquire(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            lock_path = Path(td) / LOCK_FILENAME
            first = acquire_lock(lock_path)
            self.assertIsNotNone(first)
            self.assertIsNone(acquire_lock(lock_path))
            assert first is not None
            first.close()

            second = acquire_lock(lock_path)
            self.assertIsNotNone(second)
            assert second is not None
            second.close()


if __name__ == "__main__":
    unittest.main()
