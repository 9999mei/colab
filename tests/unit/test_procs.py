"""Unit tests for manager/procs.py cmdline verification and ss port_holder parsing."""

from __future__ import annotations

import signal
import tempfile
import unittest
from pathlib import Path

from manager.procs import parse_ss_port_holder, port_holder, terminate_verified
from tests.fixtures.fakes import CommandResult


class TestProcs(unittest.TestCase):
    def test_terminate_verified_signals_only_when_cmdline_matches(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            proc_root = Path(td)
            p_dir = proc_root / "4242"
            p_dir.mkdir()
            (p_dir / "cmdline").write_bytes(
                b"/usr/bin/colab\x00--auth\x00adc\x00exec\x00-s\x00cm-p1-m1-abcd\x00"
            )
            killed: list[tuple[int, int]] = []

            # Mismatched token (e.g. PID reused by unrelated process) -> MUST NOT signal.
            ok_wrong = terminate_verified(
                4242,
                ["cm-other-session"],
                proc_root=proc_root,
                kill_fn=lambda pid, sig: killed.append((pid, sig)),
            )
            self.assertFalse(ok_wrong)
            self.assertEqual(killed, [])

            # Matching tokens -> sends signal.
            ok_match = terminate_verified(
                4242,
                ["exec", "cm-p1-m1-abcd"],
                sig=signal.SIGTERM,
                proc_root=proc_root,
                kill_fn=lambda pid, sig: killed.append((pid, sig)),
            )
            self.assertTrue(ok_match)
            self.assertEqual(killed, [(4242, signal.SIGTERM)])

    def test_port_holder_parses_own_user_pid_and_cmdline(self) -> None:
        ss_out = 'LISTEN 0 128 127.0.0.1:8000 0.0.0.0:* users:(("ssh",pid=12345,fd=4))\n'
        holder = port_holder(
            8000,
            ss_bin=Path("/usr/sbin/ss"),
            run_fn=lambda *_a, **_kw: CommandResult(returncode=0, stdout=ss_out),
            cmdline_fn=lambda pid: ["ssh", "-M", "-S", "qwen.sock", "-L", "8000:127.0.0.1:8000"]
            if pid == 12345
            else None,
        )
        self.assertIsNotNone(holder)
        assert holder is not None
        self.assertEqual(holder.pid, 12345)
        self.assertIn("ssh -M -S qwen.sock", holder.cmdline or "")
        self.assertIn("pid 12345", holder.description)

    def test_port_holder_reports_other_user_process_when_pid_hidden(self) -> None:
        ss_out = "LISTEN 0 4096 0.0.0.0:8000 0.0.0.0:*\n"
        holder = parse_ss_port_holder(ss_out)
        self.assertIsNotNone(holder)
        assert holder is not None
        self.assertIsNone(holder.pid)
        self.assertEqual(holder.description, "其他用户的进程")
        self.assertIsNone(parse_ss_port_holder(""))


if __name__ == "__main__":
    unittest.main()
