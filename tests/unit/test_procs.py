"""Unit tests for manager/procs.py: command-line identity via ps and port holder via lsof."""

from __future__ import annotations

import signal
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from manager.procs import (
    NO_VISIBLE_LISTENER,
    is_matching_process,
    parse_lsof_port_holder,
    port_holder,
    read_cmdline,
    terminate_verified,
)

# `ps -ww -o stat= -o command= -p <pid>` output as each system prints it (procps on Linux, BSD ps on macOS).
PS_LINUX = "Sl   /usr/bin/python3 -m manager --print-url\n"
PS_MACOS = (
    "S    /opt/homebrew/Cellar/python@3.14/3.14.3_1/Frameworks/Python.framework/Versions/3.14/"
    "Resources/Python.app/Contents/MacOS/Python -m manager --print-url\n"
)
PS_ZOMBIE_LINUX = SimpleNamespace(returncode=0, stdout="Z    [python3] <defunct>\n", stderr="")
PS_ZOMBIE_MACOS = SimpleNamespace(returncode=0, stdout="Z    <defunct>\n", stderr="")
PS_GONE_LINUX = SimpleNamespace(returncode=1, stdout="", stderr="")
PS_GONE_MACOS = SimpleNamespace(returncode=1, stdout="", stderr="ps: process id too large: 99999999\n")
# `lsof -nP -iTCP:<port> -sTCP:LISTEN -Fpc` field output (same tool on both systems).
LSOF_OWN = "p31872\ncPython\nf3\n"


def _runner(results: dict[str, Any], calls: list[list[str]]):
    def run(argv: list[str], **_kw: Any) -> Any:
        calls.append(list(argv))
        return results[Path(argv[0]).name]

    return run


class TestProcs(unittest.TestCase):
    def test_read_cmdline_parses_both_systems_and_none_when_gone_or_zombie(self) -> None:
        for sample in (PS_LINUX, PS_MACOS):
            calls: list[list[str]] = []
            run = _runner({"ps": SimpleNamespace(returncode=0, stdout=sample, stderr="")}, calls)
            argv = read_cmdline(4242, run_fn=run)
            assert argv is not None
            self.assertEqual(argv[-3:], ["-m", "manager", "--print-url"])
            self.assertEqual(calls, [["ps", "-ww", "-o", "stat=", "-o", "command=", "-p", "4242"]])
        for gone in (PS_GONE_LINUX, PS_GONE_MACOS, PS_ZOMBIE_LINUX, PS_ZOMBIE_MACOS):
            self.assertIsNone(read_cmdline(99999999, run_fn=_runner({"ps": gone}, [])))
        self.assertIsNone(read_cmdline(0, run_fn=_runner({}, [])))

    def test_read_cmdline_raises_when_ps_cannot_run(self) -> None:
        def missing(*_a: Any, **_k: Any) -> Any:
            raise FileNotFoundError("ps")

        with self.assertRaises(RuntimeError) as ctx:
            read_cmdline(4242, run_fn=missing)
        self.assertIn("无法运行 ps", str(ctx.exception))

    def test_terminate_verified_signals_only_when_cmdline_matches(self) -> None:
        sent: list[tuple[int, int]] = []
        foreign = _runner({"ps": SimpleNamespace(returncode=0, stdout="S    /usr/bin/sleep 30\n", stderr="")}, [])
        self.assertFalse(is_matching_process(4242, ["-m", "manager"], run_fn=foreign))
        self.assertFalse(
            terminate_verified(4242, ["-m", "manager"], run_fn=foreign, kill_fn=lambda p, s: sent.append((p, s)))
        )
        self.assertEqual(sent, [])

        manager = _runner({"ps": SimpleNamespace(returncode=0, stdout=PS_MACOS, stderr="")}, [])
        self.assertTrue(
            terminate_verified(4242, ["-m", "manager"], run_fn=manager, kill_fn=lambda p, s: sent.append((p, s)))
        )
        self.assertEqual(sent, [(4242, signal.SIGTERM)])

    def test_port_holder_names_own_user_process_with_its_command_line(self) -> None:
        calls: list[list[str]] = []
        run = _runner({"lsof": SimpleNamespace(returncode=0, stdout=LSOF_OWN, stderr="")}, calls)
        holder = port_holder(
            8766,
            lsof_bin=Path("/usr/sbin/lsof"),
            run_fn=run,
            cmdline_fn=lambda pid: ["python3", "-m", "manager"] if pid == 31872 else None,
        )
        self.assertEqual(calls, [["/usr/sbin/lsof", "-nP", "-iTCP:8766", "-sTCP:LISTEN", "-Fpc"]])
        self.assertEqual(holder.pid, 31872)
        self.assertEqual(holder.description, "pid 31872 python3 -m manager")
        # Process gone between lsof and ps: fall back to lsof's command name.
        fallback = parse_lsof_port_holder(LSOF_OWN, cmdline_fn=lambda _pid: None)
        assert fallback is not None
        self.assertEqual(fallback.description, "pid 31872 Python")

    def test_port_holder_reports_no_visible_listener_and_unrunnable_lsof(self) -> None:
        hidden = _runner({"lsof": SimpleNamespace(returncode=1, stdout="", stderr="")}, [])
        holder = port_holder(8000, lsof_bin=Path("/usr/sbin/lsof"), run_fn=hidden)
        self.assertEqual((holder.pid, holder.description), (None, NO_VISIBLE_LISTENER))

        def missing(*_a: Any, **_k: Any) -> Any:
            raise FileNotFoundError("lsof")

        broken = port_holder(8000, lsof_bin=Path("/nonexistent/lsof"), run_fn=missing)
        self.assertIsNone(broken.pid)
        self.assertIn("无法查询占用者", broken.description)
        self.assertIn("/nonexistent/lsof", broken.description)
        self.assertIsNone(parse_lsof_port_holder(""))


if __name__ == "__main__":
    unittest.main()
