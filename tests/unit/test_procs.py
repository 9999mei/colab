"""Unit tests for manager/procs.py: command-line identity via ps and port holder via lsof."""

from __future__ import annotations

import secrets
import signal
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from manager.procs import (
    NO_VISIBLE_LISTENER,
    end_matching,
    find_pids,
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



class TestFindAndEnd(unittest.TestCase):
    """find_pids and end_matching against real processes carrying unique tokens (as an inspection's ssh
    master and bridge carry its id and its paths)."""

    def _child(self, *tokens: str, ignore_term: bool = False, exits_after: float = 120) -> subprocess.Popen:
        code = (
            "import signal, sys, time\n"
            + ("signal.signal(signal.SIGTERM, signal.SIG_IGN)\n" if ignore_term else "")
            + "print('ready', flush=True)\n"
            f"time.sleep({exits_after})\n"
        )
        proc = subprocess.Popen([sys.executable, "-c", code, *tokens], stdout=subprocess.PIPE, text=True)
        self.addCleanup(proc.wait)
        self.addCleanup(proc.kill)
        self.assertEqual(proc.stdout.readline().strip(), "ready")
        return proc

    def test_find_pids_needs_every_token(self) -> None:
        tag = secrets.token_hex(6)
        both = self._child(f"-S /cfg/ssh/insp-{tag}.sock", f"insp-{tag}.colab")
        self._child(f"insp-{tag}.colab")  # only one of the tokens
        self.assertEqual(find_pids([f"insp-{tag}.sock", f"insp-{tag}.colab"]), [both.pid])

    def test_ps_failing_raises(self) -> None:
        def run(_argv, **_kw):
            return SimpleNamespace(returncode=1, stdout="", stderr="ps: boom")

        with self.assertRaisesRegex(RuntimeError, "ps 列出进程失败"):
            find_pids(["x"], run_fn=run)

    def test_end_matching_ends_them_and_reports_what_it_found(self) -> None:
        tag = secrets.token_hex(6)
        child = self._child(f"cm-insp-{tag}")
        result = end_matching([f"cm-insp-{tag}"], wait_s=5.0, poll_s=0.05)
        self.assertEqual((result.found, result.remaining), ((child.pid,), ()))
        self.assertEqual(child.wait(timeout=5), -signal.SIGTERM)

    def test_what_ends_on_its_own_within_the_grace_is_not_signalled(self) -> None:
        tag = secrets.token_hex(6)
        quick = self._child(f"cm-insp-{tag}-quick", exits_after=0.5)
        result = end_matching([f"cm-insp-{tag}-quick"], grace_s=3.0, poll_s=0.05)
        self.assertEqual((result.found, result.signalled, result.remaining), ((quick.pid,), (), ()))
        self.assertEqual(quick.wait(timeout=5), 0)  # it ended by itself
        slow = self._child(f"cm-insp-{tag}-slow", exits_after=30)
        result = end_matching([f"cm-insp-{tag}-slow"], grace_s=0.5, poll_s=0.05)
        self.assertEqual((result.found, result.signalled, result.remaining), ((slow.pid,), (slow.pid,), ()))
        self.assertEqual(slow.wait(timeout=5), -signal.SIGTERM)

    def test_end_matching_kills_what_ignores_sigterm(self) -> None:
        tag = secrets.token_hex(6)
        child = self._child(f"cm-insp-{tag}", ignore_term=True)
        result = end_matching([f"cm-insp-{tag}"], wait_s=0.5, poll_s=0.05)
        self.assertEqual((result.found, result.remaining), ((child.pid,), ()))
        self.assertEqual(child.wait(timeout=5), -signal.SIGKILL)

    def test_no_tokens_or_a_blank_token_is_refused_before_anything_is_listed_or_signalled(self) -> None:
        def run(_argv, **_kw):
            raise AssertionError("ps must not run")

        for tokens in ([], [""], ["insp-1.colab", "  "], "insp-1.colab"):
            with self.subTest(tokens=tokens):
                with self.assertRaises(ValueError):
                    find_pids(tokens, run_fn=run)
                with self.assertRaises(ValueError):
                    end_matching(tokens, run_fn=run)
                with self.assertRaises(ValueError):
                    is_matching_process(1, tokens, run_fn=run)

    def test_nothing_to_end(self) -> None:
        result = end_matching([f"cm-insp-{secrets.token_hex(6)}"])
        self.assertEqual((result.found, result.remaining), ((), ()))


if __name__ == "__main__":
    unittest.main()
