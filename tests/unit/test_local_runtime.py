"""Unit tests for manager/local_runtime.py: the project's runtime is told apart from every other process by its
command line, started in its own session with its output in the run log, and ended by its pid only; `ps`, the
spawn, and the signals are a fake process table."""

from __future__ import annotations

import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from manager import local_runtime
from manager.local_runtime import RUN_LOG, LocalRuntime, RuntimeProcess


class _Table:
    """The processes `ps` lists (pid -> state and command line), the signals sent, and what a spawn starts."""

    def __init__(self) -> None:
        self.procs: dict[int, tuple[str, str]] = {}
        self.signals: list[tuple[int, int]] = []
        self.spawned: list[tuple[list[str], dict[str, Any]]] = []
        self.becomes: str | None = None  # what the started script execs into (None: it exits at once)

    def run(self, argv: list[str], **_kw: Any) -> Any:
        if "-A" in argv:
            out = "".join(f"{pid} {stat} {cmd}\n" for pid, (stat, cmd) in self.procs.items())
            return SimpleNamespace(returncode=0, stdout=out, stderr="")
        pid = int(argv[-1])
        if pid not in self.procs:
            return SimpleNamespace(returncode=1, stdout="", stderr="")
        stat, cmd = self.procs[pid]
        return SimpleNamespace(returncode=0, stdout=f"{stat} {cmd}\n", stderr="")

    def kill(self, pid: int, sig: int) -> None:
        self.signals.append((pid, sig))
        self.procs.pop(pid, None)

    def popen(self, argv: list[str], **kw: Any) -> Any:
        self.spawned.append((argv, kw))
        kw["stdout"].write(b"[local_comfy] start: ...\n")
        if self.becomes is not None:
            self.procs[777] = ("Ssl", self.becomes)
        return SimpleNamespace(poll=lambda: None if self.becomes is not None else 1)


class TestLocalRuntime(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.table = _Table()
        self.runtime = LocalRuntime(
            self.root, run_fn=self.table.run, popen_fn=self.table.popen, kill_fn=self.table.kill,
            sleep_fn=lambda _s: None, clock_fn=iter(range(0, 10_000)).__next__,
        )
        lay = self.runtime.layout
        self.comfy = (
            f"{lay.python} main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch --user-directory {lay.folder('user')} "
            f"--input-directory {lay.folder('input')}"
        )

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_its_process_is_the_runtimes_python_running_main_py_with_its_user_folder(self) -> None:
        lay = self.runtime.layout
        self.table.procs = {
            300: ("S", f"{lay.python} -c from multiprocessing.resource_tracker import main;main(50)"),  # its helper
            301: ("Sl", f"/home/u/ComfyUI/venv/bin/python main.py --port 8188 --user-directory /home/u/ComfyUI/user"),  # another ComfyUI
            302: ("Z", self.comfy),  # ended, not yet reaped
        }
        self.assertIsNone(self.runtime.find())
        self.table.procs[26661] = ("Ssl", self.comfy)
        self.assertEqual(self.runtime.find(), RuntimeProcess(26661, 8188))
        self.assertFalse(self.runtime.available())
        for path in (lay.python, lay.comfy_dir / "main.py", lay.extra_paths):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        self.assertTrue(self.runtime.available())

    def test_a_start_runs_the_script_in_its_own_session_and_waits_for_the_runtime(self) -> None:
        self.table.becomes = self.comfy.replace("--port 8188", "--port 8190")
        self.assertEqual(self.runtime.spawn(8190), RuntimeProcess(777, 8190))
        [(argv, kw)] = self.table.spawned
        self.assertEqual(argv, [sys.executable, str(self.root / "scripts" / "local_comfy.py"), "start", "--port", "8190"])
        self.assertEqual((kw["cwd"], kw["start_new_session"], kw["stdin"], kw["stderr"]), (str(self.root), True, subprocess.DEVNULL, subprocess.STDOUT))
        self.assertEqual(kw["stdout"].name, str(self.root / RUN_LOG))

        self.table.procs.clear()
        self.table.becomes = None  # the script ends before it is the runtime: the log's end says why
        with self.assertRaisesRegex(RuntimeError, r"启动脚本已退出（退出码 1）.*\[local_comfy\] start"):
            self.runtime.spawn(8188)

    def test_an_end_signals_the_runtime_only(self) -> None:
        self.table.procs = {26661: ("Ssl", self.comfy), 301: ("Sl", "/home/u/ComfyUI/venv/bin/python main.py --port 8189")}
        result = self.runtime.end()
        self.assertEqual((result.found, result.remaining, self.table.signals), ((26661,), (), [(26661, signal.SIGTERM)]))
        self.assertIn(301, self.table.procs)

    def test_the_port_comes_from_the_command_line(self) -> None:
        self.assertEqual(local_runtime.port_of(["python", "main.py", "--port", "8188"]), 8188)
        self.assertIsNone(local_runtime.port_of(["python", "main.py", "--port"]))


if __name__ == "__main__":
    unittest.main()
