"""The project's own local ComfyUI runtime: where it lives, whether it is set up, the process of it that runs,
starting it in the background, and ending it (logic layer; manager/local_comfy.py decides when the page may).

It lives in .pp/comfy-local/ of the project; scripts/local_comfy.py sets it up and starts it, and reads its layout
from here. Its process is told apart from every other by its command line: the runtime's own Python running main.py
with the runtime's user folder, which is what `scripts/local_comfy.py start` execs whoever started it (the page, the
desktop launcher, a terminal). Only such a process is signalled, and only after its command line is read again
(manager/procs.py: `ps`, on Linux and macOS alike). What its process holds of this PC's GPU is read with the card's
memory (manager/gpu_memory.py: nvidia-smi).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from manager import gpu_memory, procs

RUNTIME_DIR = Path(".pp") / "comfy-local"
WORK_FOLDERS = ("user", "input", "output", "temp")
RUN_LOG = Path(".pp") / "tmp" / "local_comfy_run.log"  # the started runtime's output (scripts/desktop_launch.sh writes the same)
SPAWN_WAIT_S = 10.0  # how long a start waits for the started script to have become the runtime's process
STOP_WAIT_S = 10.0  # how long an end waits after SIGTERM, and again after SIGKILL
POLL_S = 0.1


@dataclass(frozen=True)
class Layout:
    """The runtime's folder and what is in it (comfy_env.Place makes the same venv and checkout under `root`)."""

    root: Path

    @property
    def python(self) -> Path:
        return self.root / "venv" / "bin" / "python"

    @property
    def comfy_dir(self) -> Path:
        return self.root / "ComfyUI"

    @property
    def extra_paths(self) -> Path:
        return self.root / "extra_model_paths.yaml"

    def folder(self, name: str) -> Path:
        return self.root / name

    def is_set_up(self) -> bool:
        """What `start` needs: the venv's Python, the checkout, and the model folders it shares."""
        return self.python.is_file() and (self.comfy_dir / "main.py").is_file() and self.extra_paths.is_file()

    def identity(self) -> list[str]:
        """What the command line of the runtime's ComfyUI carries, and no other process's does."""
        return [str(self.python), "main.py", f"--user-directory {self.folder('user')}"]


def layout(project_root: Path) -> Layout:
    return Layout(project_root / RUNTIME_DIR)


@dataclass(frozen=True)
class RuntimeProcess:
    pid: int
    port: int | None  # the --port it was started with (None: not on its command line)


def port_of(argv: list[str]) -> int | None:
    for flag, value in zip(argv, argv[1:]):
        if flag == "--port" and value.isdigit():
            return int(value)
    return None


class LocalRuntime:
    def __init__(
        self,
        project_root: Path,
        *,
        run_fn: procs.RunFn = subprocess.run,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        kill_fn: Callable[[int, int], None] = os.kill,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._root = project_root
        self.layout = layout(project_root)
        self._run = run_fn
        self._popen = popen_fn
        self._kill = kill_fn
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._child: Any = None  # the last process this manager started: reaped once it has ended
        self._child_lock = threading.Lock()

    def available(self) -> bool:
        return self.layout.is_set_up()

    def find(self) -> RuntimeProcess | None:
        """The runtime's running process (the lowest pid, should there be more). RuntimeError when `ps` cannot run."""
        self._reap()
        for pid in sorted(procs.find_pids(self.layout.identity(), run_fn=self._run)):
            argv = procs.read_cmdline(pid, run_fn=self._run)
            if argv is not None:
                return RuntimeProcess(pid, port_of(argv))
        return None

    def gpu(self) -> gpu_memory.GpuMemory | None:
        """This PC's GPU memory now, with what each process holds of it (the runtime's among them); None without a reading."""
        return gpu_memory.read(run_fn=self._run)

    @staticmethod
    def port_in_use(port: int) -> bool:
        """Whether something already listens on 127.0.0.1:port (where the runtime would listen)."""
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1.0):
                return True
        except OSError:
            return False

    def spawn(self, port: int) -> RuntimeProcess:
        """Start the runtime on 127.0.0.1:port in its own session (it outlives the manager), its output in RUN_LOG,
        and wait for the started script to have become the runtime's process; RuntimeError, with the log's end,
        when it ends first or does not within SPAWN_WAIT_S."""
        log_path = self._root / RUN_LOG
        log_path.parent.mkdir(parents=True, exist_ok=True)
        argv = [sys.executable, str(self._root / "scripts" / "local_comfy.py"), "start", "--port", str(port)]
        with open(log_path, "wb") as log:
            child = self._popen(
                argv, cwd=str(self._root), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        with self._child_lock:
            self._child = child
        deadline = self._clock() + SPAWN_WAIT_S
        while True:
            found = self.find()
            if found is not None:
                return found
            code = child.poll()
            if code is not None or self._clock() >= deadline:
                ended = f"启动脚本已退出（退出码 {code}）" if code is not None else f"{SPAWN_WAIT_S:g} 秒内没有出现本机 ComfyUI 的进程"
                raise RuntimeError(f"{ended}：{' '.join(argv)}；日志 {log_path} 末尾：{_tail(log_path)}")
            self._sleep(POLL_S)

    def end(self) -> procs.EndResult:
        """SIGTERM the runtime's processes, SIGKILL what is left after STOP_WAIT_S, each checked by its command line."""
        result = procs.end_matching(
            self.layout.identity(), wait_s=STOP_WAIT_S, poll_s=POLL_S, run_fn=self._run, kill_fn=self._kill,
            sleep_fn=self._sleep, clock_fn=self._clock,
        )
        self._reap()
        return result

    def _reap(self) -> None:
        """Forget the started process once it has ended; poll() reaps it, so it does not linger as a zombie of the manager."""
        with self._child_lock:
            if self._child is not None and self._child.poll() is not None:
                self._child = None


def _tail(path: Path, lines: int = 5) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"（读不到：{exc}）"
    return " | ".join(text.strip().splitlines()[-lines:]) or "（空）"
