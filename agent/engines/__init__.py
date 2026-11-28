"""VM engine registry (stdlib only; registers vLLM and ComfyUI)."""

from __future__ import annotations

import os
import signal
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from agent.plan import InstancePlan


HEALTH_PROBE_TIMEOUT_S = 3.0
STOP_WAIT_S = 5.0  # for the main process after SIGTERM, then again after SIGKILL
EXIT_POLL_S = 0.1  # how often stop() looks whether the main process has exited


def pid_exists(pid: int) -> bool:
    """True when some process (of any user) has this pid."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class DeterministicFailure(RuntimeError):
    """Non-recoverable VM failure triggering 30s grace + immediate unassign()."""


def probe_http_health(urlopen_fn: Callable[..., Any], url: str) -> str | None:
    """One GET of an engine's health URL: None on 200, else what was seen (timeout, refusal, status).

    The same probe for every engine; what a miss means is decided by agent.health, not here.
    """
    try:
        with urlopen_fn(url, timeout=HEALTH_PROBE_TIMEOUT_S) as resp:
            return None if resp.status == 200 else f"HTTP {resp.status}"
    except OSError as exc:
        return f"{type(exc).__name__}: {exc}"


class Engine(ABC):
    name: str
    # How a started instance's process and its group are looked at and signalled; tests replace these.
    getpgid_fn: Callable[[int], int] = staticmethod(os.getpgid)
    killpg_fn: Callable[[int, int], None] = staticmethod(os.killpg)
    waitid_fn: Callable[[int, int, int], Any] = staticmethod(os.waitid)
    pid_exists_fn: Callable[[int], bool] = staticmethod(pid_exists)

    def __init__(self) -> None:
        self._groups: dict[int, int] = {}  # pid of a started instance's process -> the process group it leads

    def record_group(self, proc: Any) -> None:
        """Right after a started instance's process was spawned (agent/main.py deploy_instances), while its pid is
        certainly that process's: the process group it leads, when the engine started it in a group of its own
        (start_new_session=True: the group's id is its pid), is the group stop() may signal; a process that does
        not lead its own group is signalled alone."""
        try:
            pgid = self.getpgid_fn(proc.pid)
        except ProcessLookupError:
            return
        if pgid == proc.pid:
            self._groups[proc.pid] = pgid

    @abstractmethod
    def steps(self, instances: list[InstancePlan]) -> list[dict[str, Any]]:
        """Derive ordered step items for status.json."""

    @abstractmethod
    def install(
        self, run_fn: Callable[..., None], log_fn: Callable[[str], None]
    ) -> None:
        """Install engine runtime packages once per machine."""

    @abstractmethod
    def download(
        self,
        inst: InstancePlan,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
    ) -> Path:
        """Download weights for inst and return local model directory."""

    @abstractmethod
    def start(
        self,
        inst: InstancePlan,
        model_dir: Path,
        log_path: Path,
        popen_fn: Callable[..., Any],
    ) -> Any:
        """Launch engine server process for inst."""

    @abstractmethod
    def probe_health(self, inst: InstancePlan) -> str | None:
        """None when the instance's health endpoint answered 200, else what the probe saw."""

    @abstractmethod
    def measure(self, inst: InstancePlan) -> dict[str, Any]:
        """Return {busy: bool, activity: str, view: dict} for watchdog and status."""

    # --- Phase 2 backward-compatible lifecycle hooks ---

    def install_for(
        self,
        instances: list[InstancePlan],
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
    ) -> None:
        """Install engine runtime with access to target instances and progress updates."""
        del instances, progress_fn
        self.install(run_fn, log_fn)

    def download_for(
        self,
        inst: InstancePlan,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
    ) -> Path:
        """Download weights with optional step progress updates."""
        del progress_fn
        return self.download(inst, run_fn, log_fn)

    def convert(
        self,
        inst: InstancePlan,
        model_dir: Path,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
    ) -> None:
        """Optional weight conversion phase after download and before start."""
        del inst, model_dir, run_fn, log_fn, progress_fn

    def can_reuse(
        self,
        inst: InstancePlan,
        log_fn: Callable[[str], None] = lambda _m: None,
    ) -> bool:
        """Return True if an already-running healthy process on inst.port matches this instance.

        Engines overriding this must raise RuntimeError when inst.port is occupied by a
        different model/instance instead of silently adopting or spawning a duplicate.
        """
        del log_fn
        return self.probe_health(inst) is None

    def smoke(
        self,
        inst: InstancePlan,
        model_dir: Path,
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
        *,
        timeout_s: float | None = None,
        log_path: Path | None = None,
        reused: bool = False,
    ) -> None:
        """Optional post-start smoke verification executed before marking instance ready."""
        del inst, model_dir, log_fn, progress_fn, timeout_s, log_path, reused

    def stop(
        self,
        inst: InstancePlan,
        proc: Any,
        log_fn: Callable[[str], None] = lambda _m: None,
    ) -> None:
        """End a started instance and, when the group it leads was recorded at spawn (record_group), every process
        of that group (vLLM's worker processes hold GPU memory of their own and can outlive the main process):
        SIGTERM, SIGKILL when the main process has not exited within STOP_WAIT_S, then SIGKILL to what is left of
        the group. A group is signalled only while its id is certainly still that group's: before the main process
        is reaped (an exited but unreaped process keeps its pid, so the group's id cannot be given out again), or,
        once a health poll has reaped it, when no process has that pid (Linux does not give out the id of a group
        with a live member; a process with that pid is a new one that took the free number)."""
        del inst
        if proc is None:
            return
        pgid = self._groups.pop(proc.pid, None)
        try:
            if proc.returncode is None:  # not reaped yet
                self._signal(proc, pgid, signal.SIGTERM)
                if not self._exited_unreaped(proc, STOP_WAIT_S):
                    self._signal(proc, pgid, signal.SIGKILL)
                    self._exited_unreaped(proc, STOP_WAIT_S)
                if pgid is not None:
                    self._killpg(pgid, signal.SIGKILL)  # the rest of the group, while its leader still holds the id
                proc.wait(timeout=STOP_WAIT_S)
            elif pgid is not None:
                if self.pid_exists_fn(pgid):
                    log_fn(f"实例主进程 {pgid} 已结束，该进程号已属于另一个进程：不向进程组 {pgid} 发送信号")
                else:
                    self._killpg(pgid, signal.SIGKILL)
        except Exception as exc:  # noqa: BLE001
            log_fn(f"停止引擎子进程时忽略异常：{exc}")

    def _exited_unreaped(self, proc: Any, timeout_s: float) -> bool:
        """Whether the main process exits within timeout_s, looked at without reaping it (WNOWAIT)."""
        give_up_at = time.monotonic() + timeout_s
        while self.waitid_fn(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None:
            if time.monotonic() >= give_up_at:
                return False
            time.sleep(EXIT_POLL_S)
        return True

    def _signal(self, proc: Any, pgid: int | None, sig: int) -> None:
        """The instance's group when it leads a recorded one, else its process alone (not reaped: its pid is its own)."""
        if pgid is not None:
            self._killpg(pgid, sig)
            return
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            pass

    def _killpg(self, pgid: int, sig: int) -> None:
        try:
            self.killpg_fn(pgid, sig)
        except ProcessLookupError:
            pass  # no process of the group is left


ENGINE_REGISTRY: dict[str, type[Engine]] = {}


def register_engine(cls: type[Engine]) -> type[Engine]:
    ENGINE_REGISTRY[cls.name] = cls
    return cls


def get_engine(name: str) -> Engine:
    # Lazily load built-in engines whenever a requested name is not yet registered.
    if name not in ENGINE_REGISTRY:
        from agent.engines import vllm as _vllm  # noqa: F401
        from agent.engines import comfy as _comfy  # noqa: F401
    cls = ENGINE_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unsupported VM engine: {name!r}")
    return cls()
