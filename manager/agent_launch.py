"""Start the VM agent and confirm that it runs: a launch counts once the agent's status file shows it.

Neither the spawn of `colab exec` nor that process being alive says the agent runs: colab_cli 0.8.0
can lose its connection on its first step, before it sends the launch script, and then stay alive
(execution.py re-raises without runtime.stop(), and the websocket thread is not a daemon), which is
how a real L4 sat deploying for 12 minutes with no agent. What says the agent runs is its status.json
carrying this deployment's id: the agent writes it as its first step (agent/status.py), before any
install.

A repeated launch cannot start a second agent: the agent takes an exclusive flock on agent.lock and a
second one exits at once without writing status.json (agent/main.py acquire_lock), and a launch sent
to the kernel that already runs the agent waits behind it.

Only a look at the status file is evidence about the agent. A probe that could not look at all
(CannotLook: the caller could not restore its means of looking) says nothing, so it never leads to a
repeated launch or to "the agent never ran"; looking goes on, within the launches' whole bound
(LAUNCH_ATTEMPTS x AGENT_SHOW_S from the first launch), and a VM that cannot be looked at for all of
it fails as such.

AGENT_SHOW_S is 120 s per launch: `colab exec` connects or gives up within 66 s (3 tries of a 10 s
kernel request and a 10 s websocket wait, 2 s and 4 s apart: colab_cli runtime.py kernel_client,
jupyter_kernel_client REQUEST_TIMEOUT), the agent's first write follows at once, and the rest covers
the 5 s probe cadence and one slow probe (15 s SSH timeout, vm.probe). LAUNCH_ATTEMPTS is 3: the lost
connection seen on the real L4 did not recur on the three hand runs that followed it, and three
launches bound a machine without an agent to about 6 minutes before it fails.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from agent.proc_exit import describe_exit
from manager import procs
from manager.vm import VmStatus

AGENT_SHOW_S = 120.0
LAUNCH_ATTEMPTS = 3
PROBE_INTERVAL_S = 5.0  # the monitor's probe cadence


@dataclass(frozen=True)
class LaunchResult:
    proc: Any | None = None  # the launch whose agent runs
    error: str | None = None  # why the agent never ran, after every launch
    stopped: bool = False  # the machine was stopped meanwhile; its stop path ends the recorded launch


class CannotLook(Exception):
    """The status file could not be looked at at all; raised by probe_fn once its means of looking (the
    SSH connection) could not be restored."""


_SEEN, _ABSENT, _BLIND, _STOPPED = "seen", "absent", "blind", "stopped"


@dataclass(frozen=True)
class RecordedLaunch:
    """A launch recorded before a manager restart, known only by its pid: running while that pid is still a
    `colab exec` of this session (procs.is_matching_process; a pid reused by anything else is not it)."""

    pid: int
    session_name: str

    def poll(self) -> int | None:
        return None if procs.is_matching_process(self.pid, ["exec", self.session_name]) else 0


def launch_agent(
    *,
    deployment_id: str,
    exec_log: Path,
    start_fn: Callable[[], Any],
    keep_fn: Callable[[Any], bool],
    stop_fn: Callable[[Any], None],
    probe_fn: Callable[[], VmStatus],
    log_fn: Callable[[str], None],
    wait_fn: Callable[[float], bool],
    clock_fn: Callable[[], float],
) -> LaunchResult:
    """Launch until the agent shows itself, at most LAUNCH_ATTEMPTS times.

    start_fn spawns one launch (Popen-like, appending to exec_log); keep_fn records it and returns False
    when the machine is no longer deploying; stop_fn ends a launch; probe_fn reads status.json;
    wait_fn waits and returns True when the machine was stopped meanwhile.
    """
    error = ""
    give_up_at = clock_fn() + LAUNCH_ATTEMPTS * AGENT_SHOW_S
    for n in range(1, LAUNCH_ATTEMPTS + 1):
        offset = exec_log.stat().st_size if exec_log.exists() else 0
        proc = start_fn()
        if not keep_fn(proc):
            stop_fn(proc)
            return LaunchResult(stopped=True)
        log_fn(f"第 {n}/{LAUNCH_ATTEMPTS} 次启动远端 agent，等待它写出状态文件（最多 {AGENT_SHOW_S:.0f} 秒）")
        kind, why = _await_agent(
            deployment_id, proc, probe_fn=probe_fn, wait_fn=wait_fn, clock_fn=clock_fn, give_up_at=give_up_at
        )
        if kind == _SEEN:
            log_fn(f"远端 agent 已运行（第 {n} 次启动）")
            return LaunchResult(proc=proc)
        if kind == _STOPPED:
            return LaunchResult(stopped=True)
        if kind == _BLIND:  # nothing says the agent is absent: no further launch
            log_fn(why)
            return LaunchResult(error=f"{why}（启动输出：{exec_log}）")
        stop_fn(proc)
        error = f"{why}；启动输出最后一行：{_last_line(exec_log, offset)}"
        log_fn(f"第 {n} 次启动后 agent 未运行：{error}")
    return LaunchResult(error=f"远端 agent {LAUNCH_ATTEMPTS} 次启动均未运行，最后一次：{error}（完整输出：{exec_log}）")


def await_recorded_launch(
    *,
    deployment_id: str,
    launch: RecordedLaunch,
    probe_fn: Callable[[], VmStatus],
    log_fn: Callable[[str], None],
    wait_fn: Callable[[float], bool],
    clock_fn: Callable[[], float],
) -> bool | None:
    """After a manager restart, the launch recorded before it: looked for as a launch is (_await_agent, one
    AGENT_SHOW_S window from now) and never launched again here. True once the agent's status file shows this
    deployment; False when it did not show (a look found none and the launch ended or the window passed, or
    nothing could be looked at); None when the machine was stopped meanwhile."""
    log_fn(f"管理器重启前已启动过远端 agent（启动进程 {launch.pid}），先等待它写出状态文件（最多 {AGENT_SHOW_S:.0f} 秒）")
    kind, why = _await_agent(
        deployment_id, launch, probe_fn=probe_fn, wait_fn=wait_fn, clock_fn=clock_fn, give_up_at=clock_fn() + AGENT_SHOW_S
    )
    if kind == _STOPPED:
        return None
    if kind == _SEEN:
        log_fn("重启前启动的远端 agent 已运行，不再启动")
        return True
    log_fn(f"重启前启动的远端 agent 未运行：{why}；结束那次启动后重新部署")
    return False


def _await_agent(
    deployment_id: str,
    proc: Any,
    *,
    probe_fn: Callable[[], VmStatus],
    wait_fn: Callable[[float], bool],
    clock_fn: Callable[[], float],
    give_up_at: float,
) -> tuple[str, str]:
    """(_SEEN, "") once the agent's status file shows this deployment; (_ABSENT, why) when a look found no
    agent and the launch ended or its window passed; (_BLIND, why) when nothing could be looked at up to
    give_up_at; (_STOPPED, "") when the machine was stopped."""
    deadline = clock_fn() + AGENT_SHOW_S
    while True:
        looked = True
        try:
            seen = probe_fn().deployment_id
        except CannotLook as exc:
            looked, last_read = False, str(exc)
        except Exception as exc:  # noqa: BLE001 - looked, but no status file of an agent yet; the last read is reported
            last_read = str(exc)
        else:
            if seen == deployment_id:
                return _SEEN, ""
            last_read = f"状态文件属于另一次部署 {seen}"
        now = clock_fn()
        if looked:
            code = proc.poll()
            if code is not None:
                return _ABSENT, f"启动进程已结束（{describe_exit(code)}），状态文件未出现（最后一次读取：{last_read}）"
            if now >= deadline:
                return _ABSENT, f"{AGENT_SHOW_S:.0f} 秒内状态文件未出现（最后一次读取：{last_read}）"
        elif now >= give_up_at:
            return _BLIND, (
                f"{LAUNCH_ATTEMPTS * AGENT_SHOW_S:.0f} 秒内无法查看 VM 上的状态文件，无法确认远端 agent 是否运行：{last_read}"
            )
        if wait_fn(PROBE_INTERVAL_S):
            return _STOPPED, ""


def _last_line(path: Path, offset: int) -> str:
    """The last non-empty line this launch appended to its log (the CLI's own error, when it raised)."""
    try:
        with open(path, "rb") as fp:
            fp.seek(offset)
            text = fp.read().decode("utf-8", errors="replace")
    except FileNotFoundError:
        return "（无输出）"
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1][-300:] if lines else "（无输出）"
