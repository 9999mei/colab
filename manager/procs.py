"""Process identity before signaling, and listening-port holder lookup (Linux and macOS).

One implementation per capability, using tools both systems ship: `ps -ww -o stat= -o command= -p <pid>`
for a process's state and command line, `ps -ww -A -o pid= -o stat= -o command=` for the processes that carry
given tokens, and `lsof -nP -iTCP:<port> -sTCP:LISTEN -Fpc` for a port's holder.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

RunFn = Callable[..., Any]


# What port_holder says when the port is held but lsof shows no listener for it.
NO_VISIBLE_LISTENER = "未找到监听进程：其他用户的进程，或已绑定但未监听的套接字"


@dataclass(frozen=True)
class PortHolder:
    pid: int | None
    cmdline: str | None
    description: str


def read_cmdline(pid: int, *, run_fn: RunFn = subprocess.run) -> list[str] | None:
    """Command line of `pid` as whitespace-split tokens, or None when no such process runs.

    `ps` exits non-zero for a process that does not exist, and a zombie (state `Z`, exited but not
    yet reaped) has no command line left, so both count as gone. Failing to run `ps` at all
    raises, because treating "cannot look" as "process gone" would make callers discard a live PID.
    """
    if pid <= 0:
        return None
    try:
        proc = run_fn(
            ["ps", "-ww", "-o", "stat=", "-o", "command=", "-p", str(pid)],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"无法运行 ps 读取进程 {pid} 的命令行：{exc}") from exc
    if getattr(proc, "returncode", 1) != 0:
        return None
    tokens = (getattr(proc, "stdout", "") or "").split()
    if len(tokens) < 2 or tokens[0].startswith("Z"):
        return None
    return tokens[1:]


def _require_tokens(required_tokens: Sequence[str]) -> None:
    """An empty token list, or a blank token, would match every process; refuse it."""
    if isinstance(required_tokens, str) or not required_tokens or any(not str(tok).strip() for tok in required_tokens):
        raise ValueError(f"process identity needs non-blank tokens, got {required_tokens!r}")


def is_matching_process(
    pid: int,
    required_tokens: Sequence[str],
    *,
    run_fn: RunFn = subprocess.run,
) -> bool:
    """Return True iff pid exists and its command line contains every required token."""
    _require_tokens(required_tokens)
    cmdline = read_cmdline(pid, run_fn=run_fn)
    if not cmdline:
        return False
    joined = " ".join(cmdline)
    return all(tok in joined for tok in required_tokens)


def terminate_verified(
    pid: int,
    required_tokens: Sequence[str],
    *,
    sig: int = signal.SIGTERM,
    kill_pg: bool = False,
    run_fn: RunFn = subprocess.run,
    kill_fn: Callable[[int, int], None] = os.kill,
    killpg_fn: Callable[[int, int], None] = os.killpg,
) -> bool:
    """Verify the process command line before sending a signal to prevent killing a reused PID."""
    if not is_matching_process(pid, required_tokens, run_fn=run_fn):
        return False
    try:
        if kill_pg:
            killpg_fn(pid, sig)
        else:
            kill_fn(pid, sig)
    except ProcessLookupError:
        return False
    return True


def find_pids(required_tokens: Sequence[str], *, run_fn: RunFn = subprocess.run) -> list[int]:
    """Pids of the live processes whose command line contains every required token (zombies excluded).

    Failing to run `ps` raises, for the reason read_cmdline gives."""
    _require_tokens(required_tokens)
    try:
        proc = run_fn(
            ["ps", "-ww", "-A", "-o", "pid=", "-o", "stat=", "-o", "command="],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(f"无法运行 ps 列出进程：{exc}") from exc
    if getattr(proc, "returncode", 1) != 0:
        raise RuntimeError(f"ps 列出进程失败（退出码 {proc.returncode}）：{(proc.stderr or '').strip()}")
    pids: list[int] = []
    for line in (getattr(proc, "stdout", "") or "").splitlines():
        fields = line.split(None, 2)
        if len(fields) < 3 or fields[1].startswith("Z"):
            continue
        if all(tok in fields[2] for tok in required_tokens):
            pids.append(int(fields[0]))
    return pids


@dataclass(frozen=True)
class EndResult:
    found: tuple[int, ...]  # the processes carrying the tokens when first looked for
    signalled: tuple[int, ...]  # those still there after the grace: they had to be ended by signal
    remaining: tuple[int, ...]  # those still there after SIGTERM, SIGKILL, and a wait after each


def end_matching(
    required_tokens: Sequence[str],
    *,
    grace_s: float = 0.0,
    wait_s: float = 5.0,
    poll_s: float = 0.2,
    run_fn: RunFn = subprocess.run,
    kill_fn: Callable[[int, int], None] = os.kill,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> EndResult:
    """End every process whose command line carries all `required_tokens`: give them up to `grace_s` to end on
    their own, then SIGTERM what is left, wait up to `wait_s` for it to be gone, then SIGKILL and wait again.
    Each signal is sent through terminate_verified, so a pid reused meanwhile by another process is left alone.
    `signalled` empty means nothing had to be ended by signal."""
    found = tuple(find_pids(required_tokens, run_fn=run_fn))
    left = _wait_gone(required_tokens, list(found), grace_s, poll_s, run_fn, sleep_fn, clock_fn)
    signalled = tuple(left)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if not left:
            break
        for pid in left:
            terminate_verified(pid, required_tokens, sig=sig, run_fn=run_fn, kill_fn=kill_fn)
        left = _wait_gone(required_tokens, find_pids(required_tokens, run_fn=run_fn), wait_s, poll_s, run_fn, sleep_fn, clock_fn)
    return EndResult(found=found, signalled=signalled, remaining=tuple(left))


def _wait_gone(
    required_tokens: Sequence[str], left: list[int], wait_s: float, poll_s: float,
    run_fn: RunFn, sleep_fn: Callable[[float], None], clock_fn: Callable[[], float],
) -> list[int]:
    """Poll until no process carries the tokens or `wait_s` has passed; what is still there."""
    deadline = clock_fn() + wait_s
    while left and clock_fn() < deadline:
        sleep_fn(poll_s)
        left = find_pids(required_tokens, run_fn=run_fn)
    return left


def parse_lsof_port_holder(
    lsof_output: str,
    *,
    cmdline_fn: Callable[[int], list[str] | None] = read_cmdline,
) -> PortHolder | None:
    """Parse `lsof -Fpc` field output (`p<pid>`, `c<command>`, `f<fd>` lines) into a PortHolder."""
    pid: int | None = None
    command: str | None = None
    for line in lsof_output.splitlines():
        if line.startswith("p") and pid is None:
            try:
                pid = int(line[1:])
            except ValueError:
                continue
        elif line.startswith("c") and pid is not None and command is None:
            command = line[1:]
    if pid is None:
        return None
    argv = cmdline_fn(pid)
    cmd_str = " ".join(argv) if argv else (command or "")
    return PortHolder(pid=pid, cmdline=cmd_str, description=f"pid {pid} {cmd_str}".rstrip())


def port_holder(
    port: int,
    *,
    lsof_bin: Path,
    run_fn: RunFn = subprocess.run,
    cmdline_fn: Callable[[int], list[str] | None] = read_cmdline,
) -> PortHolder:
    """Name the process listening on TCP `port`.

    lsof lists only listening sockets of processes the current user may inspect, so a held port with
    no visible listener belongs to another user's process or to a socket bound without listening.
    """
    try:
        proc = run_fn(
            [str(lsof_bin), "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fpc"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError as exc:
        return PortHolder(pid=None, cmdline=None, description=f"无法查询占用者（{lsof_bin} 无法运行：{exc}）")
    holder = parse_lsof_port_holder(getattr(proc, "stdout", "") or "", cmdline_fn=cmdline_fn)
    if holder is None:
        return PortHolder(pid=None, cmdline=None, description=NO_VISIBLE_LISTENER)
    return holder
