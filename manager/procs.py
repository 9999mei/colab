"""Process identity verification before signaling and listening-port holder discovery."""

from __future__ import annotations

import os
import re
import signal
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

_SS_USER_RE = re.compile(r'users:\(\("([^"]+)",pid=(\d+)')


@dataclass(frozen=True)
class PortHolder:
    pid: int | None
    cmdline: str | None
    description: str


def read_cmdline(pid: int, *, proc_root: Path = Path("/proc")) -> list[str] | None:
    """Read /proc/<pid>/cmdline as a list of arguments, or None if unavailable."""
    if pid <= 0:
        return None
    try:
        raw = (proc_root / str(pid) / "cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    return [part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part]


def is_matching_process(
    pid: int,
    required_tokens: Sequence[str],
    *,
    proc_root: Path = Path("/proc"),
) -> bool:
    """Return True iff pid exists and its cmdline contains every required token."""
    cmdline = read_cmdline(pid, proc_root=proc_root)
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
    proc_root: Path = Path("/proc"),
    kill_fn: Callable[[int, int], None] = os.kill,
    killpg_fn: Callable[[int, int], None] = os.killpg,
) -> bool:
    """Verify process cmdline before sending a signal to prevent killing a reused PID."""
    if not is_matching_process(pid, required_tokens, proc_root=proc_root):
        return False
    try:
        if kill_pg:
            killpg_fn(pid, sig)
        else:
            kill_fn(pid, sig)
    except ProcessLookupError:
        return False
    return True


def parse_ss_port_holder(
    ss_output: str,
    *,
    cmdline_fn: Callable[[int], list[str] | None] = read_cmdline,
) -> PortHolder | None:
    """Parse `ss -ltnpH sport = :<port>` output into a PortHolder description."""
    listen_lines = [
        line.strip()
        for line in ss_output.splitlines()
        if line.strip().startswith("LISTEN")
    ]
    if not listen_lines:
        return None
    for line in listen_lines:
        m = _SS_USER_RE.search(line)
        if m:
            proc_name, pid_str = m.group(1), m.group(2)
            pid = int(pid_str)
            argv = cmdline_fn(pid)
            cmd_str = " ".join(argv) if argv else proc_name
            return PortHolder(
                pid=pid,
                cmdline=cmd_str,
                description=f"pid {pid} {cmd_str}",
            )
    # A LISTEN socket exists on this port, but ss hid users:(...) -> owned by another user.
    return PortHolder(pid=None, cmdline=None, description="其他用户的进程")


def port_holder(
    port: int,
    *,
    ss_bin: Path,
    run_fn: Callable[..., Any] = subprocess.run,
    cmdline_fn: Callable[[int], list[str] | None] = read_cmdline,
) -> PortHolder | None:
    """Inspect which process is listening on TCP `port` using `ss -ltnpH sport = :<port>`."""
    try:
        proc = run_fn(
            [str(ss_bin), "-ltnpH", f"sport = :{port}"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except OSError:
        return None
    if getattr(proc, "returncode", 1) != 0:
        return None
    return parse_ss_port_holder(getattr(proc, "stdout", ""), cmdline_fn=cmdline_fn)
