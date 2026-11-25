"""Runtime audit-hook isolation guard for unit tests.

Prevents unit tests from touching real user state/config/SSH directories,
binding/connecting to real manager/gateway ports, or spawning real colab/ssh/notify-send/osascript.
"""

from __future__ import annotations

import os
import shlex
import sys
import threading
from pathlib import Path

from manager.config import Config

FORBIDDEN_HOME_RELPATHS: tuple[str, ...] = (
    ".config/colab-manager",
    ".cache/colab-manager",
    ".config/colab-cli",
    ".ssh",
    ".cache/qwen38",
)

# Only binaries Python itself starts are visible to this hook (subprocess/os.exec audit events);
# tools started by a bash child (uv, curl, ssh-keygen in qwen.sh) are kept out by tests/fixtures/shell_env.py.
FORBIDDEN_BINARIES: frozenset[str] = frozenset({"colab", "ssh", "notify-send", "osascript"})

_PATH_EVENTS_ARG0: frozenset[str] = frozenset(
    {
        "open",
        "os.listdir",
        "os.scandir",
        "os.mkdir",
        "os.remove",
        "os.rmdir",
        "os.chmod",
        "os.chown",
        "os.utime",
        "os.truncate",
        "os.chdir",
        "pathlib.Path.glob",
        "sqlite3.connect",
    }
)

_PATH_EVENTS_ARG0_1: frozenset[str] = frozenset(
    {
        "os.rename",
        "os.link",
        "os.symlink",
        "shutil.copyfile",
    }
)

_EXEC_EVENTS: frozenset[str] = frozenset(
    {
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
        "os.spawn",
    }
)


class IsolationViolation(RuntimeError):
    """Raised immediately when a unit test violates sandbox isolation."""


def _to_path_str(val: object) -> str | None:
    if isinstance(val, str):
        return val
    if isinstance(val, bytes):
        return os.fsdecode(val)
    if isinstance(val, os.PathLike):
        return os.fsdecode(os.fspath(val))
    return None


def _norm_abs(raw: str, base_cwd: str) -> str:
    if not os.path.isabs(raw):
        raw = os.path.join(base_cwd, raw)
    return os.path.normpath(raw)


def _is_under(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + os.sep)


def _extract_command_candidates(event: str, args: tuple[object, ...]) -> list[str]:
    candidates: list[str] = []
    if event == "subprocess.Popen" and len(args) >= 2:
        executable, cmd_args = args[0], args[1]
        exe_str = _to_path_str(executable)
        if exe_str:
            candidates.append(exe_str)
        if isinstance(cmd_args, (list, tuple)) and cmd_args:
            first = _to_path_str(cmd_args[0])
            if first:
                candidates.append(first)
            # Also inspect shell -c payloads (e.g. ["/bin/sh", "-c", "colab ..."])
            if len(cmd_args) >= 3 and _to_path_str(cmd_args[1]) in {"-c", "-lc"}:
                script = _to_path_str(cmd_args[2])
                if script:
                    candidates.extend(_shell_tokens(script))
        else:
            cmd_str = _to_path_str(cmd_args)
            if cmd_str:
                candidates.extend(_shell_tokens(cmd_str))
    elif event == "os.system" and args:
        cmd_str = _to_path_str(args[0])
        if cmd_str:
            candidates.extend(_shell_tokens(cmd_str))
    elif event in {"os.exec", "os.posix_spawn", "os.spawn"} and args:
        first = _to_path_str(args[0])
        if first:
            candidates.append(first)
        if len(args) >= 2 and isinstance(args[1], (list, tuple)) and args[1]:
            arg0 = _to_path_str(args[1][0])
            if arg0:
                candidates.append(arg0)
    return candidates


def _shell_tokens(cmd: str) -> list[str]:
    try:
        return shlex.split(cmd)
    except ValueError:
        return cmd.split()


def build_isolation_hook(
    *,
    real_home: Path,
    allowed_tmp_dir: Path,
    forbidden_ports: frozenset[int] | None = None,
):
    """Build a sys.addaudithook callback enforcing unit-test isolation."""
    real_home_norm = os.path.normpath(str(real_home))
    forbidden_roots = tuple(
        os.path.normpath(os.path.join(real_home_norm, rel))
        for rel in FORBIDDEN_HOME_RELPATHS
    )
    allowed_tmp_norm = os.path.normpath(str(allowed_tmp_dir))
    # Default forbidden ports derive from Config's authoritative default values.
    default_ports = frozenset({Config.manager_port, Config.gateway_port})
    blocked_ports = default_ports if forbidden_ports is None else forbidden_ports
    state = threading.local()

    def _check_path(raw: object, event: str) -> None:
        text = _to_path_str(raw)
        if not text:
            return
        cwd = os.getcwd()
        norm = _norm_abs(text, cwd)
        if _is_under(norm, allowed_tmp_norm):
            return
        for root in forbidden_roots:
            if _is_under(norm, root):
                raise IsolationViolation(
                    f"isolation violation ({event}): access to forbidden path {norm!r} "
                    f"(under real HOME {root!r})"
                )

    def _check_exec(event: str, args: tuple[object, ...]) -> None:
        cwd = os.getcwd()
        for cand in _extract_command_candidates(event, args):
            base = os.path.basename(cand)
            if base not in FORBIDDEN_BINARIES:
                continue
            # Allow fake executables explicitly created inside the isolated temp dir.
            if os.sep in cand:
                norm = _norm_abs(cand, cwd)
                if _is_under(norm, allowed_tmp_norm):
                    continue
            raise IsolationViolation(
                f"isolation violation ({event}): spawning real binary {cand!r} is forbidden in unit tests"
            )

    def hook(event: str, args: tuple[object, ...]) -> None:
        if getattr(state, "active", False):
            return
        state.active = True
        try:
            if event in _PATH_EVENTS_ARG0 and args:
                _check_path(args[0], event)
            elif event in _PATH_EVENTS_ARG0_1 and len(args) >= 2:
                _check_path(args[0], event)
                _check_path(args[1], event)
            elif event in {"socket.bind", "socket.connect"} and len(args) >= 2:
                addr = args[1]
                if isinstance(addr, tuple) and len(addr) >= 2 and isinstance(addr[1], int):
                    if addr[1] in blocked_ports:
                        raise IsolationViolation(
                            f"isolation violation ({event}): port {addr[1]} is reserved for real manager/gateway"
                        )
                elif isinstance(addr, (str, bytes)):
                    _check_path(addr, event)
            elif event in _EXEC_EVENTS:
                _check_exec(event, args)
        finally:
            state.active = False

    return hook


def install_isolation_hook(
    *,
    real_home: Path,
    allowed_tmp_dir: Path,
    forbidden_ports: frozenset[int] | None = None,
) -> None:
    """Install the isolation audit hook into the current Python interpreter."""
    sys.addaudithook(
        build_isolation_hook(
            real_home=real_home,
            allowed_tmp_dir=allowed_tmp_dir,
            forbidden_ports=forbidden_ports,
        )
    )
