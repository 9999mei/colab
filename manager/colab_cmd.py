"""Per-account colab CLI command builders, exec launcher, and allocation error classifier."""

from __future__ import annotations

import os
import shlex
import subprocess
from enum import StrEnum
from pathlib import Path
from typing import Any, Callable


class NewErrorKind(StrEnum):
    ok = "ok"
    unavailable_503 = "unavailable_503"
    too_many_412 = "too_many_412"
    rejected_400 = "rejected_400"
    auth_error = "auth_error"
    other = "other"


def _require_cred_file(cred_path: Path) -> Path:
    resolved = cred_path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"missing account credential file: {resolved}")
    return resolved


def _base_env(cred_path: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    cred_abs = _require_cred_file(cred_path)
    env = dict(os.environ)
    env["GOOGLE_APPLICATION_CREDENTIALS"] = str(cred_abs)
    if extra:
        env.update(extra)
    return env


def _base_argv(colab_bin: Path, sessions_path: Path) -> list[str]:
    return [
        str(colab_bin.resolve()),
        "--auth",
        "adc",
        "--config",
        str(sessions_path.resolve()),
    ]


def build_new_cmd(
    colab_bin: Path,
    cred_path: Path,
    sessions_path: Path,
    *,
    session_name: str,
    gpu: str | None,
    high_mem: bool,
) -> tuple[list[str], dict[str, str]]:
    """Build `colab --auth adc --config <sessions> new -s <name> [--gpu <gpu>] [--high-mem]`.

    The CLI's own assignment retry is left on: within one invocation it re-posts the same request after a
    503 or a timed-out POST, reconciling under the same notebook ID first, which a fresh invocation cannot."""
    env = _base_env(cred_path)
    argv = [*_base_argv(colab_bin, sessions_path), "new", "-s", session_name]
    if gpu:
        argv.extend(["--gpu", gpu])
    if high_mem:
        argv.append("--high-mem")
    return argv, env


def build_exec_cmd(
    colab_bin: Path,
    cred_path: Path,
    sessions_path: Path,
    *,
    session_name: str,
    script_path: Path,
    timeout: float = 0,
) -> tuple[list[str], dict[str, str]]:
    """Build `colab --auth adc --config <sessions> exec -s <name> --timeout 0 -f <script>`."""
    env = _base_env(cred_path)
    argv = [
        *_base_argv(colab_bin, sessions_path),
        "exec",
        "-s",
        session_name,
        "--timeout",
        str(timeout),
        "-f",
        str(script_path.resolve()),
    ]
    return argv, env


def build_proxy_command(
    colab_bin: Path,
    cred_path: Path,
    sessions_path: Path,
    *,
    session_name: str,
) -> tuple[str, dict[str, str]]:
    """Build the shell-safe ProxyCommand string + env used ONLY by ssh_link.open_master."""
    env = _base_env(cred_path)
    argv = [*_base_argv(colab_bin, sessions_path), "ssh", "--proxy-mode", "-s", session_name]
    return shlex.join(argv), env


def start_exec(
    colab_bin: Path,
    cred_path: Path,
    sessions_path: Path,
    *,
    session_name: str,
    script_path: Path,
    log_path: Path,
    popen_fn: Callable[..., Any] = subprocess.Popen,
) -> Any:
    """Spawn `colab exec --timeout 0 -f <script>` in its own process group."""
    argv, env = build_exec_cmd(
        colab_bin,
        cred_path,
        sessions_path,
        session_name=session_name,
        script_path=script_path,
        timeout=0,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fp = open(log_path, "a", encoding="utf-8")
    try:
        return popen_fn(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_fp,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    finally:
        log_fp.close()


def classify_new_error(returncode: int, output: str) -> NewErrorKind:
    """Classify `colab new` exit status and combined stdout/stderr output."""
    if returncode == 0:
        return NewErrorKind.ok
    low = output.lower()
    if "service unavailable" in low or " 503" in low or "http 503" in low or "503 " in low:
        return NewErrorKind.unavailable_503
    if (
        "412" in low
        or "precondition failed" in low
        or "toomanyassignments" in low
        or "too many active sessions" in low
    ):
        return NewErrorKind.too_many_412
    if (
        "backend rejected accelerator" in low
        or " 400" in low
        or "http 400" in low
        or "400 bad request" in low
    ):
        return NewErrorKind.rejected_400
    if (
        "401" in low
        or "unauthorized" in low
        or "refresherror" in low
        or "no valid default credentials" in low
    ):
        return NewErrorKind.auth_error
    return NewErrorKind.other
