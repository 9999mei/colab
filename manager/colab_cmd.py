"""Per-account colab CLI command builders, exec launcher, and allocation error classifier."""

from __future__ import annotations

import os
import re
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
    auth_error = "auth_error"  # the assignment call was refused: HTTP 401 / 403
    # A failed refresh of the credentials, reported without what failed: the CLI's "No valid default credentials
    # found." (printed for any failure of its start-up refresh, Google refusing or not reached:
    # colab_cli/auth.py:323-346), or a RefreshError ending the run (refused, or a retryable failure of Google's
    # token endpoint: the printed form does not say which). An authorization report that needs confirming.
    auth_unconfirmed = "auth_unconfirmed"
    network = "network"  # the request failed underneath HTTP: connection reset or refused, DNS, TLS, timeout
    server_error = "server_error"  # 502 / 504 after the CLI's own retries: the server's "try again later"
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
    503 or a timed-out POST, reconciling under the same notebook ID first, which a fresh invocation cannot.
    TYPER_STANDARD_TRACEBACK makes an uncaught error print as a plain traceback, whose last line names the
    exception and its message; the CLI's default boxed traceback wraps that line and prints the source lines
    around every frame, which classify_new_error must never read as the cause."""
    env = _base_env(cred_path, {"TYPER_STANDARD_TRACEBACK": "1"})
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


# What `colab new` of google-colab-cli 0.8.0 prints when an assignment does not succeed (the forms are recorded in
# tests/fixtures/colab_new by scripts/gate/colab_new_outputs.py). Two kinds of evidence only:
#  - a line the CLI writes itself, at the start of a line;
#  - the final exception of the traceback: `<qualified name>: <message>` (TYPER_STANDARD_TRACEBACK, set by
#    build_new_cmd), or `<name>: <message>` wrapped over the following lines (the CLI's default boxed form).
# Source lines a traceback prints (indented, or inside the box) are never read.
_CLI_LINES: tuple[tuple[str, NewErrorKind], ...] = (
    ("[colab] Allocation refused (precondition failed).", NewErrorKind.too_many_412),  # commands/session.py:177
    ("[colab] Backend rejected accelerator '", NewErrorKind.rejected_400),  # commands/session.py:191
    ("No valid default credentials found.", NewErrorKind.auth_unconfirmed),  # auth.py:341
)
_EXCEPTION_LINE = re.compile(r"^(?P<name>[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*): (?P<message>.*)$")
# An HTTP error of the assignment call (client.py:236-242): the status appears only as its reason phrase.
_ASSIGN_HTTP_ERROR = "colab_cli.client.ColabRequestError"
_ASSIGN_REQUEST = re.compile(r"^Failed to issue request (?:GET|POST) \S*/tun/m/assign\?\S*: (?P<reason>.+)$")
_REASON_KIND: dict[str, NewErrorKind] = {
    "Service Unavailable": NewErrorKind.unavailable_503,
    "Precondition Failed": NewErrorKind.too_many_412,
    "Bad Request": NewErrorKind.rejected_400,
    "Unauthorized": NewErrorKind.auth_error,
    "Forbidden": NewErrorKind.auth_error,  # colab_lib._translate_request_error treats 401 and 403 alike
    "Bad Gateway": NewErrorKind.server_error,
    "Gateway Timeout": NewErrorKind.server_error,
}
_EXCEPTION_KIND: dict[str, NewErrorKind] = {
    # requests' connection and timeout family (urllib3 failures arrive wrapped in these), and google-auth's
    # wrapper for the same failures during a token refresh
    "requests.exceptions.ConnectionError": NewErrorKind.network,
    "requests.exceptions.ConnectTimeout": NewErrorKind.network,
    "requests.exceptions.ReadTimeout": NewErrorKind.network,
    "requests.exceptions.Timeout": NewErrorKind.network,
    "requests.exceptions.SSLError": NewErrorKind.network,
    "requests.exceptions.ProxyError": NewErrorKind.network,
    "requests.exceptions.ChunkedEncodingError": NewErrorKind.network,
    "google.auth.exceptions.TransportError": NewErrorKind.network,
    "google.auth.exceptions.RefreshError": NewErrorKind.auth_unconfirmed,
}
# The boxed form prints the class name alone.
_EXCEPTION_KIND.update({name.rsplit(".", 1)[1]: kind for name, kind in list(_EXCEPTION_KIND.items())})


def _final_exception(output: str) -> tuple[str, str] | None:
    """(name, message) of the last exception line, its message joined with any lines it was wrapped onto."""
    lines = output.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _EXCEPTION_LINE.match(lines[i])
        if m is not None:
            return m["name"], "".join([m["message"], *lines[i + 1 :]]).strip()
    return None


def _cli_line(output: str) -> tuple[str, NewErrorKind] | None:
    for line in output.splitlines():
        for prefix, kind in _CLI_LINES:
            if line.startswith(prefix):
                return line, kind
    return None


def _decide(output: str) -> tuple[NewErrorKind, str]:
    """The kind of a failed `colab new` and the evidence it was decided from (one line)."""
    said = _cli_line(output)
    if said is not None:
        return said[1], said[0]
    final = _final_exception(output)
    if final is None:
        return NewErrorKind.other, ""
    name, message = final
    if name in (_ASSIGN_HTTP_ERROR, _ASSIGN_HTTP_ERROR.rsplit(".", 1)[1]):
        m = _ASSIGN_REQUEST.match(message)
        if m is None:
            return NewErrorKind.other, f"{name} (not the assignment call)"
        reason = m["reason"].strip()
        return _REASON_KIND.get(reason, NewErrorKind.other), f"{name}: {reason}"
    return _EXCEPTION_KIND.get(name, NewErrorKind.other), name


def classify_new_error(returncode: int, output: str) -> NewErrorKind:
    """Classify `colab new` from its exit status and combined stdout/stderr, by the forms above only."""
    if returncode == 0:
        return NewErrorKind.ok
    return _decide(output)[0]


def new_error_evidence(output: str) -> str:
    """What classify_new_error decides from, without the parts that differ between runs: the CLI's own line,
    the final exception's name, and for an HTTP error of the assignment call its reason phrase."""
    return _decide(output)[1]


def new_error_cause(output: str) -> str:
    """The line that states why `colab new` failed: the CLI's own line, else the final exception with its
    message, else the last non-empty line."""
    said = _cli_line(output)
    if said is not None:
        return said[0]
    final = _final_exception(output)
    if final is not None:
        return f"{final[0]}: {final[1]}"
    rest = [line.strip() for line in output.splitlines() if line.strip()]
    return rest[-1] if rest else ""


# What the `colab ssh --proxy-mode` bridge of google-colab-cli 0.8.0 prints when the runtime refuses the WebSocket
# upgrade because its one SSH session is taken (HTTP 429; commands/ssh.py:331-341, printed with this prefix at
# :384; recorded in tests/fixtures/colab_new/ssh_*.txt by scripts/gate/colab_new_outputs.py). ssh carries the
# bridge's stderr as its own.
_SSH_SLOT_BUSY_LINES = (
    "[colab] Already-active SSH session (HTTP 429)",
    "[colab] SSH session limit reached (HTTP 429)",
)


def ssh_slot_busy(stderr: str) -> bool:
    """True when the CLI says the machine's SSH session is taken: one of its own two lines, at a line's start."""
    return any(line.startswith(_SSH_SLOT_BUSY_LINES) for line in stderr.splitlines())
