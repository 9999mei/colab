#!/usr/bin/env python3
"""Record what `colab new` of the installed google-colab-cli prints for each way an assignment can end, and what
its `colab ssh --proxy-mode` bridge prints when the runtime refuses the connection because its SSH session is taken.

The real CLI (`colab_cli.cli.main`, the code the `colab` command runs) is started in a child process with its HTTP
layer replaced: requests' transport adapter answers the assignment GET/POST (and a token refresh) with a chosen
status, or sends the request to a real local socket that resets it, never answers, or does not listen, so the
network failure comes up through urllib3 and requests as it does in use; a DNS or TLS failure is raised where
urllib3 would raise it. Nothing leaves the machine and no credential is used: google.auth.default returns a
token, HOME and the sessions file are temporary. Each output is
written as tests/fixtures/colab_new/<case>.txt (combined stdout + stderr, as the manager reads it), with the
installation's own paths replaced by `<site-packages>` / `<python>`.

The SSH cases (SSH_CASES) run `colab ssh --proxy-mode -s <name>`, as the manager's ProxyCommand does
(manager/colab_cmd.py build_proxy_command), against a session record whose URL is a local socket that answers the
WebSocket upgrade with HTTP 429 and a chosen body; HOME holds a stand-in public key.

`colab new` is recorded as the manager runs it (manager/colab_cmd.py build_new_cmd: plain tracebacks through
TYPER_STANDARD_TRACEBACK), except the `_rich` case, the boxed traceback the user saw before that. The `_prefix`
variant of it puts the CLI under an install prefix whose path holds 412, 400, 401 and 503, as any install path may.

Regenerate after a CLI upgrade, with the installed CLI's interpreter (the gate's):
    "$(bash scripts/colab_env.sh python)" scripts/gate/colab_new_outputs.py
The gate's static check `colab_new_outputs` (scripts/gate/static.py) re-records every case and fails when what
the classifier decides from differs from these files.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "tests" / "fixtures" / "colab_new"
REGENERATE = '"$(bash scripts/colab_env.sh python)" scripts/gate/colab_new_outputs.py'  # the gate's interpreter: the installed CLI's
RICH_PREFIX_CASE = "post_connection_reset_rich_prefix"  # derived from post_connection_reset_rich, not run
DIGIT_PREFIX = "/opt/build-412/py-400/env-401/rel-503/lib/python3.14/site-packages"

# case -> (how the assignment GET ends, how the POST ends, how a token refresh ends, plain traceback,
#          whether the stored token is still valid when the CLI starts)
#   a status number: the transport answers it; reset / timeout / refused: the request goes to a real local socket
#   that resets it after reading it, never answers, or does not listen; dns / tls: urllib3 raises that failure.
CASES: dict[str, tuple[str, str, str, bool, bool]] = {
    "ok": ("200", "200", "200", True, True),
    "post_503": ("200", "503", "200", True, True),
    "get_503": ("503", "-", "200", True, True),
    "post_412": ("200", "412", "200", True, True),
    "get_412": ("412", "-", "200", True, True),
    "post_400": ("200", "400", "200", True, True),
    "post_401": ("200", "401", "200", True, True),
    "post_502": ("200", "502", "200", True, True),
    "post_504": ("200", "504", "200", True, True),
    "post_401_refresh_reset": ("200", "401", "reset", True, True),
    # the refresh after the 401 is refused, or fails at Google's token endpoint (retryable): both end the run
    # with a RefreshError, the printed form not saying which
    "post_401_refresh_refused": ("200", "401", "400", True, True),
    "post_401_refresh_unavailable": ("200", "401", "503", True, True),
    "post_connection_reset": ("200", "reset", "200", True, True),
    "post_connection_reset_rich": ("200", "reset", "200", False, True),
    "post_read_timeout": ("200", "timeout", "200", True, True),
    "get_connection_refused": ("refused", "-", "200", True, True),
    "get_dns_failure": ("dns", "-", "200", True, True),
    "post_tls_interrupted": ("200", "tls", "200", True, True),
    # the CLI's own refresh at start fails: Google not reached, or the credentials refused. It prints the
    # same sentence for both (colab_cli/auth.py:323-346).
    "start_refresh_reset": ("200", "200", "reset", True, False),
    "start_refresh_refused": ("200", "200", "400", True, False),
}

# case -> the body of the runtime's HTTP 429 answer to the WebSocket upgrade: a plain one, and the server's
# `already-active-session` error with its limit (colab_cli/commands/ssh.py _session_limit)
SSH_CASES: dict[str, str] = {
    "ssh_busy": "Too Many Requests",
    "ssh_session_limit": json.dumps({"error": "already-active-session", "limit": 1}),
}

# Runs in the child: patch the transport, then run the CLI's own entry point.
_CHILD = r"""
import datetime, http, json, socket, ssl, struct, sys, threading
import google.auth, google.oauth2.credentials, requests
from requests.adapters import HTTPAdapter
from urllib3.connectionpool import HTTPConnectionPool
from urllib3.exceptions import NameResolutionError

get_end, post_end, token_end, start_valid = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
TOKEN_URI = "https://oauth2.googleapis.com/token"
creds = google.oauth2.credentials.Credentials(
    token="recorded-token" if start_valid else None, refresh_token="recorded-refresh", token_uri=TOKEN_URI,
    client_id="recorded-client", client_secret="recorded-secret",
    expiry=datetime.datetime.now(datetime.UTC).replace(tzinfo=None) + datetime.timedelta(hours=1))
google.auth.default = lambda *a, **k: (creds, "recorded")
XSSI = ")]}'\n"
BODIES = {
    "GET": XSSI + json.dumps({"acc": "G4", "nbh": "recorded", "token": "recorded-xsrf", "variant": "GPU"}),
    "POST": XSSI + json.dumps({"accelerator": "G4", "endpoint": "gpu-g4-s-recorded", "variant": 1, "runtimeProxyInfo":
                              {"token": "recorded-proxy", "tokenExpiresInSeconds": 3600, "url": "https://recorded.example"}}),
    "TOKEN": json.dumps({"access_token": "recorded-new-token", "expires_in": 3600, "token_type": "Bearer"}),
}

def serve(behaviour):
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    if behaviour == "refused":
        port = listener.getsockname()[1]
        listener.close()  # nothing listens there any more
        return port
    listener.listen(8)
    def run():
        while True:
            conn, _ = listener.accept()
            conn.recv(65536)  # the request
            if behaviour == "reset":
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
                conn.close()
            # timeout: keep it open and silent
    threading.Thread(target=run, daemon=True).start()
    return listener.getsockname()[1]

_send = HTTPAdapter.send

def send(self, request, **kwargs):
    end = token_end if request.url.startswith(TOKEN_URI) else (get_end if request.method == "GET" else post_end)
    if end in ("reset", "timeout", "refused"):
        scheme_host = request.url.split("/", 3)[:3]
        request.url = request.url.replace("/".join(scheme_host), f"http://127.0.0.1:{serve(end)}", 1)
        return _send(self, request, **kwargs)
    if end in ("dns", "tls"):
        return _send(self, request, **kwargs)
    status = int(end)
    resp = requests.models.Response()
    resp.status_code, resp.reason = status, http.HTTPStatus(status).phrase
    resp.url, resp.request, resp.encoding = request.url, request, "utf-8"
    kind = "TOKEN" if request.url.startswith(TOKEN_URI) else request.method
    resp._content = BODIES[kind].encode() if status == 200 else b"{}"
    return resp

INJECTED = {
    "dns": lambda pool: NameResolutionError(pool.host, None, socket.gaierror(8, "nodename nor servname provided, or not known")),
    "tls": lambda pool: ssl.SSLEOFError(8, "EOF occurred in violation of protocol (_ssl.c:1006)"),
}
_make_request = HTTPConnectionPool._make_request

def make_request(self, conn, method, url, *args, **kwargs):
    end = get_end if method == "GET" else post_end
    if end in INJECTED:
        raise INJECTED[end](self)
    return _make_request(self, conn, method, url, *args, **kwargs)

HTTPAdapter.send = send
HTTPConnectionPool._make_request = make_request
sys.argv = ["colab", "--auth", "adc", "--config", sys.argv[5], "new", "-s", "cm-recorded", "--gpu", "G4"]
from colab_cli.cli import main
main()
"""


# Runs in the child for an SSH case: a local socket answers the upgrade with 429, then the CLI's own entry point.
_SSH_CHILD = r"""
import datetime, socket, sys, threading
import google.auth, google.oauth2.credentials

body, sessions_path = sys.argv[1].encode(), sys.argv[2]
creds = google.oauth2.credentials.Credentials(token="recorded-token")
google.auth.default = lambda *a, **k: (creds, "recorded")  # never needed: the session's token is still valid
listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
listener.bind(("127.0.0.1", 0))
listener.listen(8)

def run():
    while True:
        conn, _ = listener.accept()
        request = b""
        while b"\r\n\r\n" not in request:
            chunk = conn.recv(65536)
            if not chunk:
                break
            request += chunk
        conn.sendall(b"HTTP/1.1 429 Too Many Requests\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n"
                     b"Connection: close\r\n\r\n%s" % (len(body), body))
        conn.close()

threading.Thread(target=run, daemon=True).start()
from colab_cli import state
state.StateStore(sessions_path).add(state.SessionState(
    name="cm-recorded", token="recorded-proxy", url=f"http://127.0.0.1:{listener.getsockname()[1]}",
    endpoint="gpu-a100-s-recorded", accelerator="A100", variant="GPU",
    token_expires_at=datetime.datetime.now(datetime.UTC) + datetime.timedelta(hours=1)))
sys.argv = ["colab", "--auth", "adc", "--config", sessions_path, "ssh", "--proxy-mode", "-s", "cm-recorded"]
from colab_cli.cli import main
main()
"""


# Where a boxed traceback wraps a long path onto the next box line: " │", a line break, "│ ".
_BOX_WRAP = r"(?: *│\n│ ?)?"


def _sanitize(text: str) -> str:
    """Replace the installation's own paths, also where a boxed traceback wrapped them across its lines."""
    for prefix, name in (
        (sysconfig.get_paths()["purelib"], "<site-packages>"),
        (sysconfig.get_paths()["stdlib"], "<python>"),
        (str(PROJECT_ROOT), "<project>"),
    ):
        text = re.sub(_BOX_WRAP.join(re.escape(c) for c in prefix), name, text)
    return text


def split_recording(text: str) -> tuple[int, str]:
    """(exit code, combined stdout + stderr) of one recording (first line `exit=<code>`)."""
    head, _, output = text.partition("\n")
    return int(head.removeprefix("exit=")), output


def record(case: str, *, tmp_root: Path = PROJECT_ROOT / ".pp" / "tmp") -> str:
    get_end, post_end, token_end, plain, start_valid = CASES[case]
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": td,
            "COLAB_CLI_ASSIGN_RETRIES": "0",  # the CLI's own retries end the same way, minutes later
            "COLAB_CLI_REQUEST_TIMEOUT": "1",  # the CLI's own timeout setting (client.py:220-224)
            "NO_COLOR": "1",
        }
        if plain:
            env["TYPER_STANDARD_TRACEBACK"] = "1"
        proc = subprocess.run(
            [sys.executable, "-c", _CHILD, get_end, post_end, token_end, "1" if start_valid else "0", str(Path(td) / "sessions.json")],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=120, check=False,
        )
    return f"exit={proc.returncode}\n{_sanitize(proc.stdout)}"


def record_ssh(case: str, *, tmp_root: Path = PROJECT_ROOT / ".pp" / "tmp") -> str:
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_root) as td:
        ssh_dir = Path(td) / ".ssh"
        ssh_dir.mkdir()
        (ssh_dir / "id_ed25519.pub").write_text("ssh-ed25519 AAAArecorded recorded@example.test\n", encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "HOME": td, "NO_COLOR": "1"}
        proc = subprocess.run(
            [sys.executable, "-c", _SSH_CHILD, SSH_CASES[case], str(Path(td) / "sessions.json")],
            env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            timeout=120, check=False,
        )
    return f"exit={proc.returncode}\n{_sanitize(proc.stdout)}"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for case in SSH_CASES:
        text = record_ssh(case)
        (OUT_DIR / f"{case}.txt").write_text(text, encoding="utf-8")
        print(f"wrote tests/fixtures/colab_new/{case}.txt ({text.splitlines()[0]})")
    for case in CASES:
        text = record(case)
        (OUT_DIR / f"{case}.txt").write_text(text, encoding="utf-8")
        print(f"wrote tests/fixtures/colab_new/{case}.txt ({text.splitlines()[0]})")
    rich = (OUT_DIR / "post_connection_reset_rich.txt").read_text(encoding="utf-8")
    (OUT_DIR / f"{RICH_PREFIX_CASE}.txt").write_text(rich.replace("<site-packages>", DIGIT_PREFIX), encoding="utf-8")
    print(f"wrote tests/fixtures/colab_new/{RICH_PREFIX_CASE}.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
