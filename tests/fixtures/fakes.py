"""Shared fake runners, clocks, test configs, and Unix-socket HTTP servers."""

from __future__ import annotations

import http.server
import socket
import socketserver
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from manager.config import Config


@dataclass(frozen=True)
class CommandResult:
    returncode: int = 0
    stdout: str = ""
    stderr: str = ""
    stdout_bytes: bytes | None = None


@dataclass(frozen=True)
class RecordedCall:
    argv: list[str]
    env: dict[str, str] | None = None
    cwd: str | None = None
    input_data: bytes | str | None = None
    timeout: float | None = None


class FakeRunner:
    """Controllable command runner recording all argv/env calls without spawning OS processes."""

    def __init__(self, handler: Callable[[RecordedCall], CommandResult] | None = None) -> None:
        self.calls: list[RecordedCall] = []
        self._queue: deque[CommandResult | Exception] = deque()
        self._handler = handler

    def enqueue(self, *items: CommandResult | Exception) -> None:
        self._queue.extend(items)

    def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        input_data: bytes | str | None = None,
        timeout: float | None = None,
    ) -> CommandResult:
        call = RecordedCall(
            argv=list(argv),
            env=dict(env) if env is not None else None,
            cwd=cwd,
            input_data=input_data,
            timeout=timeout,
        )
        self.calls.append(call)
        if self._queue:
            item = self._queue.popleft()
            if isinstance(item, Exception):
                raise item
            return item
        if self._handler is not None:
            return self._handler(call)
        return CommandResult()


class FakeClock:
    """Deterministic clock for testing timers/deadlines without sleeping."""

    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self._now = float(start)

    def now(self) -> float:
        return self._now

    def monotonic(self) -> float:
        return self._now

    def advance(self, seconds: float) -> float:
        self._now += seconds
        return self._now


def make_test_config(tmp_dir: Path, *, project_root: Path | None = None) -> Config:
    """Create a fully isolated Config whose paths all stay inside tmp_dir."""
    root = project_root or Path(__file__).resolve().parent.parent.parent
    fake_bin = tmp_dir / "bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    return Config(
        project_root=root,
        catalog_path=root / "models.json",
        config_dir=tmp_dir / "config",
        cache_dir=tmp_dir / "cache",
        colab_bin=fake_bin / "fake-colab",
        ssh_bin=fake_bin / "fake-ssh",
        ss_bin=fake_bin / "fake-ss",
        notify_bin=fake_bin / "fake-notify",
        manager_port=18766,
        gateway_port=18000,
    )


class _UnixThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    address_family = socket.AF_UNIX
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self) -> None:
        self.socket.bind(self.server_address)
        self.server_name = "unix"
        self.server_port = 0


@dataclass
class UnixHttpTestServer:
    sock_path: Path
    server: _UnixThreadingHTTPServer
    thread: threading.Thread
    received: list[dict[str, Any]] = field(default_factory=list)

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.sock_path.unlink(missing_ok=True)


def start_unix_http_server(
    sock_path: Path, handler_cls: type[http.server.BaseHTTPRequestHandler]
) -> UnixHttpTestServer:
    """Start a threaded HTTP server listening on a Unix domain socket."""
    sock_path.parent.mkdir(parents=True, exist_ok=True)
    sock_path.unlink(missing_ok=True)
    srv = _UnixThreadingHTTPServer(str(sock_path), handler_cls)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    return UnixHttpTestServer(sock_path=sock_path, server=srv, thread=t)
