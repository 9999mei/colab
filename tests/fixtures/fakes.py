"""Shared fake runners, clocks, test configs, and Unix-socket and TCP HTTP servers."""

from __future__ import annotations

import http.server
import socket
import socketserver
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from manager.colab_lib import CcuSnapshot
from manager.config import Config
from manager.proxy import TcpUpstream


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


def fresh_vm_answer(call: RecordedCall) -> CommandResult:
    """A fresh VM as the manager's guarded VM commands see it (manager/vm.py): the bootstrap's leftover step finds
    no agent directory, and once this deployment's directory is in place the idle-minutes write is done. Every
    other command gets the empty answer."""
    cmd = call.argv[-1] if call.argv else ""
    if "/content/colab-agent/idle-minutes" in cmd:
        return CommandResult(stdout='{"written": true}\n')
    if "/content/colab-agent/plan.json" in cmd and "/proc/locks" in cmd:  # vm.clear_other_deployment
        return CommandResult(stdout='{"result": "absent"}\n')
    return CommandResult()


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
        lsof_bin=fake_bin / "fake-lsof",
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


class _TcpThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


@dataclass
class TcpHttpTestServer:
    upstream: TcpUpstream
    server: _TcpThreadingHTTPServer
    thread: threading.Thread

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)


def start_tcp_http_server(handler_cls: type[http.server.BaseHTTPRequestHandler]) -> TcpHttpTestServer:
    """Start a threaded HTTP server on a free port of 127.0.0.1: a ComfyUI of this PC."""
    srv = _TcpThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    return TcpHttpTestServer(upstream=TcpUpstream("127.0.0.1", srv.server_address[1]), server=srv, thread=t)


SILENT_CEILING_S = 5.0


@dataclass
class SilentUnixServer:
    """A Unix socket server that accepts every request and does not answer it (a busy instance).

    After SILENT_CEILING_S it closes the connection still without an answer, so a client that has no
    bound fails instead of hanging the test.
    """

    server: UnixHttpTestServer
    release: threading.Event

    def close(self) -> None:
        self.release.set()
        self.server.close()


def start_silent_unix_server(sock_path: Path) -> SilentUnixServer:
    release = threading.Event()

    class _Silent(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a: Any) -> None:
            return

        def do_GET(self) -> None:
            release.wait(timeout=SILENT_CEILING_S)

        do_POST = do_GET

    return SilentUnixServer(server=start_unix_http_server(sock_path, _Silent), release=release)


class FakeColabAccount:
    """A Colab account standing in for colab_lib (ccu_info, list_assignments, unassign): balances in the order
    they are read (the last one repeats), the live assignments, and timings. Used by the paid-session unit
    tests and by the zero-unit run of the paid tests' steps (tests/real/test_real_paid_steps_cpu)."""

    def __init__(self, balances: list[float], *, rate: float = 6.0, assigned: bool = True) -> None:
        self.balances = list(balances)
        self.rate = rate
        self.rates: list[float] = []  # when set: the rates read from the second read on (the last repeats)
        self.count: int | None = None  # when set: the assignments count read from the second read on
        self.assigned = assigned
        self.live: list[Any] = []
        self.reads = 0
        self.read_delay = 0.0  # from the second read on (the first is the run's start)
        self.read_error: Exception | None = None  # from the second read on
        self.list_error: Exception | None = None  # from the second listing on
        self.unassign_works = True
        self.unassigned: list[str] = []
        self.list_times: list[float] = []
        self.late: tuple[float, Any] | None = None  # (from when, assignment): appears then, stays until unassigned
        self.hold: threading.Event | None = None  # reads after the first wait for this (up to 1 s)
        self.reading = threading.Event()  # set when a held read begins

    def ccu_info(self, _cred: Path) -> CcuSnapshot:
        self.reads += 1
        if self.reads > 1:
            if self.hold is not None:
                self.reading.set()
                self.hold.wait(1.0)
            time.sleep(self.read_delay)
            if self.read_error is not None:
                raise self.read_error
        balance = self.balances.pop(0) if len(self.balances) > 1 else self.balances[0]
        rate = 0.0
        if self.reads > 1 and self.assigned:
            rate = (self.rates.pop(0) if len(self.rates) > 1 else self.rates[0]) if self.rates else self.rate
        count = self.count if self.count is not None and self.reads > 1 else (1 if rate else 0)
        return CcuSnapshot(balance, rate, count, ("G4",), ())

    def list_assignments(self, _cred: Path) -> list[Any]:
        self.list_times.append(time.monotonic())
        if self.list_error is not None and len(self.list_times) > 1:
            raise self.list_error
        if self.late is not None and time.monotonic() >= self.late[0]:
            self.live.append(self.late[1])
            self.late = None
        return list(self.live)

    def unassign(self, _cred: Path, endpoint: str) -> None:
        self.unassigned.append(endpoint)
        if self.unassign_works:
            self.live = [a for a in self.live if a.endpoint != endpoint]
