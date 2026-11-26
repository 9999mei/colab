"""Pure-stdlib Unix-socket streaming HTTP reverse proxy (SSE & chunked passthrough).

Does NOT embed authentication or routing rules: callers pass `drop_headers` explicitly (N2).
"""

from __future__ import annotations

import http.client
import select
import socket
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

CHUNK_SIZE = 65536
DEFAULT_CONNECT_TIMEOUT_S = 10.0
MAX_WS_HEADER_BYTES = 65536
WS_SELECT_TIMEOUT_S = 60.0
WS_NON101_EOF_TIMEOUT_S = 2.0

_RESPONSE_HOP_BY_HOP: frozenset[str] = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)


class UpstreamUnreachableError(RuntimeError):
    """Raised when connecting to or reading initial headers from the Unix socket fails."""


class UpstreamProtocolError(UpstreamUnreachableError):
    """Raised when upstream returns malformed or oversized HTTP/WebSocket handshake headers."""


class UnixHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection speaking over a local AF_UNIX stream socket.

    `timeout` bounds the connect and every read, as http.client's own timeout does, so a check that asks
    for a bound gets it. Only a streaming forward passes stream=True: after the connect its reads have no
    bound, because an SSE stream or a long render may stay silent for minutes.
    """

    def __init__(self, sock_path: Path, timeout: float, *, stream: bool = False) -> None:
        super().__init__("localhost", timeout=timeout)
        self._sock_path = str(sock_path)
        self._stream = stream

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._sock_path)
        except OSError:
            sock.close()
            raise
        if self._stream:
            sock.settimeout(None)
        self.sock = sock


@dataclass(frozen=True)
class ProxyRequest:
    method: str
    target_path: str
    headers: Sequence[tuple[str, str]]
    body: bytes | None = None
    body_stream: Any = None
    content_length: int | None = None
    chunked_request: bool = False


def _stream_chunked_request(conn: http.client.HTTPConnection, rfile: Any) -> None:
    """Forward an incoming HTTP/1.1 chunked request body chunk-by-chunk without buffering."""
    while True:
        size_line = rfile.readline(65536)
        if not size_line:
            raise EOFError("unexpected EOF reading chunk size")
        size_str = size_line.split(b";", 1)[0].strip()
        chunk_len = int(size_str, 16)
        if chunk_len == 0:
            # Consume trailing headers until empty CRLF line.
            while True:
                trailer = rfile.readline(65536)
                if not trailer or trailer in (b"\r\n", b"\n"):
                    break
            conn.send(b"0\r\n\r\n")
            return
        remaining = chunk_len
        conn.send(f"{chunk_len:x}\r\n".encode("ascii"))
        while remaining > 0:
            piece = rfile.read(min(CHUNK_SIZE, remaining))
            if not piece:
                raise EOFError("unexpected EOF reading chunk payload")
            conn.send(piece)
            remaining -= len(piece)
        # Consume chunk-terminating CRLF.
        rfile.read(2)
        conn.send(b"\r\n")


def _stream_fixed_request(
    conn: http.client.HTTPConnection, rfile: Any, content_length: int
) -> None:
    remaining = content_length
    while remaining > 0:
        piece = rfile.read(min(CHUNK_SIZE, remaining))
        if not piece:
            raise EOFError("unexpected EOF reading request body")
        conn.send(piece)
        remaining -= len(piece)


def _send_upstream_request(
    conn: UnixHTTPConnection, req: ProxyRequest, drop_lower: frozenset[str]
) -> http.client.HTTPResponse:
    conn.putrequest(
        req.method,
        req.target_path,
        skip_host=True,
        skip_accept_encoding=True,
    )
    has_host = False
    for key, val in req.headers:
        low = key.lower()
        if low in drop_lower or low in ("content-length", "transfer-encoding"):
            continue
        if low == "host":
            has_host = True
        conn.putheader(key, val)
    if not has_host:
        conn.putheader("Host", "localhost")

    if req.body is not None:
        conn.putheader("Content-Length", str(len(req.body)))
        conn.endheaders(req.body)
    elif req.body_stream is not None and req.chunked_request:
        conn.putheader("Transfer-Encoding", "chunked")
        conn.endheaders()
        _stream_chunked_request(conn, req.body_stream)
    elif req.body_stream is not None and req.content_length is not None and req.content_length > 0:
        conn.putheader("Content-Length", str(req.content_length))
        conn.endheaders()
        _stream_fixed_request(conn, req.body_stream, req.content_length)
    else:
        if req.method.upper() in ("POST", "PUT", "PATCH"):
            conn.putheader("Content-Length", "0")
        conn.endheaders()

    return conn.getresponse()


def _abort_client(handler: BaseHTTPRequestHandler) -> None:
    handler.close_connection = True
    try:
        handler.connection.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass


def forward(
    sock_path: Path,
    req: ProxyRequest,
    handler: BaseHTTPRequestHandler,
    *,
    drop_headers: Iterable[str],
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_S,
) -> int:
    """Proxy one HTTP request to `sock_path` and stream the response back to `handler`.

    Returns upstream HTTP status code. Raises UpstreamUnreachableError if upstream cannot
    be reached before response headers are written to the client.
    """
    drop_lower = frozenset(h.lower() for h in drop_headers)
    conn = UnixHTTPConnection(sock_path, timeout=connect_timeout, stream=True)
    try:
        try:
            resp = _send_upstream_request(conn, req, drop_lower)
        except (OSError, http.client.HTTPException, EOFError) as exc:
            raise UpstreamUnreachableError(f"upstream unreachable ({sock_path}): {exc}") from exc

        status = resp.status
        content_length_hdr = resp.getheader("Content-Length")
        expected_len: int | None = None
        if content_length_hdr is not None:
            try:
                expected_len = int(content_length_hdr.strip())
            except ValueError:
                expected_len = None

        use_chunked = expected_len is None and req.method.upper() != "HEAD" and status not in (204, 304)

        handler.send_response(status, resp.reason)
        for key, val in resp.getheaders():
            low = key.lower()
            if low in _RESPONSE_HOP_BY_HOP:
                continue
            if low == "content-length" and use_chunked:
                continue
            handler.send_header(key, val)
        if use_chunked:
            handler.send_header("Transfer-Encoding", "chunked")
            handler.send_header("Connection", "close")
            handler.close_connection = True
        handler.end_headers()

        if req.method.upper() == "HEAD" or status in (204, 304):
            return status

        if not use_chunked:
            sent = 0
            try:
                while True:
                    chunk = resp.read1(CHUNK_SIZE)
                    if not chunk:
                        break
                    handler.wfile.write(chunk)
                    handler.wfile.flush()
                    sent += len(chunk)
            except (BrokenPipeError, ConnectionResetError, OSError):
                handler.close_connection = True
                return status
            except http.client.IncompleteRead:
                _abort_client(handler)
                return status
            if expected_len is not None and sent < expected_len:
                _abort_client(handler)
            return status

        # Streaming chunked response (SSE / unknown length): flush every read1 immediately.
        clean_eof = False
        try:
            while True:
                chunk = resp.read1(CHUNK_SIZE)
                if not chunk:
                    clean_eof = True
                    break
                frame = f"{len(chunk):x}\r\n".encode("ascii") + chunk + b"\r\n"
                try:
                    handler.wfile.write(frame)
                    handler.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    handler.close_connection = True
                    return status
        except (http.client.IncompleteRead, http.client.HTTPException, OSError):
            # Upstream dropped mid-stream: do NOT emit terminating `0\r\n\r\n`, cut client socket.
            _abort_client(handler)
            return status

        if clean_eof:
            try:
                handler.wfile.write(b"0\r\n\r\n")
                handler.wfile.flush()
            except OSError:
                handler.close_connection = True
        return status
    finally:
        conn.close()


def _parse_ws_response_head(head_bytes: bytes) -> tuple[int, int | None]:
    """Parse HTTP status code and optional Content-Length from raw HTTP/1.1 header block."""
    text = head_bytes.decode("iso-8859-1", errors="replace")
    lines = text.split("\r\n")
    if not lines or not lines[0].startswith("HTTP/"):
        raise UpstreamProtocolError(f"malformed upstream status line: {lines[0]!r}")
    parts = lines[0].split(" ", 2)
    if len(parts) < 2:
        raise UpstreamProtocolError(f"malformed upstream status line: {lines[0]!r}")
    try:
        status = int(parts[1])
    except ValueError as exc:
        raise UpstreamProtocolError(f"invalid upstream status code: {parts[1]!r}") from exc

    content_length: int | None = None
    for line in lines[1:]:
        if not line or ":" not in line:
            continue
        k, v = line.split(":", 1)
        if k.strip().lower() == "content-length":
            try:
                content_length = max(0, int(v.strip()))
            except ValueError:
                content_length = None
    return status, content_length


def _drain_client_rfile_nonblocking(handler: BaseHTTPRequestHandler, up_sock: socket.socket) -> None:
    """Drain any bytes already buffered in handler.rfile without blocking on server-first WS."""
    client_sock = handler.connection
    client_sock.setblocking(False)
    try:
        while True:
            try:
                buffered = handler.rfile.read1(CHUNK_SIZE)
            except BlockingIOError:
                break
            if not buffered:
                # SocketIO returns None when non-blocking has no data; EOF returns b"".
                break
            up_sock.sendall(buffered)
    finally:
        client_sock.setblocking(True)


def forward_websocket(
    sock_path: Path,
    req: ProxyRequest,
    handler: BaseHTTPRequestHandler,
    *,
    drop_headers: Iterable[str],
    connect_timeout: float = DEFAULT_CONNECT_TIMEOUT_S,
    select_timeout: float = WS_SELECT_TIMEOUT_S,
) -> int:
    """Raw-byte bidirectional WebSocket splice over AF_UNIX without frame parsing.

    Caller (gateway.py) is responsible for auth, route-kind checks, and passing WS drop_headers.
    """
    drop_lower = frozenset(h.lower() for h in drop_headers)
    up_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    up_sock.settimeout(connect_timeout)
    try:
        try:
            up_sock.connect(str(sock_path))
        except OSError as exc:
            raise UpstreamUnreachableError(f"upstream unreachable ({sock_path}): {exc}") from exc

        # 1. Send raw HTTP/1.1 WebSocket upgrade handshake.
        header_lines = [f"{req.method} {req.target_path} HTTP/1.1"]
        has_host = False
        for key, val in req.headers:
            low = key.lower()
            if low in drop_lower:
                continue
            if "\r" in key or "\n" in key or "\r" in val or "\n" in val:
                continue
            if low == "host":
                has_host = True
            header_lines.append(f"{key}: {val}")
        if not has_host:
            header_lines.append("Host: localhost")
        raw_req = ("\r\n".join(header_lines) + "\r\n\r\n").encode("iso-8859-1")
        try:
            up_sock.sendall(raw_req)
        except OSError as exc:
            raise UpstreamUnreachableError(f"failed sending WS handshake ({sock_path}): {exc}") from exc

        # 2. Read upstream HTTP response headers up to 64 KiB cap.
        buf = bytearray()
        sep_idx = -1
        try:
            while True:
                chunk = up_sock.recv(4096)
                if not chunk:
                    raise UpstreamProtocolError(
                        f"upstream closed before completing WS handshake ({sock_path})"
                    )
                buf.extend(chunk)
                sep_idx = buf.find(b"\r\n\r\n")
                if sep_idx != -1:
                    if sep_idx + 4 > MAX_WS_HEADER_BYTES:
                        raise UpstreamProtocolError(
                            f"upstream WS handshake headers exceeded {MAX_WS_HEADER_BYTES} bytes"
                        )
                    break
                if len(buf) > MAX_WS_HEADER_BYTES:
                    raise UpstreamProtocolError(
                        f"upstream WS handshake headers exceeded {MAX_WS_HEADER_BYTES} bytes"
                    )
        except UpstreamUnreachableError:
            raise
        except OSError as exc:
            raise UpstreamUnreachableError(f"failed reading WS handshake ({sock_path}): {exc}") from exc

        head_bytes = bytes(buf[: sep_idx + 4])
        trailing = bytes(buf[sep_idx + 4 :])
        status, content_length = _parse_ws_response_head(head_bytes)

        # 3. Write upstream response head verbatim; disable HTTP keep-alive reuse on handler.
        handler.close_connection = True
        client_sock = handler.connection
        try:
            client_sock.sendall(head_bytes)
        except OSError:
            return status

        # 4. Non-101 rejection: passthrough body safely without hanging on aiohttp keep-alive.
        if status != 101:
            try:
                if trailing:
                    client_sock.sendall(trailing)
                if content_length is not None:
                    remaining = max(0, content_length - len(trailing))
                    while remaining > 0:
                        part = up_sock.recv(min(CHUNK_SIZE, remaining))
                        if not part:
                            break
                        client_sock.sendall(part)
                        remaining -= len(part)
                else:
                    up_sock.settimeout(WS_NON101_EOF_TIMEOUT_S)
                    while True:
                        try:
                            part = up_sock.recv(CHUNK_SIZE)
                        except TimeoutError:
                            break
                        if not part:
                            break
                        client_sock.sendall(part)
            except OSError:
                pass
            return status

        # 5. 101 Switching Protocols: drain buffered client bytes non-blocking, flush trailing,
        #    then splice raw bytes bidirectionally until either peer closes.
        try:
            _drain_client_rfile_nonblocking(handler, up_sock)
            if trailing:
                client_sock.sendall(trailing)
            up_sock.settimeout(None)
            client_sock.settimeout(None)

            sockets = [client_sock, up_sock]
            while True:
                readable, _, _ = select.select(sockets, [], [], select_timeout)
                if not readable:
                    # Empty select timeout must keep idle WS alive (e.g. long 4K renders).
                    continue
                for src_sock in readable:
                    data = src_sock.recv(CHUNK_SIZE)
                    if not data:
                        return 101
                    dst_sock = up_sock if src_sock is client_sock else client_sock
                    dst_sock.sendall(data)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return 101
        finally:
            for s in (up_sock, client_sock):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass
    finally:
        try:
            up_sock.close()
        except OSError:
            pass
