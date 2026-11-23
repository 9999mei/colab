"""Pure-stdlib Unix-socket streaming HTTP reverse proxy (SSE & chunked passthrough).

Does NOT embed authentication or routing rules: callers pass `drop_headers` explicitly (N2).
"""

from __future__ import annotations

import http.client
import socket
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

CHUNK_SIZE = 65536
DEFAULT_CONNECT_TIMEOUT_S = 10.0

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


class UnixHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection speaking over a local AF_UNIX stream socket."""

    def __init__(self, sock_path: Path, timeout: float = DEFAULT_CONNECT_TIMEOUT_S) -> None:
        super().__init__("localhost", timeout=timeout)
        self._sock_path = str(sock_path)

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        try:
            sock.connect(self._sock_path)
        except OSError:
            sock.close()
            raise
        # After connect succeeds, disable read timeout so long SSE streams never time out.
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
    conn = UnixHTTPConnection(sock_path, timeout=connect_timeout)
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
