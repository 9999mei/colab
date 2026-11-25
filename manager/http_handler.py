"""The request handler base of every HTTP server here: the manager page, the gateway, and the native
ComfyUI interface's listeners (logic layer).

HTTP/1.1 keeps a connection open between requests. A browser or HTTP client that no longer needs one
resets it while the server waits for its next request line: that is how idle connections are closed,
not an error. A reset in the middle of a request is reported as any other error (socketserver's
handle_error).
"""

from __future__ import annotations

import http.server


class KeepAliveHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def handle_one_request(self) -> None:
        self.raw_requestline = b""
        try:
            super().handle_one_request()
        except ConnectionResetError:
            if self.raw_requestline:
                raise
            self.close_connection = True
