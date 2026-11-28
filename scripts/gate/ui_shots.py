#!/usr/bin/env python3
"""Headless Chrome UI v2 screenshot sweep (5 tabs x all fixtures) + real ManagerServer live-wiring check.

Usage:
    python3 scripts/gate/ui_shots.py
"""

from __future__ import annotations

import base64
import hashlib
import http.server
import json
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.gate.colab_python import colab_python  # noqa: E402

FIXTURE_T0_MS = 1795420800000  # Matches scripts/gate/ui_fixtures.py:_T0 (2026-11-23T08:00:00Z)
DESKTOP_WIDTH = 1280
MOBILE_WIDTH = 375
# The live server's LAN address (a private one, so 局域网访问管理页 offers its URL); the fixtures use the same.
LAN_IP = "192.168.1.20"
# A host name the headless Chrome resolves to 127.0.0.1 (--host-resolver-rules): the page opened through it is not
# on a loopback address, as when it is opened from another device on the LAN.
LAN_PAGE_HOST = "manager-lan.test"
RISK_SENTENCE = "开启后，同一网络（包括已连接的 VPN）里的任何设备都能部署机器、读取 API 密钥、增删账号，无需口令；只在只有自己设备的网络里开启"
NO_ADDRESS_TEXT = "已开启，但本机目前没有 10.x / 172.16–31.x / 192.168.x 地址，局域网设备无法访问"



def page_tabs() -> tuple[str, ...]:
    """The tab order has one source, the page's own nav (manager/web/index.html `.nav-item[data-tab]`)."""
    html = (PROJECT_ROOT / "manager" / "web" / "index.html").read_text(encoding="utf-8")
    tabs = tuple(re.findall(r'<button[^>]*class="nav-item[^"]*"[^>]*data-tab="([a-z]+)"', html))
    if not tabs:
        raise RuntimeError("no .nav-item[data-tab] buttons found in manager/web/index.html")
    return tabs


ALL_TABS = page_tabs()

# macOS: Chrome must be started by its bundle executable. Reached through a renamed PATH symlink
# its helper processes cannot find their rendezvous service and die, and DevTools never answers.
MACOS_CHROME_BUNDLES = (
    "Google Chrome.app/Contents/MacOS/Google Chrome",
    "Chromium.app/Contents/MacOS/Chromium",
)
LINUX_CHROME_NAMES = ("google-chrome", "chromium", "chromium-browser")


def _ensure_venv_if_needed() -> None:
    try:
        import pydantic  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    venv_py = colab_python(PROJECT_ROOT)
    if Path(sys.executable) == venv_py:
        raise RuntimeError(f"pydantic not importable in the colab interpreter {venv_py}")
    os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])


def _find_chrome() -> str:
    if sys.platform == "darwin":
        roots = (Path("/Applications"), Path.home() / "Applications")
        candidates = [root / bundle for root in roots for bundle in MACOS_CHROME_BUNDLES]
        for exe in candidates:
            if exe.is_file():
                return str(exe)
        raise RuntimeError("Chrome/Chromium app bundle not found: " + ", ".join(str(c) for c in candidates))
    for name in LINUX_CHROME_NAMES:
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError(f"headless Chrome/Chromium not found on PATH (looked for {', '.join(LINUX_CHROME_NAMES)})")


# ---------- Minimal stdlib RFC 6455 client for local Chrome DevTools Protocol ----------


class _CdpClient:
    """Minimal synchronous CDP WebSocket client using Python stdlib only."""

    def __init__(self, ws_url: str, timeout: float = 15.0) -> None:
        parsed = urlsplit(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        path = parsed.path + (f"?{parsed.query}" if parsed.query else "")
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        self._buf = bytearray()
        self._next_id = 0
        self.console_errors: list[str] = []
        self.page_errors: list[str] = []
        self._handshake(host, port, path)

    def _handshake(self, host: str, port: int, path: str) -> None:
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self._sock.sendall(req)
        while b"\r\n\r\n" not in self._buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise RuntimeError("WebSocket handshake closed unexpectedly")
            self._buf.extend(chunk)
        sep = self._buf.index(b"\r\n\r\n")
        header_raw = bytes(self._buf[:sep]).decode("iso-8859-1")
        del self._buf[: sep + 4]
        if " 101 " not in header_raw.splitlines()[0]:
            raise RuntimeError(f"WebSocket handshake failed: {header_raw.splitlines()[0]}")
        expected = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if expected not in header_raw:
            raise RuntimeError("WebSocket handshake accept key mismatch")

    def _read_exact(self, n: int) -> bytes:
        while len(self._buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._buf)))
            if not chunk:
                raise RuntimeError("WebSocket closed while reading frame")
            self._buf.extend(chunk)
        out = bytes(self._buf[:n])
        del self._buf[:n]
        return out

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        mask = secrets.token_bytes(4)
        length = len(payload)
        header = bytearray([0x80 | opcode])
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        header.extend(mask)
        masked = bytes(b ^ mask[i & 3] for i, b in enumerate(payload))
        self._sock.sendall(bytes(header) + masked)

    def _recv_message(self) -> str:
        fragments: list[bytes] = []
        while True:
            b1, b2 = self._read_exact(2)
            fin = bool(b1 & 0x80)
            opcode = b1 & 0x0F
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                (length,) = struct.unpack("!H", self._read_exact(2))
            elif length == 127:
                (length,) = struct.unpack("!Q", self._read_exact(8))
            mask = self._read_exact(4) if masked else b""
            data = self._read_exact(length)
            if masked:
                data = bytes(b ^ mask[i & 3] for i, b in enumerate(data))
            if opcode == 0x9:  # Ping
                self._send_frame(0xA, data)
                continue
            if opcode == 0xA:  # Pong
                continue
            if opcode == 0x8:  # Close
                raise RuntimeError("WebSocket closed by Chrome")
            fragments.append(data)
            if fin:
                return b"".join(fragments).decode("utf-8")

    def _handle_event(self, msg: dict[str, Any]) -> None:
        method = msg.get("method")
        params = msg.get("params") or {}
        if method == "Runtime.consoleAPICalled" and params.get("type") == "error":
            args = params.get("args") or []
            parts = [str(a.get("value") or a.get("description") or a.get("type")) for a in args]
            self.console_errors.append(" ".join(parts))
        elif method == "Runtime.exceptionThrown":
            details = params.get("exceptionDetails") or {}
            exc = details.get("exception") or {}
            text = exc.get("description") or details.get("text") or "uncaught exception"
            self.page_errors.append(str(text))

    def reset_errors(self) -> None:
        self.console_errors.clear()
        self.page_errors.clear()

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        req_id = self._next_id
        self._send_frame(0x1, json.dumps({"id": req_id, "method": method, "params": params or {}}).encode("utf-8"))
        while True:
            msg = json.loads(self._recv_message())
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(f"CDP error in {method}: {msg['error']}")
                return msg.get("result") or {}
            self._handle_event(msg)

    def wait_event(self, target_method: str, timeout: float = 10.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError(f"Timed out waiting for CDP event {target_method}")
            self._sock.settimeout(rem)
            msg = json.loads(self._recv_message())
            self._handle_event(msg)
            if msg.get("method") == target_method:
                self._sock.settimeout(15.0)
                return msg.get("params") or {}

    def eval_js(self, expr: str, *, user_gesture: bool = False) -> Any:
        """user_gesture: evaluate as a user action (a link with target=_blank then opens its new tab)."""
        res = self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True, "userGesture": user_gesture},
        )
        if "exceptionDetails" in res:
            raise RuntimeError(f"JS exception: {res['exceptionDetails']}")
        return (res.get("result") or {}).get("value")

    def wait_until(self, predicate_js: str, *, timeout: float = 10.0, desc: str = "condition") -> Any:
        deadline = time.monotonic() + timeout
        while True:
            val = self.eval_js(predicate_js)
            if val:
                return val
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for {desc} "
                    f"(console_errors={self.console_errors}, page_errors={self.page_errors})"
                )
            time.sleep(0.05)

    def navigate_and_wait_ready(self, url: str, width: int) -> None:
        self.reset_errors()
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": 900, "deviceScaleFactor": 1, "mobile": width < 500},
        )
        self.call("Page.navigate", {"url": url})
        self.wait_event("Page.loadEventFired")
        self.eval_js("document.fonts.ready")
        self.wait_until(
            '!document.getElementById("app").hasAttribute("aria-busy")',
            timeout=10.0,
            desc=f"app ready on {url}",
        )

    def reload_and_wait_ready(self, width: int) -> None:
        self.reset_errors()
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": 900, "deviceScaleFactor": 1, "mobile": width < 500},
        )
        self.call("Page.reload", {"ignoreCache": True})
        self.wait_event("Page.loadEventFired")
        self.eval_js("document.fonts.ready")
        self.wait_until(
            '!document.getElementById("app").hasAttribute("aria-busy")',
            timeout=10.0,
            desc="app ready after reload",
        )

    def select_tab(self, tab: str) -> None:
        self.eval_js(f'document.getElementById("tab-btn-{tab}").click()')
        self.wait_until(
            f'!document.getElementById("{tab}").hidden && document.getElementById("tab-btn-{tab}").getAttribute("aria-selected") === "true"',
            desc=f"tab {tab} active",
        )

    def screenshot(self, out_path: Path, width: int) -> tuple[int, int]:
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": 900, "deviceScaleFactor": 1, "mobile": width < 500},
        )
        metrics = self.call("Page.getLayoutMetrics")
        full_h = max(400, int(metrics["cssContentSize"]["height"]) + 1)
        self.call(
            "Emulation.setDeviceMetricsOverride",
            {"width": width, "height": full_h, "deviceScaleFactor": 1, "mobile": width < 500},
        )
        shot = self.call("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": True})
        out_path.write_bytes(base64.b64decode(shot["data"]))
        return width, full_h

    def close(self) -> None:
        try:
            self._sock.close()
        except OSError:
            pass


# Chrome's singleton socket is <TMPDIR>/.org.chromium.Chromium.XXXXXX/SingletonSocket (.com.google.Chrome.XXXXXX for
# Chrome), and a Unix socket path holds at most 107 bytes on Linux, 103 on macOS.
SOCKET_PATH_MAX = 103 if sys.platform == "darwin" else 107
CHROME_SOCKET_TAIL = len("/.org.chromium.Chromium.XXXXXX/SingletonSocket")


def _fits_chrome_socket(tmp_dir: Path) -> bool:
    return len(os.fsencode(tmp_dir)) + CHROME_SOCKET_TAIL <= SOCKET_PATH_MAX


class _HeadlessChrome:
    """Single headless Chrome instance per session with its temp state inside `work_dir` (a work dir too deep for
    Chrome's socket gets a short temp dir of the system's instead, removed on exit)."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.prof_dir = work_dir / "chrome-prof"
        self.tmp_dir = work_dir / "chrome-tmp"
        self.stderr_log = work_dir.parent / "chrome-stderr.log"
        self.debug_port: int | None = None
        self.proc: subprocess.Popen[bytes] | None = None
        self.cdp: _CdpClient | None = None

    def __enter__(self) -> _CdpClient:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.prof_dir.mkdir(parents=True, exist_ok=True)
        if not _fits_chrome_socket(self.tmp_dir):
            self.tmp_dir = Path(tempfile.mkdtemp(prefix="chr-"))
            if not _fits_chrome_socket(self.tmp_dir):
                shutil.rmtree(self.tmp_dir)
                raise RuntimeError(
                    f"no temp dir short enough for Chrome's socket: {self.tmp_dir} + {CHROME_SOCKET_TAIL} bytes "
                    f"> {SOCKET_PATH_MAX} (set TMPDIR to a shorter directory)"
                )
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            return self._launch()
        except BaseException:
            if not self.tmp_dir.is_relative_to(self.work_dir):  # the short one outside the work dir: nothing else removes it
                shutil.rmtree(self.tmp_dir, ignore_errors=True)
            raise

    def _launch(self) -> _CdpClient:
        env = dict(os.environ)
        env["TMPDIR"] = str(self.tmp_dir)
        chrome_bin = _find_chrome()
        # Chrome's error output goes to a file: an undrained pipe can fill up and stall Chrome.
        with self.stderr_log.open("wb") as err_fp:
            self.proc = subprocess.Popen(
                [
                    chrome_bin,
                    "--headless=new",
                    "--no-sandbox",
                    "--disable-gpu",
                    "--disable-dev-shm-usage",
                    "--remote-debugging-port=0",
                    # a page address that is not this PC's loopback name, served by the same fixture server
                    f"--host-resolver-rules=MAP {LAN_PAGE_HOST} 127.0.0.1",
                    f"--user-data-dir={self.prof_dir}",
                    "about:blank",
                ],
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=err_fp,
            )
        self.debug_port = self._wait_debug_port()
        with urlopen(f"http://127.0.0.1:{self.debug_port}/json", timeout=5) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        page_target = next((t for t in targets if t.get("type") == "page"), targets[0])
        self.cdp = _CdpClient(page_target["webSocketDebuggerUrl"])
        self.cdp.call("Page.enable")
        self.cdp.call("Runtime.enable")
        return self.cdp

    def page_targets(self) -> list[dict[str, Any]]:
        """Every open tab ({id, url, webSocketDebuggerUrl, ...}); a second _CdpClient can attach to one."""
        with urlopen(f"http://127.0.0.1:{self.debug_port}/json/list", timeout=5) as resp:
            return [t for t in json.loads(resp.read().decode("utf-8")) if t.get("type") == "page"]

    def close_target(self, target_id: str) -> None:
        with urlopen(f"http://127.0.0.1:{self.debug_port}/json/close/{target_id}", timeout=5) as resp:
            resp.read()

    def _wait_debug_port(self) -> int:
        """Port Chrome writes to <profile>/DevToolsActivePort once DevTools listens."""
        active = self.prof_dir / "DevToolsActivePort"
        deadline = time.monotonic() + 15.0
        assert self.proc is not None
        while time.monotonic() < deadline:
            lines = active.read_text(encoding="utf-8").splitlines() if active.is_file() else []
            if len(lines) >= 2 and lines[0].strip().isdigit():
                return int(lines[0].strip())
            if self.proc.poll() is not None:
                break
            time.sleep(0.05)
        tail = self.stderr_log.read_text(encoding="utf-8", errors="replace")[-4000:]
        raise RuntimeError(f"Chrome failed to start DevTools (exit={self.proc.poll()}), stderr {self.stderr_log}:\n{tail}")

    def __exit__(self, *_exc: Any) -> None:
        if self.cdp is not None:
            self.cdp.close()
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        for folder in (self.work_dir, self.tmp_dir):  # the temp dir is inside the work dir unless it had to be short
            for _ in range(10):
                if not folder.exists():
                    break
                shutil.rmtree(folder, ignore_errors=True)
                if folder.exists():
                    time.sleep(0.05)


# ---------- Part A: Fixture server + 5-tab screenshot & layout verification ----------


class _FixtureServer:
    """Read-only fake API server serving the real page assets (manager.server.STATIC_FILES) + state fixtures."""

    def __init__(self, web_dir: Path, fixtures: dict[str, dict[str, Any]]) -> None:
        from scripts.gate.fixture_api import FixtureApi

        self.web_dir = web_dir
        self.fixtures = fixtures
        self.current_name = next(iter(fixtures))
        self.api = FixtureApi(PROJECT_ROOT, lambda: self.fixtures[self.current_name], self._select)
        self.state_requests = 0
        self.log_requests = 0
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _select(self, name: str) -> None:
        """The state the next /api/state answers with (a take-over's answer moves the page to the record it made)."""
        self.current_name = name

    def start(self) -> int:
        from manager.server import STATIC_FILES  # after _ensure_venv_if_needed (needs pydantic)

        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_a: Any) -> None:
                return

            def _send(self, status: int, ctype: str, body: bytes) -> None:
                self.send_response(status)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                p = urlsplit(self.path).path
                if parent.api.handles(p):
                    parent.api.respond(self)
                elif p in STATIC_FILES:
                    filename, ctype = STATIC_FILES[p]
                    asset = parent.web_dir / filename
                    if asset.is_file():
                        self._send(200, ctype, asset.read_bytes())
                    else:
                        self._send(404, "text/plain; charset=utf-8", f"missing {filename}".encode("utf-8"))
                elif p == "/api/state":
                    parent.state_requests += 1
                    data = parent.fixtures[parent.current_name]
                    self._send(200, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
                elif p.startswith("/api/machines/") and p.endswith("/log"):
                    parent.log_requests += 1
                    q = urlsplit(self.path).query
                    after = 0
                    for part in q.split("&"):
                        if part.startswith("after="):
                            after = int(part.split("=", 1)[1] or "0")
                    all_lines = [
                        {"seq": 1, "time": "08:00:01", "src": "local", "tag": "local", "text": "已连接机器并启动代理"},
                        {"seq": 2, "time": "08:00:05", "src": "agent", "tag": "agent", "text": "READY"},
                        {"seq": 3, "time": "08:00:09", "src": "engine", "tag": "engine", "text": "engine warmup ok"},
                        {"seq": 4, "time": "08:00:12", "src": "gateway", "tag": "gateway", "text": "route published"},
                    ]
                    lines = [ln for ln in all_lines if ln["seq"] > after]
                    payload = {"lines": lines, "next": 5, "truncated": False}
                    self._send(200, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8"))
                else:
                    self._send(404, "application/json; charset=utf-8", b'{"error":{"code":"not_found","message":"not found"}}')

            def do_PUT(self) -> None:
                parent.api.respond(self)

            def do_DELETE(self) -> None:
                parent.api.respond(self)

            def do_POST(self) -> None:
                if parent.api.handles(urlsplit(self.path).path):
                    parent.api.respond(self)
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8")) if raw else {}
                p = urlsplit(self.path).path
                if p == "/api/presets/check":
                    state = parent.fixtures[parent.current_name]
                    presets = state.get("presets") or []
                    src_id = body.get("source_preset_id")
                    matched = next((pr for pr in presets if src_id and pr.get("id") == src_id), None)
                    if matched is None:
                        matched = next((pr for pr in presets if pr.get("name") == body.get("name")), None)
                    fit = (matched or (presets[-1] if presets else {})).get("fit") or {
                        "ok": True,
                        "reasons": [],
                        "machines": [],
                    }
                    self._send(200, "application/json; charset=utf-8", json.dumps(fit, ensure_ascii=False).encode("utf-8"))
                else:
                    self._send(404, "application/json; charset=utf-8", b'{"error":{"code":"not_found","message":"not found"}}')

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()
        return int(self._httpd.server_address[1])

    def stop(self) -> None:
        self.api.close()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None


_DOM_HEALTH_JS = """(() => {
  const hiddenLeaks = [];
  for (const el of document.querySelectorAll("[hidden]")) {
    if (el.closest("template")) continue;
    const d = getComputedStyle(el).display;
    if (d !== "none") hiddenLeaks.push({ tag: el.tagName, slot: el.dataset.slot || "", display: d });
  }
  const overflowX = document.documentElement.scrollWidth - document.documentElement.clientWidth;
  const brokenAnchors = [];
  for (const a of document.querySelectorAll('#todo a[href^="#"]')) {
    if (a.hidden) continue;
    const id = a.getAttribute("href").slice(1);
    // Machine anchors (#m-*) may reside in the opposite active/history sub-tab and are verified via click navigation.
    if (id.startsWith("m-")) continue;
    if (!document.getElementById(id)) brokenAnchors.push(id);
  }
  const visibleViews = [...document.querySelectorAll("section.view")].filter((v) => !v.hidden).map((v) => v.dataset.view);
  const clippedTables = [];
  if (window.innerWidth >= 1200) {
    for (const w of document.querySelectorAll(".tbl-wrap")) {
      if (w.offsetParent === null) continue;
      const diff = w.scrollWidth - w.clientWidth;
      if (diff > 1) clippedTables.push({ view: w.closest("section.view")?.dataset.view || "", diff });
    }
  }
  return { hiddenLeaks, overflowX, brokenAnchors, visibleViews, clippedTables, innerWidth: window.innerWidth };
})()"""

# Positions are compared only while the nav shows its text layout: on wide screens the 生成 tab collapses it
# to an icon rail by design (index.html .shell.is-rail), and leaving 生成 must bring every item back unmoved.
_NAV_SHIFT_CHECK_JS = """(() => {
  const tabs = [...document.querySelectorAll(".nav-item[data-tab]")];
  const base = tabs.map((t) => t.getBoundingClientRect());
  const foot0 = document.querySelector(".nav-foot").getBoundingClientRect();
  const textNav = () => document.querySelector(".nav-text").getBoundingClientRect().width > 1;
  const shifts = [];
  for (let round = 0; round < 3; round++) {
    for (const tab of tabs) {
      tab.click();
      if (!textNav()) {
        // only 生成 may show the rail; any other tab must bring the text nav back
        if (tab.dataset.tab !== "generate") shifts.push({ ctrl: "nav-layout", target: tab.dataset.tab, layout: "rail" });
        continue;
      }
      tabs.forEach((t, idx) => {
        const r = t.getBoundingClientRect();
        if (Math.abs(r.left - base[idx].left) > 0.5 || Math.abs(r.top - base[idx].top) > 0.5 || Math.abs(r.width - base[idx].width) > 0.5) {
          shifts.push({ ctrl: "nav-tab", target: tab.dataset.tab, idx, dx: r.left - base[idx].left, dy: r.top - base[idx].top, dw: r.width - base[idx].width });
        }
      });
      const fr = document.querySelector(".nav-foot").getBoundingClientRect();
      if (Math.abs(fr.top - foot0.top) > 0.5 || Math.abs(fr.left - foot0.left) > 0.5) {
        shifts.push({ ctrl: "nav-foot", target: tab.dataset.tab, dx: fr.left - foot0.left, dy: fr.top - foot0.top });
      }
    }
  }
  tabs[0].click();
  return shifts;
})()"""

_SUB_SHIFT_CHECK_JS = """(() => {
  const seg = document.querySelector(".seg");
  if (!seg || seg.offsetParent === null) return [];
  const r0 = seg.getBoundingClientRect();
  const shifts = [];
  const bAct = document.querySelector('[data-slot="sub-btn-active"]');
  const bHis = document.querySelector('[data-slot="sub-btn-history"]');
  for (let i = 0; i < 3; i++) {
    bHis.click();
    const r1 = seg.getBoundingClientRect();
    if (Math.abs(r1.left - r0.left) > 0.5 || Math.abs(r1.top - r0.top) > 0.5 || Math.abs(r1.width - r0.width) > 0.5) {
      shifts.push({ ctrl: "seg-history", i, dx: r1.left - r0.left, dy: r1.top - r0.top, dw: r1.width - r0.width });
    }
    bAct.click();
    const r2 = seg.getBoundingClientRect();
    if (Math.abs(r2.left - r0.left) > 0.5 || Math.abs(r2.top - r0.top) > 0.5 || Math.abs(r2.width - r0.width) > 0.5) {
      shifts.push({ ctrl: "seg-active", i, dx: r2.left - r0.left, dy: r2.top - r0.top, dw: r2.width - r0.width });
    }
  }
  return shifts;
})()"""

_MODAL_SHIFT_CHECK_JS = """(() => {
  const shifts = [];
  const form = document.getElementById("deploy-modal-form");
  const idleRadios = [...form.querySelectorAll('input[name="dm-idle"]')];
  const foot0 = form.querySelector(".modal-foot").getBoundingClientRect();
  for (let i = 0; i < 3; i++) {
    idleRadios[0].click();
    idleRadios[2].click();
    const r = form.querySelector(".modal-foot").getBoundingClientRect();
    if (Math.abs(r.top - foot0.top) > 0.5 || Math.abs(r.left - foot0.left) > 0.5) {
      shifts.push({ ctrl: "dm-idle", i, dx: r.left - foot0.left, dy: r.top - foot0.top });
    }
  }
  return shifts;
})()"""


def _assert_health(label: str, health: dict[str, Any], console_errors: list[str], page_errors: list[str]) -> None:
    if console_errors:
        raise AssertionError(f"[{label}] console errors: {console_errors}")
    if page_errors:
        raise AssertionError(f"[{label}] uncaught page errors: {page_errors}")
    if health["hiddenLeaks"]:
        raise AssertionError(f"[{label}] [hidden] display leaks: {health['hiddenLeaks']}")
    if health["overflowX"] > 0:
        raise AssertionError(f"[{label}] horizontal overflow: {health['overflowX']}px")
    if health["brokenAnchors"]:
        raise AssertionError(f"[{label}] broken #todo anchors: {health['brokenAnchors']}")
    if len(health["visibleViews"]) != 1:
        raise AssertionError(f"[{label}] expected exactly 1 visible tab view, got {health['visibleViews']}")
    if health.get("clippedTables"):
        raise AssertionError(f"[{label}] desktop .tbl-wrap horizontal clipping: {health['clippedTables']}")


_PAGE_ACCESS_ROW_JS = """(() => {
  const row = document.querySelector('[data-slot="pa-row"]');
  const sl = (n) => row.querySelector(`[data-slot="${n}"]`);
  const shown = (el) => !el.hidden && el.offsetParent !== null;
  return {
    checked: sl("pa-switch").checked,
    disabled: sl("pa-switch").disabled,
    url: shown(sl("pa-url-line")) ? sl("pa-url").textContent : null,
    noAddr: shown(sl("pa-no-addr")) ? sl("pa-no-addr").textContent : null,
    error: shown(sl("pa-error")) ? sl("pa-error").textContent : null,
    text: row.textContent,
  };
})()"""


def _check_page_access_row(cdp: _CdpClient, label: str, *, checked: bool, url: str | None, no_addr: bool) -> dict[str, Any]:
    """The 局域网访问管理页 row on the 网关 page shows the manager's page_access, with the risk sentence always."""
    row = cdp.eval_js(_PAGE_ACCESS_ROW_JS)
    want = {"checked": checked, "disabled": False, "url": url, "noAddr": NO_ADDRESS_TEXT if no_addr else None}
    got = {k: row[k] for k in want}
    if got != want:
        raise AssertionError(f"[{label}] 局域网访问管理页 row shows {got}, expected {want}")
    if RISK_SENTENCE not in row["text"]:
        raise AssertionError(f"[{label}] 局域网访问管理页 row lacks the risk sentence")
    return row


# What the page says for each reason the allocation is waiting for (contract.AllocationWaitReason).
WAIT_REASON_TEXTS = {
    "no_capacity": "暂时没货",
    "network": "申请时网络出错",
    "server_error": "Colab 服务器暂时出错（502/504）",
}


def _check_wait_reason_texts(cdp: _CdpClient, label: str, reason: str) -> None:
    """The machine row and the drawer name the wait's reason, and only that one."""
    texts = cdp.eval_js(
        '({ row: document.querySelector(\'#m-p1-m1 [data-slot="mr-sub"]\').textContent,'
        ' drawer: document.querySelector(\'[data-slot="dr-alloc-text"]\').textContent })'
    )
    for where, text in texts.items():
        if WAIT_REASON_TEXTS[reason] not in text:
            raise AssertionError(f"[{label}] the {where} should say {WAIT_REASON_TEXTS[reason]!r} while waiting: {text!r}")
        others = [w for r, w in WAIT_REASON_TEXTS.items() if r != reason and w in text]
        if others:
            raise AssertionError(f"[{label}] the {where} names another wait reason {others}: {text!r}")


# What the page says for a machine being released: one stopped while still being requested (never started) is
# cancelling its request; one that ran is releasing its session (app.js isCancellingRequest).
RELEASING_TEXTS = {
    "cancelling": {
        "row": "正在取消申请…",
        "drawer": "正在取消申请：查看账号，如有本次申请已分配的机器则释放；同账号另一台机器正在申请时，需等它这次申请结束（最长约 17 分钟）。",
        "idle": "正在取消申请…",
    },
    "releasing": {
        "row": "正在断开转发并停止会话…",
        "drawer": "正在停止并释放：断开转发 → 停止 Colab 会话。",
        "idle": "正在释放会话",
    },
}


def _check_releasing_texts(cdp: _CdpClient, label: str, machine_id: str, kind: str) -> None:
    """The machine's row, its drawer's banner, and the drawer's idle line say `kind`'s texts, and nothing in the
    row or the drawer says one of the other kind's."""
    cdp.eval_js(f'document.querySelector(\'#m-{machine_id} [data-action="open-machine-log"]\').click()')
    cdp.wait_until(
        '!document.getElementById("log-drawer").hidden && document.querySelector(\'[data-slot="dr-alert-text"]\').textContent !== ""',
        desc=f"[{label}] drawer of {machine_id} opened",
    )
    texts = cdp.eval_js(
        f'({{ row: document.querySelector(\'#m-{machine_id} [data-slot="mr-sub"]\').textContent,'
        ' drawer: document.querySelector(\'[data-slot="dr-alert-text"]\').textContent,'
        ' idle: document.querySelector(\'[data-slot="dr-idle-note"]\').textContent,'
        f' rowAll: document.getElementById("m-{machine_id}").textContent,'
        ' drawerAll: document.getElementById("log-drawer").textContent })'
    )
    want = RELEASING_TEXTS[kind]
    got = {where: texts[where] for where in want}
    if got != want:
        raise AssertionError(f"[{label}] {machine_id} should say {want}, says {got}")
    other = next(texts_ for k, texts_ in RELEASING_TEXTS.items() if k != kind)
    for where in ("rowAll", "drawerAll"):
        wrong = [s for s in other.values() if s in texts[where]]
        if wrong:
            raise AssertionError(f"[{label}] {machine_id}'s {where[:-3]} says {wrong}, a text of the other kind")


def _capture_shot(
    cdp: _CdpClient,
    out_dir: Path,
    name: str,
    width: int,
    records: list[dict[str, Any]],
) -> None:
    health = cdp.eval_js(_DOM_HEALTH_JS)
    if health["innerWidth"] != width:
        raise AssertionError(f"[{name}] layout viewport is {health['innerWidth']} px, expected a true {width} px")
    shot_path = out_dir / f"shot-{name}.png"
    w, h = cdp.screenshot(shot_path, width)
    _assert_health(name, health, cdp.console_errors, cdp.page_errors)
    records.append({"name": name, "path": str(shot_path), "size": f"{w}x{h}"})


def _check_ended_failure(cdp: _CdpClient, srv: _FixtureServer, base: str, shot: Callable[[str, int], None], width: int) -> None:
    """An ended machine shows its failure message in its history row (the stored-plan failure)."""
    srv.current_name = "ended"
    machine = next(m for m in srv.fixtures["ended"]["machines"] if m["phase"] == "ended" and m.get("failure"))
    cdp.navigate_and_wait_ready(f"{base}/?fixture=ended&width={width}#tab=running", width)
    cdp.eval_js('document.querySelector(\'[data-slot="sub-btn-history"]\').click()')
    text = cdp.wait_until(
        f'(() => {{ const e = document.querySelector("#m-{machine["id"]} [data-slot=\\"mr-err\\"]"); return e && !e.hidden ? e.textContent : null; }})()',
        desc=f"[ended] failure message of {machine['id']}",
    )
    if text != machine["failure"]["message"]:
        raise AssertionError(f"[ended] row {machine['id']} should show {machine['failure']['message']!r}, shows {text!r}")
    shot("ended-failure", width)


def run_fixture_shots(cdp: _CdpClient, out_dir: Path, chrome: _HeadlessChrome) -> list[dict[str, Any]]:
    fixtures_dir = PROJECT_ROOT / "tests" / "fixtures" / "states"
    fixture_files = sorted(fixtures_dir.glob("*.json"))
    if not fixture_files:
        raise RuntimeError(f"no fixture JSON files found under {fixtures_dir}")

    fixtures = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in fixture_files}
    srv = _FixtureServer(PROJECT_ROOT / "manager" / "web", fixtures)
    port = srv.start()
    base = f"http://127.0.0.1:{port}"
    records: list[dict[str, Any]] = []

    clock_script = cdp.call(
        "Page.addScriptToEvaluateOnNewDocument",
        {"source": f"window.__nowMs = {FIXTURE_T0_MS}; Date.now = () => window.__nowMs;"},
    )
    script_id = clock_script["identifier"]

    try:
        for name in sorted(fixtures):
            srv.current_name = name
            cdp.navigate_and_wait_ready(f"{base}/?fixture={name}#tab=running", DESKTOP_WIDTH)
            _capture_shot(cdp, out_dir, name, DESKTOP_WIDTH, records)

            if name == "empty":
                onboard_vis = cdp.eval_js('!document.querySelector(\'[data-slot="onboarding-card"]\').hidden')
                if not onboard_vis:
                    raise AssertionError("[empty] onboarding 3-step guide should be visible")
                if not cdp.eval_js('document.querySelector(\'[data-slot="btn-open-deploy"]\').disabled'):
                    raise AssertionError("[empty] + 部署设备 must be disabled with 0 accounts")

            elif name in ("alloc", "alloc_network"):
                reason = fixtures[name]["machines"][0]["allocating"]["wait_reason"]
                cdp.eval_js('document.querySelector(\'#m-p1-m1 [data-action="open-machine-log"]\').click()')
                cdp.wait_until(
                    '!document.getElementById("log-drawer").hidden && document.querySelector(\'[data-slot="dr-log-pre"]\').textContent.includes("已连接机器并启动代理")',
                    desc=f"[{name}] right drawer opened and fetched log",
                )
                _check_wait_reason_texts(cdp, name, reason)
                _capture_shot(cdp, out_dir, f"{name}-drawer", DESKTOP_WIDTH, records)

            elif name in ("alloc_stopped", "alloc_stopped_unconfirmed"):
                _check_releasing_texts(cdp, name, "p1-m1", "cancelling")
                _capture_shot(cdp, out_dir, f"{name}-drawer", DESKTOP_WIDTH, records)

            elif name == "deploy":
                cdp.eval_js('document.querySelector(\'#m-p1-m1 [data-action="open-machine-log"]\').click()')
                cdp.wait_until(
                    '!document.getElementById("log-drawer").hidden && document.querySelector(\'[data-slot="dr-log-pre"]\').textContent.includes("engine warmup ok")',
                    desc="[deploy] drawer populated with multi-source logs",
                )
                # Source filter must filter purely client-side with zero extra /log requests.
                log_reqs_before = srv.log_requests
                cdp.eval_js('document.querySelector(\'#log-drawer [data-action="filter-log"][data-src="engine"]\').click()')
                eng_txt = cdp.eval_js('document.querySelector(\'[data-slot="dr-log-pre"]\').textContent')
                if "engine warmup ok" not in eng_txt or "已连接机器并启动代理" in eng_txt:
                    raise AssertionError(f"[deploy] engine source filter broken: {eng_txt!r}")
                if srv.log_requests != log_reqs_before:
                    raise AssertionError("[deploy] log source filter should not issue extra /log HTTP requests")
                cdp.eval_js('document.querySelector(\'#log-drawer [data-action="filter-log"][data-src="all"]\').click()')
                dep_idle_note = cdp.eval_js('document.querySelector(\'[data-slot="dr-idle-note"]\').textContent')
                if "正在释放" in dep_idle_note or "部署完成后启用空闲自动释放" not in dep_idle_note:
                    raise AssertionError(f"[deploy] drawer idle note wrong for deploying phase: {dep_idle_note!r}")
                _capture_shot(cdp, out_dir, "deploy-drawer", DESKTOP_WIDTH, records)

            elif name == "failed":
                counts = cdp.eval_js(
                    '({ active: document.querySelector(\'[data-slot="cnt-active"]\').textContent, history: document.querySelector(\'[data-slot="cnt-history"]\').textContent })'
                )
                if counts != {"active": "2", "history": "1"}:
                    raise AssertionError(f"[failed] expected active=2 history=1, got {counts}")
                # Click #todo anchor pointing to terminal alloc_failed machine p2-m1 -> auto-switches to history + opens drawer.
                cdp.eval_js('document.querySelector(\'#todo a[href="#m-p2-m1"]\').click()')
                cdp.wait_until(
                    'document.querySelector(\'[data-slot="sub-btn-history"]\').classList.contains("is-active") && Boolean(document.getElementById("m-p2-m1")) && !document.getElementById("log-drawer").hidden && document.getElementById("log-drawer").dataset.machineId === "p2-m1"',
                    desc="[failed] #todo jump switched to history and opened drawer for p2-m1",
                )
                _capture_shot(cdp, out_dir, "failed-history-drawer", DESKTOP_WIDTH, records)

            elif name == "run":
                tab_ids = cdp.eval_js('[...document.querySelectorAll(".nav-item[data-tab]")].map((b) => b.dataset.tab)')
                if tuple(tab_ids) != ALL_TABS:
                    raise AssertionError(f"[run] rendered tabs {tab_ids} differ from the page's nav {ALL_TABS}")
                run_txt = cdp.eval_js('document.getElementById("running").textContent')
                for expected in ("日常对话", "生图测试（临时微调）", "剩 13.6/96G", "18% · 12核", "26.5% · 12核"):
                    if expected not in run_txt:
                        raise AssertionError(f"[run] missing expected UI v2 table text {expected!r}")

                nav_shifts = cdp.eval_js(_NAV_SHIFT_CHECK_JS)
                if nav_shifts:
                    raise AssertionError(f"[run] desktop nav tab-switch shifts: {nav_shifts}")
                sub_shifts = cdp.eval_js(_SUB_SHIFT_CHECK_JS)
                if sub_shifts:
                    raise AssertionError(f"[run] active/history segmented switch shifts: {sub_shifts}")

                # Open right drawer on p1-m1 -> verify 2s poll stability preserves drawer & tab.
                cdp.eval_js('document.querySelector("#m-p1-m1").click()')
                cdp.wait_until(
                    '!document.getElementById("log-drawer").hidden && document.querySelector(\'[data-slot="dr-log-pre"]\').textContent.includes("已连接机器并启动代理")',
                    desc="[run] drawer opened on row click",
                )
                _capture_shot(cdp, out_dir, "run-drawer", DESKTOP_WIDTH, records)
                req_before = srv.state_requests
                deadline = time.monotonic() + 5.0
                while srv.state_requests <= req_before:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for 2s /api/state poll on running tab")
                    time.sleep(0.05)
                cdp.wait_until("true", desc="flush frame after poll")
                if document_check := cdp.eval_js(
                    'document.getElementById("running").hidden || document.getElementById("log-drawer").hidden || document.getElementById("log-drawer").dataset.machineId !== "p1-m1"'
                ):
                    raise AssertionError(f"[run] 2s poll disrupted running tab or open drawer: {document_check}")
                cdp.eval_js('document.querySelector(\'[data-action="close-drawer"]\').click()')

                for tab in ALL_TABS[1:]:
                    cdp.select_tab(tab)
                    _capture_shot(cdp, out_dir, f"run-{tab}", DESKTOP_WIDTH, records)

                # 局域网访问管理页 off; a switch the manager cannot save is redrawn from the manager, not the click.
                cdp.select_tab("gateway")
                _check_page_access_row(cdp, "run-gateway", checked=False, url=None, no_addr=False)
                cdp.eval_js('document.querySelector(\'[data-slot="pa-switch"]\').click()')
                cdp.wait_until(
                    '(() => { const e = document.querySelector(\'[data-slot="pa-error"]\'); return !e.hidden && e.textContent.includes("设置未能保存，当前生效：关闭"); })()',
                    desc="[run-gateway] failed save reported",
                )
                cdp.wait_until(
                    '!document.querySelector(\'[data-slot="pa-switch"]\').disabled',
                    desc="[run-gateway] switch usable again after the failed save",
                )
                row = cdp.eval_js(_PAGE_ACCESS_ROW_JS)
                if row["checked"] or row["url"] is not None:
                    raise AssertionError(f"[run-gateway] switch kept the click after a failed save: {row}")
                _capture_shot(cdp, out_dir, "run-gateway-save-failed", DESKTOP_WIDTH, records)

                # Legacy hash compatibility (NB-2): #tab=deploy & #tab=overview -> running; #tab=presets -> presets.
                for legacy_hash, expect_tab in (("#tab=deploy", "running"), ("#tab=overview", "running"), ("#tab=presets", "presets")):
                    cdp.navigate_and_wait_ready(f"{base}/?fixture=run&legacy={legacy_hash[5:]}{legacy_hash}", DESKTOP_WIDTH)
                    ok = cdp.eval_js(f'!document.getElementById({json.dumps(expect_tab)}).hidden && location.hash === "#tab={expect_tab}"')
                    if not ok:
                        raise AssertionError(f"[run] legacy hash {legacy_hash} did not map cleanly to #tab={expect_tab}")

                # Mobile 375px check: zero overflow + zero nav shift.
                cdp.navigate_and_wait_ready(f"{base}/?fixture=run&mobile=1#tab=running", MOBILE_WIDTH)
                mob_nav_shifts = cdp.eval_js(_NAV_SHIFT_CHECK_JS)
                if mob_nav_shifts:
                    raise AssertionError(f"[run-mobile] mobile nav shifts: {mob_nav_shifts}")
                _capture_shot(cdp, out_dir, "run-mobile", MOBILE_WIDTH, records)
                cdp.select_tab("accounts")
                _capture_shot(cdp, out_dir, "run-mobile-accounts", MOBILE_WIDTH, records)

            elif name == "lan_on":
                cdp.select_tab("gateway")
                _check_page_access_row(cdp, "lan_on-gateway", checked=True, url=f"http://{LAN_IP}:8766", no_addr=False)
                _capture_shot(cdp, out_dir, "lan_on-gateway", DESKTOP_WIDTH, records)
                cdp.navigate_and_wait_ready(f"{base}/?fixture=lan_on&mobile=1#tab=gateway", MOBILE_WIDTH)
                _check_page_access_row(cdp, "lan_on-gateway-mobile", checked=True, url=f"http://{LAN_IP}:8766", no_addr=False)
                _capture_shot(cdp, out_dir, "lan_on-gateway-mobile", MOBILE_WIDTH, records)

            elif name == "lan_on_noaddr":
                cdp.select_tab("gateway")
                _check_page_access_row(cdp, "lan_on_noaddr-gateway", checked=True, url=None, no_addr=True)
                _capture_shot(cdp, out_dir, "lan_on_noaddr-gateway", DESKTOP_WIDTH, records)

            elif name == "refuse":
                cdp.select_tab("presets")
                presets_txt = cdp.eval_js('document.getElementById("presets").textContent')
                if "超限演示" not in presets_txt or "放不下" not in presets_txt:
                    raise AssertionError("[refuse] presets table missing refused preset badge")
                _capture_shot(cdp, out_dir, "refuse-presets", DESKTOP_WIDTH, records)

                cdp.eval_js(
                    """(() => {
                      const rows = [...document.querySelectorAll('#presets-table tbody tr.preset-row')];
                      const target = rows.find((r) => r.textContent.includes('超限演示')) || rows[rows.length - 1];
                      target.querySelector('[data-action="deploy-preset"]').click();
                    })()"""
                )
                cdp.wait_until(
                    '!document.getElementById("deploy-modal").hidden && document.querySelectorAll("#deploy-modal .verdict-no").length > 0 && document.querySelector(\'[data-slot="dm-submit"]\').disabled',
                    desc="[refuse] deploy modal shows backend refusal and disables submit",
                )
                shifts = cdp.eval_js(_MODAL_SHIFT_CHECK_JS)
                if shifts:
                    raise AssertionError(f"[refuse] deploy modal layout shifts: {shifts}")
                _capture_shot(cdp, out_dir, "refuse-modal", DESKTOP_WIDTH, records)

            elif name == "low":
                _check_releasing_texts(cdp, name, "p2-m1", "releasing")
                cdp.select_tab("accounts")
                _capture_shot(cdp, out_dir, "low-accounts", DESKTOP_WIDTH, records)

            elif name == "auth":
                cdp.select_tab("accounts")
                _capture_shot(cdp, out_dir, "auth-accounts", DESKTOP_WIDTH, records)

            elif name == "catalog":
                cdp.select_tab("catalog")
                _capture_shot(cdp, out_dir, "catalog-tab", DESKTOP_WIDTH, records)

            elif name == "image_deploy":
                cdp.eval_js('document.querySelector(\'#m-p-img-m1 [data-action="open-machine-log"]\').click()')
                cdp.wait_until(
                    '!document.getElementById("log-drawer").hidden && document.querySelector(\'[data-slot="dr-steps"]\').textContent.includes("转换中 168/297 张量")',
                    desc="[image_deploy] ComfyUI steps in right drawer",
                )
                steps_txt = cdp.eval_js('document.querySelector(\'[data-slot="dr-steps"]\').textContent')
                for expected in ("安装 ComfyUI", "下载", "转换", "启动", "冒烟测试", "转换中 168/297 张量"):
                    if expected not in steps_txt:
                        raise AssertionError(f"[image_deploy] missing ComfyUI step {expected!r}")
                tbl_clip = cdp.eval_js('(() => { const w = document.querySelector("#running .tbl-wrap"); return w ? w.scrollWidth - w.clientWidth : 0; })()')
                if tbl_clip > 1:
                    raise AssertionError(f"[image_deploy] running table clipped by {tbl_clip}px when drawer is open")
                _capture_shot(cdp, out_dir, "image_deploy-drawer", DESKTOP_WIDTH, records)

            elif name == "image_run":
                act_txt = cdp.eval_js('document.getElementById("running").textContent')
                for expected in ("计算后端 cuda", "已出图 4 张", "24.5% · 12核", "MiniMax H3 视频", "已出视频 2 条"):
                    if expected not in act_txt:
                        raise AssertionError(f"[image_run] active table missing {expected!r}")
                vid_row_txt = cdp.eval_js('document.getElementById("m-p-vid-m1")?.textContent || ""')
                if "已出视频 2 条" not in vid_row_txt or "已出图 2 张" in vid_row_txt:
                    raise AssertionError(f"[image_run] video row media label wrong: {vid_row_txt!r}")
                cdp.eval_js('document.querySelector(\'#m-p-vid-m1 [data-action="open-machine-log"]\').click()')
                cdp.wait_until(
                    '!document.getElementById("log-drawer").hidden && document.getElementById("log-drawer").dataset.machineId === "p-vid-m1"',
                    desc="[image_run] video drawer opened for p-vid-m1",
                )
                vid_drawer_txt = cdp.eval_js('document.getElementById("log-drawer").textContent')
                if "已出视频 2 条" not in vid_drawer_txt or "已出图 2 张" in vid_drawer_txt:
                    raise AssertionError(f"[image_run] video drawer media label wrong: {vid_drawer_txt!r}")
                cdp.eval_js('document.querySelector(\'[data-action="close-drawer"]\').click()')
                cdp.wait_until('document.getElementById("log-drawer").hidden', desc="[image_run] video drawer closed")
                cdp.eval_js('document.querySelector(\'[data-slot="sub-btn-history"]\').click()')
                cdp.wait_until('Boolean(document.getElementById("m-p-img-m2"))', desc="[image_run] history row rendered")
                hist_txt = cdp.eval_js('document.getElementById("running").textContent')
                for expected in ("计算后端 triton（慢路径）", "已出图 1 张", "未在服务超时自动释放"):
                    if expected not in hist_txt:
                        raise AssertionError(f"[image_run] history table missing {expected!r}")
                non_cuda_warn = cdp.eval_js(
                    'document.querySelector(\'#m-p-img-m2 [data-slot="mrm-backend"]\').classList.contains("tag-warn")'
                )
                if not non_cuda_warn:
                    raise AssertionError("[image_run] non-cuda compute_backend must carry tag-warn")
                _capture_shot(cdp, out_dir, "image_run-history", DESKTOP_WIDTH, records)

                cdp.select_tab("gateway")
                img_test_ready = cdp.eval_js(
                    '(() => { const b = document.querySelector(\'tr[data-served-name="qwen-image-2.1"] [data-action="test-route"]\'); return Boolean(b) && !b.hidden && !b.disabled; })()'
                )
                if not img_test_ready:
                    raise AssertionError("[image_run-gateway] /image route must show enabled 测试 button")
                vid_test_ready = cdp.eval_js(
                    '(() => { const b = document.querySelector(\'tr[data-served-name="minimax-h3"] [data-action="test-route"]\'); return Boolean(b) && !b.hidden && !b.disabled; })()'
                )
                if not vid_test_ready:
                    raise AssertionError("[image_run-gateway] /video route must show enabled 测试 button")
                gw_txt = cdp.eval_js('document.getElementById("gateway").textContent')
                for expected in ("/image/<模型名>/ws", "/video/<模型名>/*", "/video/<模型名>/ws"):
                    if expected not in gw_txt:
                        raise AssertionError(f"[image_run-gateway] missing API-client-only note {expected!r}")
                comfy_links = cdp.eval_js('[...document.querySelectorAll("#gateway a[href]")].filter((a) => !a.hidden).map((a) => a.href)')
                if comfy_links:
                    raise AssertionError(f"[image_run-gateway] Decision #12 forbids browser ComfyUI links: {comfy_links}")
                _capture_shot(cdp, out_dir, "image_run-gateway", DESKTOP_WIDTH, records)

                cdp.select_tab("catalog")
                cat_txt = cdp.eval_js('document.getElementById("catalog").textContent')
                for expected in (
                    "图像 · /image",
                    "Qwen-Image 2.1 无审查完整版",
                    "ComfyUI",
                    "qwen-image-2.1",
                    "视频 · /video",
                    "MiniMax H3 视频",
                    "minimax-h3",
                ):
                    if expected not in cat_txt:
                        raise AssertionError(f"[image_run-catalog] missing {expected!r}")
                _capture_shot(cdp, out_dir, "image_run-catalog", DESKTOP_WIDTH, records)

                cdp.navigate_and_wait_ready(f"{base}/?fixture=image_run&mobile=1#tab=running", MOBILE_WIDTH)
                if mob_shifts := cdp.eval_js(_NAV_SHIFT_CHECK_JS):
                    raise AssertionError(f"[image_run-mobile] mobile nav shifts: {mob_shifts}")
                _capture_shot(cdp, out_dir, "image_run-mobile", MOBILE_WIDTH, records)

            elif name == "ended":
                cdp.eval_js('document.querySelector(\'[data-slot="sub-btn-history"]\').click()')
                cdp.wait_until(
                    'Boolean(document.getElementById("m-p1-m1")) && Boolean(document.getElementById("m-adhoc-m1-nodata"))',
                    desc="[ended] both history rows rendered",
                )
                # NB-1: Both ended rows (including data_at=null with ended_at set) must freeze duration across advancing clock + 2s poll.
                dur_before = cdp.eval_js(
                    """({
                      m1: document.querySelector('#m-p1-m1 [data-slot="mr-sub"]').textContent,
                      m2: document.querySelector('#m-adhoc-m1-nodata [data-slot="mr-sub"]').textContent,
                    })"""
                )
                if "1 小时 41 分" not in dur_before["m1"] or "5 分 0 秒" not in dur_before["m2"]:
                    raise AssertionError(f"[ended] unexpected initial frozen durations: {dur_before}")
                _capture_shot(cdp, out_dir, "ended-history", DESKTOP_WIDTH, records)

                req_before = srv.state_requests
                cdp.eval_js(f"window.__nowMs = {FIXTURE_T0_MS + 600_000};")
                deadline = time.monotonic() + 5.0
                while srv.state_requests <= req_before:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for 2s /api/state poll in ended NB-1 check")
                    time.sleep(0.05)
                cdp.wait_until("true", desc="flush frame")
                dur_after = cdp.eval_js(
                    """({
                      m1: document.querySelector('#m-p1-m1 [data-slot="mr-sub"]').textContent,
                      m2: document.querySelector('#m-adhoc-m1-nodata [data-slot="mr-sub"]').textContent,
                    })"""
                )
                if dur_after != dur_before:
                    raise AssertionError(f"[ended] NB-1 regression: duration ticked {dur_before} -> {dur_after}")

        from scripts.gate import ui_shots_catalog, ui_shots_generate, ui_shots_multi, ui_shots_switch, ui_shots_takeover

        def shot(name: str, width: int) -> None:
            _capture_shot(cdp, out_dir, f"{name}-{width}", width, records)

        widths = (DESKTOP_WIDTH, MOBILE_WIDTH)
        ui_shots_generate.run(cdp, srv, chrome, base, shot, widths)
        ui_shots_catalog.run(cdp, srv, base, shot, widths)
        ui_shots_takeover.run(cdp, srv, base, shot, widths)
        ui_shots_switch.run(cdp, srv, base, shot, widths)
        ui_shots_multi.run(cdp, srv, base, shot, widths)
        for width in widths:
            _check_ended_failure(cdp, srv, base, shot, width)
    finally:
        cdp.call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": script_id})
        srv.stop()

    return records


# ---------- Part B: Real ManagerServer live-wiring verification ----------


def run_live_manager_wiring_check(cdp: _CdpClient, work_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Boot a real isolated ManagerServer + ManagerApp and exercise live DOM <-> API wiring."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from manager.accounts import AccountManager
    from manager.allocation import AllocationResult
    from manager.app import ManagerApp
    from manager.catalog import CatalogStore
    from manager.colab_lib import CcuSnapshot, ServerAssignment
    from manager.config import Config
    from manager.contract import ImageTestResult, LlmTestResult, LogSource, PresetDraft, VideoTestResult
    from manager.deploy import DeployManager
    from manager.gateway import GatewayKeyStore, GatewayServer
    from manager.monitor import Monitor
    from manager.oauth import OAuthManager
    from manager.presets import PresetManager
    from manager.server import ManagerServer
    from manager.ssh_link import SshLink
    from manager.store import JsonStore
    from manager.vm import VmStatus
    from tests.fixtures.catalog import write_catalog_copy
    from tests.fixtures.fakes import FakeRunner, fresh_vm_answer
    from tests.fixtures.local_pc import PcRuntime

    live_dir = work_dir / "live_srv"
    live_dir.mkdir(parents=True, exist_ok=True)
    cat_path = write_catalog_copy(live_dir / "models.json")

    cfg = Config(
        project_root=PROJECT_ROOT,
        catalog_path=cat_path,
        config_dir=live_dir / "cfg",
        cache_dir=live_dir / "cache",
        colab_bin=Path("/usr/bin/false"),
        ssh_bin=Path("/usr/bin/ssh"),
        lsof_bin=Path("/usr/sbin/lsof"),
        manager_port=0,
        gateway_port=18000,
    )
    cat_store = CatalogStore(cfg.catalog_path, cfg.project_root)
    cat_store.reload()
    store = JsonStore(cfg.state_path)
    oauth = OAuthManager()
    accounts = AccountManager(cfg, store, oauth)
    presets = PresetManager(store)
    ssh = SshLink(runner=FakeRunner(handler=fresh_vm_answer))

    managed_assign = ServerAssignment(
        endpoint="m-s-live-managed",
        accelerator="G4",
        variant="GPU",
        machine_shape="standard",
        token="tok",
        url="https://m-s-live-managed.example.test",
    )
    orphan_assign = ServerAssignment(
        endpoint="m-s-live-orphan",
        accelerator="G4",
        variant="GPU",
        machine_shape="standard",
        token="tok",
        url="https://m-s-live-orphan.example.test",
    )
    image_assign = ServerAssignment(
        endpoint="m-s-live-image",
        accelerator="G4",
        variant="GPU",
        machine_shape="standard",
        token="tok",
        url="https://m-s-live-image.example.test",
    )
    ended_assign = ServerAssignment(
        endpoint="m-s-live-ended",
        accelerator="G4",
        variant="GPU",
        machine_shape="standard",
        token="tok",
        url="https://m-s-live-ended.example.test",
    )
    video_assign = ServerAssignment(
        endpoint="m-s-live-video",
        accelerator="G4",
        variant="GPU",
        machine_shape="standard",
        token="tok",
        url="https://m-s-live-video.example.test",
    )
    email = "a1@example.test"
    email2 = "a2@example.test"
    email3 = "a3@example.test"
    cred1_name = cfg.account_cred_path(email).name
    cred2_name = cfg.account_cred_path(email2).name
    cred3_name = cfg.account_cred_path(email3).name
    server_lists: dict[str, list[ServerAssignment]] = {
        cred1_name: [orphan_assign],
        cred2_name: [],
        cred3_name: [],
    }
    unmanaged_fail = [True]

    def fake_unassign(cred: Path, ep: str) -> None:
        if ep == orphan_assign.endpoint and unmanaged_fail[0]:
            raise RuntimeError("google 502 boom")
        lst = server_lists.setdefault(cred.name, [])
        lst[:] = [a for a in lst if a.endpoint != ep]

    def fake_list(cred: Path) -> list[ServerAssignment]:
        return list(server_lists.get(cred.name, []))

    deploy = DeployManager(
        config=cfg,
        store=store,
        catalog_store=cat_store,
        accounts=accounts,
        presets=presets,
        ssh=ssh,
        list_fn=fake_list,
        unassign_fn=fake_unassign,
        remove_local_fn=lambda _p, _s: None,
        verify_identity_fn=lambda _s, _n, _m: True,
        verify_comfyui_identity_fn=lambda _s, _d, _e: True,
        spawn_workers=False,
    )
    key_store = GatewayKeyStore(cfg.gateway_key_path)
    gateway = GatewayServer(
        host="127.0.0.1",
        port=0,
        key_store=key_store,
        routes_fn=deploy.routes,
        catalog_store=cat_store,
        max_body=cfg.gateway_max_body,
        lsof_bin=cfg.lsof_bin,
    )
    monitor = Monitor(
        config=cfg,
        accounts=accounts,
        deploy=deploy,
        ssh=ssh,
        ccu_fn=lambda c: CcuSnapshot(
            100.0, 8.71, len(server_lists.get(c.name, [])), ("G4", "A100", "L4", "T4"), ("H100",)
        ),
        list_fn=fake_list,
        notify_fn=lambda _t, _b: None,
        async_release=False,
    )
    app = ManagerApp(
        config=cfg,
        catalog_store=cat_store,
        store=store,
        oauth=oauth,
        accounts=accounts,
        presets=presets,
        deploy=deploy,
        key_store=key_store,
        ssh=ssh,
        gateway=gateway,
        monitor=monitor,
        lan_ip_fn=lambda: LAN_IP,
        test_llm_fn=lambda **_kw: LlmTestResult(reply="接口正常", ttft_s=0.42, tok_per_s=81.0),
        test_image_fn=lambda **_kw: ImageTestResult(width=64, height=48, elapsed_s=1.25),
        test_video_fn=lambda **_kw: VideoTestResult(width=64, height=48, bytes_size=2048, elapsed_s=1.85),
        unassign_fn=fake_unassign,
        list_fn=fake_list,
        self_check_fn=lambda: None,
        export_keyring_fn=lambda: None,
        async_stop=False,
        local_runtime=PcRuntime(),  # not set up: the check never looks at, starts or stops this PC's own runtime
    )

    # Seed isolated accounts: a1 (unmanaged + running LLM), a2 (running image + not_serving ended), a3 (running video)
    for em in (email, email2, email3):
        cpath = cfg.account_cred_path(em)
        cpath.parent.mkdir(parents=True, exist_ok=True)
        cpath.write_text('{"type":"authorized_user"}', encoding="utf-8")
        store.update(lambda d, e=em: d.setdefault("accounts", {}).setdefault(e, {"email": e, "threshold": 10.0, "action": "remind"}))
        cur_list = server_lists.get(cpath.name, [])
        accounts.record_facts(
            em,
            ccu=CcuSnapshot(100.0, 8.71, len(cur_list), ("G4", "A100", "L4", "T4"), ("H100",)),
            assignments=list(cur_list),
        )

    pid = presets.create(
        PresetDraft.model_validate(
            {
                "name": "日常对话",
                "idle_minutes": 30,
                "machines": [{"account": email, "gpu": "G4", "models": ["qwen3-8b-fp8"]}],
            }
        )
    )
    mid = deploy.start_preset(pid)[0]
    rec = deploy.get_record(mid)
    server_lists[cred1_name].append(managed_assign)
    deploy.apply_allocation_result(
        mid,
        AllocationResult(ok=True, assignment=managed_assign, assignments_after=tuple(server_lists[cred1_name])),
    )
    deploy.observe_probe(
        mid,
        VmStatus(
            deployment_id=rec.deployment_id,
            updated_at=time.time(),
            phase="ready",
            steps=(),
            instances=(
                {
                    "entry_id": "qwen3-8b-fp8",
                    "port": 8001,
                    "state": "ready",
                    "error": None,
                    "busy": False,
                    "activity": None,
                    "view": None,
                },
            ),
            resources={
                "vram_used_gib": 18.2,
                "vram_total_gib": 96.0,
                "ram_used_gib": 24.0,
                "ram_total_gib": 180.0,
                "disk_used_gib": 42.0,
                "disk_total_gib": 235.0,
                "cpu_percent": 19.5,
                "cpu_cores": 12,
                "at": time.time(),
            },
            idle={"minutes": 30, "idle_seconds": 120.0, "since": time.time() - 120.0, "kind": "idle"},
            error=None,
            deterministic=False,
            release_reason=None,
            release_error=None,
        ),
    )
    deploy.append_log(mid, LogSource.local, "local", "实时接线测试日志行 1")

    # Seed an ended machine with reason="not_serving" via real stop_machine(reason="not_serving").
    pid_end = presets.create(
        PresetDraft.model_validate(
            {
                "name": "临时超时演示",
                "idle_minutes": 30,
                "machines": [{"account": email2, "gpu": "G4", "models": ["qwen3.8-27b-official-1m"]}],
            }
        )
    )
    mid_end = deploy.start_preset(pid_end)[0]
    server_lists[cred2_name].append(ended_assign)
    deploy.apply_allocation_result(
        mid_end,
        AllocationResult(ok=True, assignment=ended_assign, assignments_after=tuple(server_lists[cred2_name])),
    )
    deploy.stop_machine(mid_end, reason="not_serving", async_run=False)
    presets.delete(pid_end, is_busy_fn=deploy.has_non_terminal_for_preset)

    # Seed ComfyUI image machine ready with eager backend, images_done=3, CPU telemetry, and multi-source logs.
    pid_img = presets.create(
        PresetDraft.model_validate(
            {
                "name": "生图与 4K 放大",
                "idle_minutes": 30,
                "machines": [{"account": email2, "gpu": "G4", "models": ["qwen-image-2.1-uc"]}],
            }
        )
    )
    mid_img = deploy.start_preset(pid_img)[0]
    rec_img = deploy.get_record(mid_img)
    server_lists[cred2_name].append(image_assign)
    deploy.apply_allocation_result(
        mid_img,
        AllocationResult(ok=True, assignment=image_assign, assignments_after=tuple(server_lists[cred2_name])),
    )
    deploy.observe_probe(
        mid_img,
        VmStatus(
            deployment_id=rec_img.deployment_id,
            updated_at=time.time(),
            phase="ready",
            steps=(
                {"key": "install:comfyui", "state": "done", "progress": None},
                {"key": "download:qwen-image-2.1-uc", "state": "done", "progress": None},
                {"key": "convert:qwen-image-2.1-uc", "state": "done", "progress": None},
                {"key": "start:qwen-image-2.1-uc", "state": "done", "progress": None},
                {"key": "smoke:qwen-image-2.1-uc", "state": "done", "progress": None},
            ),
            instances=(
                {
                    "entry_id": "qwen-image-2.1-uc",
                    "port": 8188,
                    "state": "ready",
                    "error": None,
                    "busy": False,
                    "activity": "生成中 0 | 排队 0 | 已出图 3",
                    "view": {"compute_backend": "eager", "images_done": 3},
                },
            ),
            resources={
                "vram_used_gib": 58.6,
                "vram_total_gib": 96.0,
                "ram_used_gib": 30.0,
                "ram_total_gib": 180.0,
                "disk_used_gib": 64.0,
                "disk_total_gib": 235.0,
                "cpu_percent": 31.0,
                "cpu_cores": 12,
                "at": time.time(),
            },
            idle={"minutes": 30, "idle_seconds": 60.0, "since": time.time() - 60.0, "kind": "serving_idle"},
            error=None,
            deterministic=False,
            release_reason=None,
            release_error=None,
        ),
    )
    deploy.append_log(mid_img, LogSource.local, "local", "本机建立隧道完成")
    deploy.append_log(mid_img, LogSource.agent, "agent", "实时生图部署日志行 1")
    deploy.append_log(mid_img, LogSource.engine, "engine", "ComfyUI eager backend ready")

    # Seed ComfyUI video machine ready with cuda backend, images_done=2, and live /video route.
    pid_vid = presets.create(
        PresetDraft.model_validate(
            {
                "name": "MiniMax H3 视频生成",
                "idle_minutes": 30,
                "machines": [{"account": email3, "gpu": "G4", "models": ["minimax-h3"]}],
            }
        )
    )
    mid_vid = deploy.start_preset(pid_vid)[0]
    rec_vid = deploy.get_record(mid_vid)
    server_lists[cred3_name].append(video_assign)
    deploy.apply_allocation_result(
        mid_vid,
        AllocationResult(ok=True, assignment=video_assign, assignments_after=tuple(server_lists[cred3_name])),
    )
    deploy.observe_probe(
        mid_vid,
        VmStatus(
            deployment_id=rec_vid.deployment_id,
            updated_at=time.time(),
            phase="ready",
            steps=(
                {"key": "install:comfyui", "state": "done", "progress": None},
                {"key": "download:minimax-h3", "state": "done", "progress": None},
                {"key": "start:minimax-h3", "state": "done", "progress": None},
                {"key": "smoke:minimax-h3", "state": "done", "progress": None},
            ),
            instances=(
                {
                    "entry_id": "minimax-h3",
                    "port": 8188,
                    "state": "ready",
                    "error": None,
                    "busy": False,
                    "activity": "生成中 0 | 排队 0 | 已出视频 2",
                    "view": {"compute_backend": "cuda", "images_done": 2},
                },
            ),
            resources={
                "vram_used_gib": 76.2,
                "vram_total_gib": 96.0,
                "ram_used_gib": 44.0,
                "ram_total_gib": 180.0,
                "disk_used_gib": 78.5,
                "disk_total_gib": 235.0,
                "cpu_percent": 28.0,
                "cpu_cores": 12,
                "at": time.time(),
            },
            idle={"minutes": 30, "idle_seconds": 90.0, "since": time.time() - 90.0, "kind": "serving_idle"},
            error=None,
            deterministic=False,
            release_reason=None,
            release_error=None,
        ),
    )
    deploy.append_log(mid_vid, LogSource.engine, "engine", "ComfyUI MiniMax H3 video ready")

    srv = ManagerServer(app, port=0)
    srv.start()
    try:
        url = f"http://127.0.0.1:{srv.bound_port}/"
        cdp.navigate_and_wait_ready(url, DESKTOP_WIDTH)

        # 1. Initial hydration on 5-tab `running` page: active/history split, CPU 4-pack, eager backend & unmanaged
        health = cdp.eval_js(_DOM_HEALTH_JS)
        _assert_health("live-init", health, cdp.console_errors, cdp.page_errors)
        init_check = cdp.eval_js(
            """({
              tabs: [...document.querySelectorAll(".nav-item[data-tab]")].map((b) => b.dataset.tab),
              activeCnt: document.querySelector('[data-slot="cnt-active"]').textContent,
              histCnt: document.querySelector('[data-slot="cnt-history"]').textContent,
              umVis: !document.getElementById("unmanaged").hidden && document.querySelectorAll(".unmanaged-row").length === 1,
              runTxt: document.getElementById("running").textContent,
            })"""
        )
        if tuple(init_check["tabs"]) != ALL_TABS:
            raise AssertionError(f"live-init: rendered tabs {init_check['tabs']} differ from the page's nav {ALL_TABS}")
        if init_check["activeCnt"] != "3" or init_check["histCnt"] != "1" or not init_check["umVis"]:
            raise AssertionError(f"live-init: unexpected initial counts/unmanaged: {init_check}")
        for expected in ("19.5% · 12核", "31% · 12核", "计算后端 eager（慢路径）", "已出图 3 张", "已出视频 2 条"):
            if expected not in init_check["runTxt"]:
                raise AssertionError(f"live-init: missing {expected!r} in running table")
        if not cdp.eval_js(f'document.querySelector(\'#m-{mid_img} [data-slot="mrm-backend"]\').classList.contains("tag-warn")'):
            raise AssertionError("live-init: non-cuda compute_backend must have tag-warn class")

        # 2. Right slide-out drawer + live multi-source log fetch & client-side source filter (+ video media label)
        cdp.eval_js(f'document.querySelector(\'#m-{mid_img} [data-action="open-machine-log"]\').click()')
        cdp.wait_until(
            '(!document.getElementById("log-drawer").hidden) && document.querySelector(\'[data-slot="dr-log-pre"]\').textContent.includes("ComfyUI eager backend ready")',
            desc="drawer opened and fetched multi-source live logs",
        )
        log_time_display = cdp.eval_js('getComputedStyle(document.querySelector(\'#log-drawer [data-slot="log-time"]\')).display')
        if log_time_display != "inline":
            raise AssertionError(f"log-time span must stay inline (got display={log_time_display!r})")
        cdp.eval_js('document.querySelector(\'#log-drawer [data-action="filter-log"][data-src="engine"]\').click()')
        eng_only = cdp.eval_js('document.querySelector(\'[data-slot="dr-log-pre"]\').textContent')
        if "ComfyUI eager backend ready" not in eng_only or "本机建立隧道完成" in eng_only:
            raise AssertionError(f"live drawer engine filter broken: {eng_only!r}")
        cdp.eval_js('document.querySelector(\'#log-drawer [data-action="filter-log"][data-src="all"]\').click()')
        cdp.eval_js(f'document.querySelector(\'#m-{mid_vid} [data-action="open-machine-log"]\').click()')
        cdp.wait_until(
            f'(!document.getElementById("log-drawer").hidden) && document.getElementById("log-drawer").dataset.machineId === {json.dumps(mid_vid)} && document.getElementById("log-drawer").textContent.includes("已出视频 2 条")',
            desc="video drawer opened and shows 已出视频 2 条",
        )
        cdp.eval_js('document.querySelector(\'[data-action="close-drawer"]\').click()')

        # 3. Unmanaged release -> 502 upstream inline error + screenshot, then 200 immediate removal
        cdp.eval_js('document.querySelector(\'[data-action="release-unmanaged"]\').click()')
        cdp.wait_until(
            '!document.querySelector(\'[data-slot="um-error"]\').hidden && document.querySelector(\'[data-slot="um-error"]\').textContent.includes("google 502 boom") && !document.querySelector(\'[data-action="release-unmanaged"]\').disabled',
            desc="unmanaged 502 inline error",
        )
        shot_502 = out_dir / "shot-unmanaged-502.png"
        w502, h502 = cdp.screenshot(shot_502, DESKTOP_WIDTH)
        unmanaged_fail[0] = False
        cdp.eval_js('document.querySelector(\'[data-action="release-unmanaged"]\').click()')
        cdp.wait_until('document.getElementById("unmanaged").hidden', desc="unmanaged block hidden after 200")

        # 4. Machine idle update inline in running table
        cdp.eval_js(
            f"""(() => {{
              const sel = document.querySelector('#m-{mid} [data-action="set-idle"]');
              sel.value = "60";
              sel.dispatchEvent(new Event("change", {{ bubbles: true }}));
            }})()"""
        )
        cdp.wait_until(
            f'!document.querySelector(\'#m-{mid} [data-action="set-idle"]\').disabled && document.querySelector(\'#m-{mid} [data-action="set-idle"]\').value === "60"',
            desc="machine idle updated and unlocked",
        )
        if app.deploy.get_record(mid).idle_minutes != 60:
            raise AssertionError("backend idle_minutes did not update to 60")

        # 5. Gateway tab: key reveal + 3x toggle zero-shift + regenerate + LLM & Image route tests
        cdp.select_tab("gateway")
        regen_left_0 = cdp.eval_js('document.querySelector(\'[data-action="regen-gw-key"]\').getBoundingClientRect().left')
        for _ in range(3):
            cdp.eval_js('document.querySelector(\'[data-action="toggle-gw-key"]\').click()')
            cdp.wait_until('document.querySelector(\'[data-action="toggle-gw-key"]\').textContent === "隐藏"', desc="gateway key shown")
            if abs(cdp.eval_js('document.querySelector(\'[data-action="regen-gw-key"]\').getBoundingClientRect().left') - regen_left_0) > 0.5:
                raise AssertionError("gateway key show shifted regen button")
            cdp.eval_js('document.querySelector(\'[data-action="toggle-gw-key"]\').click()')
            cdp.wait_until('document.querySelector(\'[data-action="toggle-gw-key"]\').textContent === "显示"', desc="gateway key hidden")
            if abs(cdp.eval_js('document.querySelector(\'[data-action="regen-gw-key"]\').getBoundingClientRect().left') - regen_left_0) > 0.5:
                raise AssertionError("gateway key hide shifted regen button")
        cdp.eval_js('document.querySelector(\'[data-action="toggle-gw-key"]\').click()')
        cdp.wait_until(
            'document.querySelector(\'[data-slot="gw-key"]\').textContent.startsWith("sk-colab-") && !document.querySelector(\'[data-slot="gw-key"]\').textContent.includes("•")',
            desc="revealed gateway key",
        )
        key_before = cdp.eval_js('document.querySelector(\'[data-slot="gw-key"]\').textContent')
        cdp.eval_js('document.querySelector(\'[data-action="regen-gw-key"]\').click()')
        cdp.wait_until(
            f'(() => {{ const k = document.querySelector(\'[data-slot="gw-key"]\').textContent; return k.startsWith("sk-colab-") && !k.includes("•") && k !== {json.dumps(key_before)}; }})()',
            desc="regenerated gateway key",
        )
        cdp.eval_js('document.querySelector(\'tr[data-served-name="qwen3-8b"] [data-action="test-route"]\').click()')
        cdp.wait_until(
            '!document.querySelector(\'[data-slot="gw-test-result"]\').hidden && document.querySelector(\'[data-slot="gw-test-result"]\').textContent.includes("接口正常")',
            desc="gateway LLM route test result",
        )
        cdp.eval_js('document.querySelector(\'tr[data-served-name="qwen-image-2.1"] [data-action="test-route"]\').click()')
        cdp.wait_until(
            '!document.querySelector(\'[data-slot="gw-test-result"]\').hidden && document.querySelector(\'[data-slot="gw-test-result"]\').textContent.includes("出图正常 · 64×48 · 1.25 s")',
            desc="gateway image route test result",
        )
        cdp.eval_js('document.querySelector(\'tr[data-served-name="minimax-h3"] [data-action="test-route"]\').click()')
        cdp.wait_until(
            '!document.querySelector(\'[data-slot="gw-test-result"]\').hidden && document.querySelector(\'[data-slot="gw-test-result"]\').textContent.includes("测试通过（视频 64×48，耗时 1.85s）")',
            desc="gateway video route test result",
        )
        # 局域网访问管理页 against the real backend: on shows the page's LAN URL, off hides it again.
        _check_page_access_row(cdp, "live-gateway", checked=False, url=None, no_addr=False)
        cdp.eval_js('document.querySelector(\'[data-slot="pa-switch"]\').click()')
        lan_url = f"http://{LAN_IP}:{srv.bound_port}"
        cdp.wait_until(
            f'document.querySelector(\'[data-slot="pa-url"]\').textContent === {json.dumps(lan_url)} && !document.querySelector(\'[data-slot="pa-url-line"]\').hidden',
            desc="live 局域网访问管理页 on shows the LAN URL",
        )
        _check_page_access_row(cdp, "live-gateway-on", checked=True, url=lan_url, no_addr=False)
        if not app.page_access.enabled():
            raise AssertionError("live 局域网访问管理页 on did not reach the manager")
        cdp.eval_js('document.querySelector(\'[data-slot="pa-switch"]\').click()')
        cdp.wait_until(
            'document.querySelector(\'[data-slot="pa-url-line"]\').hidden && !document.querySelector(\'[data-slot="pa-switch"]\').checked && !document.querySelector(\'[data-slot="pa-switch"]\').disabled',
            desc="live 局域网访问管理页 off hides the LAN URL",
        )
        if app.page_access.enabled():
            raise AssertionError("live 局域网访问管理页 off did not reach the manager")

        # 6. + 部署设备 modal live chain: running preset disables update_preset + shows running-slot hint -> blank custom -> L4 refusal -> G4 POST /api/deploy -> auto-opens drawer without modifying presets
        cdp.select_tab("running")
        presets_before_deploy = len(app.presets.list_presets())
        cdp.eval_js('document.querySelector(\'[data-slot="btn-open-deploy"]\').click()')
        cdp.wait_until('!document.getElementById("deploy-modal").hidden', desc="deploy modal opened")
        modal_running_guard = cdp.eval_js(
            """({
              cbDisabled: document.querySelector('[data-slot="dm-update-preset"]').disabled,
              reasonVis: !document.querySelector('[data-slot="dm-update-disabled-reason"]').hidden,
              hintVis: !document.querySelector('[data-slot="dmm-running-hint"]').hidden,
            })"""
        )
        if not (modal_running_guard["cbDisabled"] and modal_running_guard["reasonVis"] and modal_running_guard["hintVis"]):
            raise AssertionError(f"running source preset must disable update_preset & show running-slot hint: {modal_running_guard}")

        # Switch to blank custom, select account a2 + L4 + qwen3.8-27b-official-1m (65G > 22G -> backend rejects)
        cdp.eval_js(
            f"""(() => {{
              const psel = document.querySelector('[data-slot="dm-preset-sel"]');
              psel.value = "";
              psel.dispatchEvent(new Event("change", {{ bubbles: true }}));
              const nameInp = document.querySelector('[data-slot="dm-name"]');
              nameInp.value = "实时临时微调";
              nameInp.dispatchEvent(new Event("input", {{ bubbles: true }}));
              const asel = document.querySelector('[data-slot="dmm-account"]');
              asel.value = {json.dumps(email2)};
              asel.dispatchEvent(new Event("change", {{ bubbles: true }}));
            }})()"""
        )
        cdp.eval_js(
            """(() => {
              const l4 = document.querySelector('#deploy-modal input[data-slot="gpu-radio"][value="L4"]');
              l4.click();
              for (const cb of document.querySelectorAll('#deploy-modal input[data-slot="model-check"]')) {
                const want = cb.value === "qwen3.8-27b-official-1m";
                if (cb.checked !== want) cb.click();
              }
            })()"""
        )
        cdp.wait_until(
            'document.querySelector(\'[data-slot="dm-fit-box"]\').classList.contains("is-no") && document.querySelector(\'[data-slot="dm-submit"]\').disabled',
            desc="backend /api/presets/check rejected 27B on L4",
        )
        # Switch GPU to G4 -> backend approves -> submit POST /api/deploy (update_preset stays unchecked)
        cdp.eval_js('document.querySelector(\'#deploy-modal input[data-slot="gpu-radio"][value="G4"]\').click()')
        cdp.wait_until(
            'document.querySelector(\'[data-slot="dm-fit-box"]\').classList.contains("is-ok") && !document.querySelector(\'[data-slot="dm-submit"]\').disabled',
            desc="backend /api/presets/check approved 27B on G4",
        )
        cdp.eval_js('document.querySelector(\'[data-slot="dm-submit"]\').click()')
        cdp.wait_until(
            'document.getElementById("deploy-modal").hidden && document.querySelector(\'[data-slot="cnt-active"]\').textContent === "4" && !document.getElementById("log-drawer").hidden && document.getElementById("log-drawer").dataset.machineId.startsWith("adhoc-")',
            desc="POST /api/deploy launched ad-hoc machine and auto-opened right drawer",
        )
        if len(app.presets.list_presets()) != presets_before_deploy:
            raise AssertionError("unchecked temporary deploy must not modify or add presets")
        shot_deploy_drawer = out_dir / "shot-live-deploy-drawer.png"
        wdep, hdep = cdp.screenshot(shot_deploy_drawer, DESKTOP_WIDTH)

        # 6b. A second machine of a running model (numbered name, high-memory shape) and the account's cap
        from scripts.gate import ui_shots_multi

        ui_shots_multi.run_live(cdp, app, account=email, other=email2)

        # 7. Presets 6-col table: create (edit mode) -> edit -> delete, plus stop running preset pid_img
        cdp.select_tab("presets")
        cdp.eval_js('document.querySelector(\'[data-slot="btn-new-preset"]\').click()')
        cdp.wait_until(
            '!document.getElementById("deploy-modal").hidden && document.querySelector(\'[data-slot="dm-preset-wrap"]\').hidden && document.querySelector(\'[data-slot="dm-update-wrap"]\').hidden',
            desc="preset create modal opened in edit mode",
        )
        cdp.eval_js(
            """(() => {
              const inp = document.querySelector('[data-slot="dm-name"]');
              inp.value = "新测试预设";
              inp.dispatchEvent(new Event("input", { bubbles: true }));
            })()"""
        )
        cdp.eval_js('document.querySelector(\'[data-slot="dm-submit"]\').click()')
        cdp.wait_until(
            'document.getElementById("deploy-modal").hidden && document.querySelector(\'[data-slot="presets-tbody"]\').textContent.includes("新测试预设")',
            desc="new preset saved into 6-col table without deploying",
        )
        cdp.eval_js(
            """(() => {
              const row = [...document.querySelectorAll('#presets-table tbody tr.preset-row')].find((r) => r.textContent.includes("新测试预设"));
              row.querySelector('[data-action="edit-preset"]').click();
            })()"""
        )
        cdp.wait_until('!document.getElementById("deploy-modal").hidden && document.querySelector(\'[data-slot="dm-name"]\').value === "新测试预设"', desc="edit preset modal opened")
        cdp.eval_js(
            """(() => {
              const inp = document.querySelector('[data-slot="dm-name"]');
              inp.value = "已更新预设";
              inp.dispatchEvent(new Event("input", { bubbles: true }));
            })()"""
        )
        cdp.eval_js('document.querySelector(\'[data-slot="dm-submit"]\').click()')
        cdp.wait_until(
            'document.getElementById("deploy-modal").hidden && document.querySelector(\'[data-slot="presets-tbody"]\').textContent.includes("已更新预设")',
            desc="edited preset updated in table",
        )
        cdp.eval_js(
            """(() => {
              const row = [...document.querySelectorAll('#presets-table tbody tr.preset-row')].find((r) => r.textContent.includes("已更新预设"));
              row.querySelector('[data-action="delete-preset"]').click();
            })()"""
        )
        cdp.wait_until(
            '!document.querySelector(\'[data-slot="presets-tbody"]\').textContent.includes("已更新预设")',
            desc="deleted preset removed from table",
        )
        # Stop running preset pid_img via preset table 停止 button
        cdp.eval_js(f'document.querySelector(\'tr.preset-row[data-preset-id="{pid_img}"] [data-action="stop-preset"]\').click()')
        cdp.wait_until(
            f'document.querySelector(\'tr.preset-row[data-preset-id="{pid_img}"] [data-action="stop-preset"]\').hidden',
            desc="running preset stopped from presets table",
        )

        # 8. Running -> History sub-tab: verify not_serving label + open drawer on mid_end -> DELETE /api/machines/ended auto-closes drawer
        cdp.select_tab("running")
        cdp.eval_js('document.querySelector(\'[data-slot="sub-btn-history"]\').click()')
        cdp.wait_until(
            f'Boolean(document.getElementById("m-{mid_end}")) && document.getElementById("running").textContent.includes("未在服务超时自动释放")',
            desc="history sub-tab shows ended not_serving machine",
        )
        cdp.eval_js(f'document.querySelector(\'#m-{mid_end} [data-action="open-machine-log"]\').click()')
        cdp.wait_until(
            f'!document.getElementById("log-drawer").hidden && document.getElementById("log-drawer").dataset.machineId === {json.dumps(mid_end)}',
            desc="drawer opened on ended machine before clear",
        )
        cdp.eval_js('document.querySelector(\'[data-slot="btn-clear-ended"]\').click()')
        cdp.wait_until(
            'document.querySelector(\'[data-slot="cnt-history"]\').textContent === "0" && document.getElementById("log-drawer").hidden',
            desc="DELETE /api/machines/ended cleared history and auto-closed drawer",
        )

        # 9. Accounts tab threshold -> real #todo cross-tab jump from running to accounts -> restore
        cdp.select_tab("accounts")
        cdp.eval_js(
            f"""(() => {{
              const inp = document.querySelector('tr.acct[data-account="{email}"] [data-slot="threshold-input"]');
              inp.value = "150";
              inp.dispatchEvent(new Event("change", {{ bubbles: true }}));
            }})()"""
        )
        cdp.wait_until(
            f'!document.querySelector(\'tr.acct[data-account="{email}"] [data-slot="threshold-input"]\').disabled && Number(document.querySelector(\'tr.acct[data-account="{email}"] [data-slot="threshold-input"]\').value) === 150',
            desc="threshold updated to 150",
        )
        cdp.select_tab("running")
        acct_anchor = f"#acct-{email.split('@', 1)[0]}"
        cdp.wait_until(
            f'Boolean(document.querySelector(\'#todo a[href="{acct_anchor}"]\'))',
            desc="todo low_balance anchor rendered on running tab",
        )
        cdp.eval_js(f'document.querySelector(\'#todo a[href="{acct_anchor}"]\').click()')
        cdp.wait_until(
            '!document.getElementById("accounts").hidden && location.hash === "#tab=accounts"',
            desc="cross-tab #todo click switched to accounts tab",
        )
        cdp.eval_js(
            f"""(() => {{
              const inp = document.querySelector('tr.acct[data-account="{email}"] [data-slot="threshold-input"]');
              inp.value = "25";
              inp.dispatchEvent(new Event("change", {{ bubbles: true }}));
            }})()"""
        )
        cdp.wait_until(
            f'!document.querySelector(\'tr.acct[data-account="{email}"] [data-slot="threshold-input"]\').disabled && Number(document.querySelector(\'tr.acct[data-account="{email}"] [data-slot="threshold-input"]\').value) === 25',
            desc="threshold restored to 25",
        )
        if app.accounts.get_config(email).threshold != 25.0:
            raise AssertionError("backend threshold did not update to 25.0")

        # 10. Catalog round trip: delete a model presets reference, repair those presets (1280 and 375)
        from scripts.gate import ui_shots_catalog

        live_records: list[dict[str, Any]] = []

        def live_shot(name: str, width: int) -> None:
            _capture_shot(cdp, out_dir, name, width, live_records)

        ui_shots_catalog.run_live_round_trip(cdp, url, app, live_shot, (DESKTOP_WIDTH, MOBILE_WIDTH), account=email)
        cdp.navigate_and_wait_ready(f"{url}#tab=accounts", DESKTOP_WIDTH)

        # 11. URL hash reload persistence + Catalog reload
        cdp.reload_and_wait_ready(DESKTOP_WIDTH)
        if cdp.eval_js('document.getElementById("accounts").hidden') or cdp.eval_js("location.hash") != "#tab=accounts":
            raise AssertionError("URL hash #tab=accounts did not persist on reload")
        cdp.select_tab("catalog")
        cdp.eval_js('document.querySelector(\'[data-action="reload-catalog"]\').click()')
        cdp.wait_until('!document.querySelector(\'[data-action="reload-catalog"]\').disabled', desc="catalog reload completed")

        final_health = cdp.eval_js(_DOM_HEALTH_JS)
        _assert_health("live-final", final_health, cdp.console_errors, cdp.page_errors)
        return {
            "ok": True,
            "shot_unmanaged_502": str(shot_502),
            "shot_unmanaged_502_size": f"{w502}x{h502}",
            "shot_deploy_drawer": str(shot_deploy_drawer),
            "shot_deploy_drawer_size": f"{wdep}x{hdep}",
            "records": live_records,
            "console_errors": len(cdp.console_errors),
            "page_errors": len(cdp.page_errors),
            "checks": [
                "running_5tab_cpu_4pack_and_eager_image_metrics",
                "right_drawer_multi_source_log_fetch_and_client_filter",
                "unmanaged_release_502_and_200",
                "machine_idle_update",
                "gateway_key_3x_zero_shift_regen_llm_and_image_route_test",
                "deploy_modal_running_guard_l4_refusal_g4_adhoc_deploy_auto_drawer",
                "second_machine_numbered_name_high_mem_and_account_cap",
                "presets_6col_create_edit_delete_and_stop_running",
                "history_subtab_not_serving_and_clear_ended_auto_close_drawer",
                "cross_tab_todo_jump_and_account_threshold",
                "catalog_delete_inline_confirm_and_preset_repair_1280_375",
                "tab_hash_reload_persistence_and_catalog_reload",
            ],
        }
    finally:
        srv.stop()


def main() -> int:
    _ensure_venv_if_needed()
    out_dir = PROJECT_ROOT / ".pp" / "tmp" / "ui"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_ui_shots_work"

    chrome = _HeadlessChrome(work_dir)
    with chrome as cdp:
        fixture_records = run_fixture_shots(cdp, out_dir, chrome)
        live_summary = run_live_manager_wiring_check(cdp, work_dir, out_dir)

    print(f"[ui_shots] rendered {len(fixture_records)} fixture screenshots:")
    for rec in fixture_records:
        print(f"  - {rec['name']}: {rec['path']} ({rec['size']})")
    print(f"  - unmanaged-502 (live): {live_summary['shot_unmanaged_502']} ({live_summary['shot_unmanaged_502_size']})")
    print(f"  - live-deploy-drawer (live): {live_summary['shot_deploy_drawer']} ({live_summary['shot_deploy_drawer_size']})")
    for rec in live_summary["records"]:
        print(f"  - {rec['name']} (live): {rec['path']} ({rec['size']})")
    print(
        f"[ui_shots] PASS - fixtures={len(fixture_records)} live_checks={len(live_summary['checks'])} "
        f"console_errors={live_summary['console_errors']} page_errors={live_summary['page_errors']} layout_shifts=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
