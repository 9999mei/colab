#!/usr/bin/env python3
"""Headless Chrome UI screenshot sweep (4 tabs x key fixtures) + real ManagerServer live-wiring check.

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
import threading
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIXTURE_T0_MS = 1795420800000  # Matches scripts/gate/ui_fixtures.py:_T0 (2026-11-23T08:00:00Z)
DESKTOP_WIDTH = 1280
MOBILE_WIDTH = 375
ALL_TABS = ("deploy", "accounts", "gateway", "catalog")


def _find_colab_python() -> Path | None:
    colab_bin = shutil.which("colab")
    if not colab_bin:
        return None
    first_line = Path(colab_bin).read_text(encoding="utf-8", errors="replace").splitlines()[0]
    if not first_line.startswith("#!"):
        return None
    parts = first_line[2:].strip().split()
    exe = Path(parts[0])
    if exe.name == "env" and len(parts) >= 2:
        resolved = shutil.which(parts[1])
        exe = Path(resolved) if resolved else exe
    return exe if exe.is_file() else None


def _ensure_venv_if_needed() -> None:
    try:
        import pydantic  # noqa: F401
        return
    except ModuleNotFoundError:
        pass
    venv_py = _find_colab_python()
    if venv_py is None or Path(sys.executable) == venv_py:
        raise RuntimeError("pydantic not importable and colab venv Python not found")
    os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]])


def _find_chrome() -> str:
    for name in ("google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("headless Chrome/Chromium binary not found on PATH")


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

    def eval_js(self, expr: str) -> Any:
        res = self.call(
            "Runtime.evaluate",
            {"expression": expr, "returnByValue": True, "awaitPromise": True},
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
                raise TimeoutError(f"Timed out waiting for {desc}")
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


class _HeadlessChrome:
    """Single headless Chrome instance per session with all temp state inside `.pp/tmp/ui/`."""

    def __init__(self, work_dir: Path) -> None:
        self.work_dir = work_dir
        self.prof_dir = work_dir / "chrome-prof"
        self.tmp_dir = work_dir / "chrome-tmp"
        self.proc: subprocess.Popen[bytes] | None = None
        self.cdp: _CdpClient | None = None

    def __enter__(self) -> _CdpClient:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.prof_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)

        env = dict(os.environ)
        env["TMPDIR"] = str(self.tmp_dir)
        chrome_bin = _find_chrome()
        self.proc = subprocess.Popen(
            [
                chrome_bin,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--remote-debugging-port=0",
                f"--user-data-dir={self.prof_dir}",
                "about:blank",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert self.proc.stderr is not None
        ws_browser_url = self._read_ws_url(self.proc.stderr)
        debug_port = urlsplit(ws_browser_url).port
        with urlopen(f"http://127.0.0.1:{debug_port}/json", timeout=5) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        page_target = next((t for t in targets if t.get("type") == "page"), targets[0])
        self.cdp = _CdpClient(page_target["webSocketDebuggerUrl"])
        self.cdp.call("Page.enable")
        self.cdp.call("Runtime.enable")
        return self.cdp

    def _read_ws_url(self, stream: Any) -> str:
        deadline = time.monotonic() + 15.0
        buf = ""
        while time.monotonic() < deadline:
            line = stream.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace")
            buf += text
            m = re.search(r"DevTools listening on (ws://\S+)", text)
            if m:
                return m.group(1)
        raise RuntimeError(f"Chrome failed to start DevTools:\n{buf}")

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
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir, ignore_errors=True)


# ---------- Part A: Fixture server + 5-tab screenshot & layout verification ----------


class _FixtureServer:
    """Read-only fake API server serving real manager/web/{index.html,app.js} + state fixtures."""

    def __init__(self, web_dir: Path, fixtures: dict[str, dict[str, Any]]) -> None:
        self.web_dir = web_dir
        self.fixtures = fixtures
        self.current_name = next(iter(fixtures))
        self.state_requests = 0
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> int:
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
                if p == "/":
                    self._send(200, "text/html; charset=utf-8", (parent.web_dir / "index.html").read_bytes())
                elif p == "/app.js":
                    self._send(200, "application/javascript; charset=utf-8", (parent.web_dir / "app.js").read_bytes())
                elif p == "/api/state":
                    parent.state_requests += 1
                    data = parent.fixtures[parent.current_name]
                    self._send(200, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))
                elif p.startswith("/api/machines/") and p.endswith("/log"):
                    payload = {
                        "lines": [
                            {"seq": 1, "time": "08:00:01", "src": "local", "tag": "local", "text": "已连接机器并启动代理"},
                            {"seq": 2, "time": "08:00:05", "src": "agent", "tag": "agent", "text": "READY"},
                        ],
                        "next": 3,
                        "truncated": False,
                    }
                    self._send(200, "application/json; charset=utf-8", json.dumps(payload, ensure_ascii=False).encode("utf-8"))
                else:
                    self._send(404, "application/json; charset=utf-8", b'{"error":{"code":"not_found","message":"not found"}}')

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                body = json.loads(raw.decode("utf-8")) if raw else {}
                p = urlsplit(self.path).path
                if p == "/api/presets/check":
                    state = parent.fixtures[parent.current_name]
                    presets = state.get("presets") or []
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
    if (!document.getElementById(id)) brokenAnchors.push(id);
  }
  const barMisalign = [];
  for (const meters of document.querySelectorAll(".meters")) {
    if (meters.offsetParent === null) continue;
    const rects = [...meters.querySelectorAll(".bar")].map((b) => b.getBoundingClientRect());
    for (let i = 1; i < rects.length; i++) {
      if (Math.abs(rects[i].left - rects[0].left) > 0.5 || Math.abs(rects[i].right - rects[0].right) > 0.5) {
        barMisalign.push({ i, dl: rects[i].left - rects[0].left, dr: rects[i].right - rects[0].right });
      }
    }
  }
  const visibleViews = [...document.querySelectorAll("section.view")].filter((v) => !v.hidden).map((v) => v.dataset.view);
  return { hiddenLeaks, overflowX, brokenAnchors, barMisalign, visibleViews };
})()"""

_NAV_SHIFT_CHECK_JS = """(() => {
  const tabs = [...document.querySelectorAll(".nav-item[data-tab]")];
  const base = tabs.map((t) => t.getBoundingClientRect());
  const foot0 = document.querySelector(".nav-foot").getBoundingClientRect();
  const shifts = [];
  for (let round = 0; round < 3; round++) {
    for (const tab of tabs) {
      tab.click();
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

_PRESET_SWITCH_SHIFT_JS = """(() => {
  const btns = [...document.querySelectorAll('.plist-btn')];
  if (btns.length < 2) return [];
  const base = btns.map((b) => b.getBoundingClientRect());
  const shifts = [];
  for (let round = 0; round < 3; round++) {
    for (const btn of btns) {
      btn.click();
      btns.forEach((b, idx) => {
        const r = b.getBoundingClientRect();
        if (Math.abs(r.left - base[idx].left) > 0.5 || Math.abs(r.top - base[idx].top) > 0.5 || Math.abs(r.height - base[idx].height) > 0.5) {
          shifts.push({ ctrl: "plist-item", round, idx, dx: r.left - base[idx].left, dy: r.top - base[idx].top, dh: r.height - base[idx].height });
        }
      });
    }
  }
  return shifts;
})()"""

_EDITOR_SHIFT_CHECK_JS = """(() => {
  const shifts = [];
  const form = document.getElementById("preset-editor");
  const gpuRadios = [...form.querySelectorAll('.machine-edit:first-child input[type="radio"]:not(:disabled)')];
  const meters0 = form.querySelector('[data-slot="em-meters"]').getBoundingClientRect();
  if (gpuRadios.length >= 2) {
    for (let i = 0; i < 3; i++) {
      gpuRadios[1].click();
      gpuRadios[0].click();
      const r = form.querySelector('[data-slot="em-meters"]').getBoundingClientRect();
      if (Math.abs(r.top - meters0.top) > 0.5 || Math.abs(r.left - meters0.left) > 0.5) {
        shifts.push({ ctrl: "gpu-radio", iter: i, dx: r.left - meters0.left, dy: r.top - meters0.top });
      }
    }
  }
  const idleRadios = [...form.querySelectorAll('input[name="editor-idle"]')];
  const act0 = form.querySelector(".actions").getBoundingClientRect();
  for (let i = 0; i < 3; i++) {
    idleRadios[0].click();
    idleRadios[2].click();
    const r = form.querySelector(".actions").getBoundingClientRect();
    if (Math.abs(r.top - act0.top) > 0.5 || Math.abs(r.left - act0.left) > 0.5) {
      shifts.push({ ctrl: "idle-radio", iter: i, dx: r.left - act0.left, dy: r.top - act0.top });
    }
  }
  const cbs = [...form.querySelectorAll('.machine-edit:first-child input[type="checkbox"]')];
  if (cbs.length >= 1) {
    const m0 = form.querySelector('[data-slot="em-meters"]').getBoundingClientRect();
    for (let i = 0; i < 3; i++) {
      cbs[0].click();
      cbs[0].click();
      const r = form.querySelector('[data-slot="em-meters"]').getBoundingClientRect();
      if (Math.abs(r.top - m0.top) > 0.5 || Math.abs(r.left - m0.left) > 0.5) {
        shifts.push({ ctrl: "model-cb", iter: i, dx: r.left - m0.left, dy: r.top - m0.top });
      }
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
    if health["barMisalign"]:
        raise AssertionError(f"[{label}] meter bar misalignment: {health['barMisalign']}")
    if len(health["visibleViews"]) != 1:
        raise AssertionError(f"[{label}] expected exactly 1 visible tab view, got {health['visibleViews']}")


def _capture_shot(
    cdp: _CdpClient,
    out_dir: Path,
    name: str,
    width: int,
    records: list[dict[str, Any]],
) -> None:
    health = cdp.eval_js(_DOM_HEALTH_JS)
    shot_path = out_dir / f"shot-{name}.png"
    w, h = cdp.screenshot(shot_path, width)
    _assert_health(name, health, cdp.console_errors, cdp.page_errors)
    records.append({"name": name, "path": str(shot_path), "size": f"{w}x{h}"})


def run_fixture_shots(cdp: _CdpClient, out_dir: Path) -> list[dict[str, Any]]:
    fixtures_dir = PROJECT_ROOT / "tests" / "fixtures" / "states"
    fixture_files = sorted(fixtures_dir.glob("*.json"))
    if not fixture_files:
        raise RuntimeError(f"no fixture JSON files found under {fixtures_dir}")

    fixtures = {f.stem: json.loads(f.read_text(encoding="utf-8")) for f in fixture_files}
    srv = _FixtureServer(PROJECT_ROOT / "manager" / "web", fixtures)
    port = srv.start()
    base = f"http://127.0.0.1:{port}"
    records: list[dict[str, Any]] = []

    # Freeze Date.now() to fixture _T0 so countdowns & elapsed durations are deterministic.
    clock_script = cdp.call(
        "Page.addScriptToEvaluateOnNewDocument",
        {"source": f"window.__nowMs = {FIXTURE_T0_MS}; Date.now = () => window.__nowMs;"},
    )
    script_id = clock_script["identifier"]

    try:
        # 1. Sweep all 15 fixtures on unified `deploy` tab + dedicated tab shots for key states.
        for name in sorted(fixtures):
            srv.current_name = name
            cdp.navigate_and_wait_ready(f"{base}/?fixture={name}#tab=deploy", DESKTOP_WIDTH)
            # For active log phases, wait for auto-open log fetch before capturing screenshot so logs are visible.
            if name in ("alloc", "deploy", "failed", "image_deploy", "low"):
                cdp.wait_until(
                    'Boolean(document.querySelector(\'details[data-slot="log-details"][open] [data-slot="log-pre"]\')?.textContent.includes("已连接机器并启动代理"))',
                    desc=f"[{name}] auto-open log populated",
                )
            _capture_shot(cdp, out_dir, name, DESKTOP_WIDTH, records)

            if name == "empty":
                onboard_vis = cdp.eval_js('!document.querySelector(\'[data-slot="onboarding-card"]\').hidden')
                if not onboard_vis:
                    raise AssertionError("[empty] onboarding 3-step guide should be visible")

            elif name == "alloc":
                if not cdp.eval_js('document.querySelector(\'#m-p1-m1 details[data-slot="log-details"]\').open'):
                    raise AssertionError("[alloc] allocating machine log must auto-open")

            elif name == "deploy":
                if not cdp.eval_js('document.querySelector(\'#m-p1-m1 details[data-slot="log-details"]\').open'):
                    raise AssertionError("[deploy] deploying machine log must auto-open")
                # User manually collapses log drawer -> must stay collapsed across next 2s /api/state poll.
                cdp.eval_js('document.querySelector(\'#m-p1-m1 details[data-slot="log-details"] summary\').click()')
                cdp.wait_until(
                    '!document.querySelector(\'#m-p1-m1 details[data-slot="log-details"]\').open',
                    desc="[deploy] log manually collapsed",
                )
                req_before = srv.state_requests
                deadline = time.monotonic() + 5.0
                while srv.state_requests <= req_before:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for 2s /api/state poll after manual log collapse")
                    time.sleep(0.05)
                cdp.wait_until("true", desc="flush frame after poll")
                if cdp.eval_js('document.querySelector(\'#m-p1-m1 details[data-slot="log-details"]\').open'):
                    raise AssertionError("[deploy] manually collapsed log drawer was forcibly reopened on 2s poll")

            elif name == "failed":
                open_states = cdp.eval_js(
                    """({
                      m1: document.querySelector('#m-p1-m1 details[data-slot="log-details"]').open,
                      m2: document.querySelector('#m-p1-m2 details[data-slot="log-details"]').open,
                      m3: document.querySelector('#m-p2-m1 details[data-slot="log-details"]').open,
                    })"""
                )
                if not (open_states["m1"] and open_states["m2"] and not open_states["m3"]):
                    raise AssertionError(f"[failed] unexpected log auto-open states: {open_states}")

            elif name == "run":
                # Verify exactly 4 left navigation tabs (deploy / accounts / gateway / catalog).
                tab_ids = cdp.eval_js('[...document.querySelectorAll(".nav-item[data-tab]")].map((b) => b.dataset.tab)')
                if tuple(tab_ids) != ALL_TABS:
                    raise AssertionError(f"[run] expected 4 tabs {ALL_TABS}, got {tab_ids}")
                # Verify unified deploy page shows presets + machines simultaneously and drops mini routes card.
                unified_ok = cdp.eval_js(
                    """(!document.getElementById("deploy").hidden
                        && document.querySelectorAll('#deploy .plist-item').length >= 2
                        && document.querySelectorAll('#deploy .machine').length >= 1
                        && !document.querySelector('[data-slot="overview-routes-card"]'))"""
                )
                if not unified_ok:
                    raise AssertionError("[run] deploy page must render presets + machines together without duplicate mini routes")
                if cdp.eval_js('document.querySelector(\'#m-p1-m1 details[data-slot="log-details"]\').open'):
                    raise AssertionError("[run] initially running machine log must remain collapsed until user opens it")

                # Verify 3x tab-switch zero layout shift on desktop across 4 tabs.
                nav_shifts = cdp.eval_js(_NAV_SHIFT_CHECK_JS)
                if nav_shifts:
                    raise AssertionError(f"[run] desktop nav tab-switch shifts: {nav_shifts}")

                # Verify 3x preset selection zero-shift & 2s poll stability on unified deploy tab.
                p_shifts = cdp.eval_js(_PRESET_SWITCH_SHIFT_JS)
                if p_shifts:
                    raise AssertionError(f"[run] preset selection shifts: {p_shifts}")
                cdp.eval_js('document.querySelectorAll(".plist-btn")[1].click()')
                sel_before = cdp.eval_js('document.querySelector(\'[data-slot="pd-name"]\').textContent')
                req_before = srv.state_requests
                deadline = time.monotonic() + 5.0
                while srv.state_requests <= req_before:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for 2s /api/state poll on deploy tab")
                    time.sleep(0.05)
                cdp.wait_until("true", desc="flush frame after poll")
                if cdp.eval_js('document.getElementById("deploy").hidden') or cdp.eval_js("location.hash") != "#tab=deploy":
                    raise AssertionError("[run] active deploy tab reset after 2s /api/state poll")
                sel_after = cdp.eval_js('document.querySelector(\'[data-slot="pd-name"]\').textContent')
                if sel_after != sel_before:
                    raise AssertionError(f"[run] preset selection reset across poll: {sel_before!r} -> {sel_after!r}")
                cdp.eval_js('document.querySelector(".plist-btn").click()')

                # Capture remaining 3 tabs (`accounts`, `gateway`, `catalog`).
                for tab in ("accounts", "gateway", "catalog"):
                    cdp.select_tab(tab)
                    _capture_shot(cdp, out_dir, f"run-{tab}", DESKTOP_WIDTH, records)

                # Legacy hash compatibility: #tab=overview and #tab=presets map to #tab=deploy.
                for legacy_hash in ("#tab=overview", "#tab=presets"):
                    cdp.navigate_and_wait_ready(f"{base}/?fixture=run&legacy={legacy_hash[5:]}{legacy_hash}", DESKTOP_WIDTH)
                    if cdp.eval_js('document.getElementById("deploy").hidden') or cdp.eval_js("location.hash") != "#tab=deploy":
                        raise AssertionError(f"[run] legacy hash {legacy_hash} did not map cleanly to #tab=deploy")

                # Mobile 375px check: zero horizontal overflow + 3x tab-switch zero shift.
                cdp.navigate_and_wait_ready(f"{base}/?fixture=run&mobile=1#tab=deploy", MOBILE_WIDTH)
                mob_nav_shifts = cdp.eval_js(_NAV_SHIFT_CHECK_JS)
                if mob_nav_shifts:
                    raise AssertionError(f"[run-mobile] mobile nav tab-switch shifts: {mob_nav_shifts}")
                _capture_shot(cdp, out_dir, "run-mobile", MOBILE_WIDTH, records)
                cdp.select_tab("accounts")
                _capture_shot(cdp, out_dir, "run-mobile-accounts", MOBILE_WIDTH, records)

            elif name == "refuse":
                cdp.eval_js(
                    """(() => {
                      const items = [...document.querySelectorAll('#presets .plist-item')];
                      const target = items.find((p) => p.textContent.includes('超限演示')) || items[items.length - 1];
                      target.querySelector('.plist-btn').click();
                    })()"""
                )
                cdp.wait_until(
                    'document.querySelector(\'[data-slot="pd-name"]\').textContent.includes("超限演示")',
                    desc="refuse preset selected in split detail",
                )
                _capture_shot(cdp, out_dir, "refuse-detail", DESKTOP_WIDTH, records)

                cdp.eval_js('document.querySelector(\'[data-slot="preset-detail"] [data-action="edit-preset"]\').click()')
                cdp.wait_until(
                    '(!document.getElementById("preset-editor").hidden) && document.querySelectorAll("#preset-editor .verdict-no").length > 0',
                    desc="refuse preset editor populated",
                )
                shifts = cdp.eval_js(_EDITOR_SHIFT_CHECK_JS)
                if shifts:
                    raise AssertionError(f"refuse-editor layout shifts detected: {shifts}")
                _capture_shot(cdp, out_dir, "refuse-editor", DESKTOP_WIDTH, records)

            elif name == "low":
                low_open = cdp.eval_js(
                    """({
                      runM: document.querySelector('#m-p1-m1 details[data-slot="log-details"]').open,
                      relM: document.querySelector('#m-p2-m1 details[data-slot="log-details"]').open,
                    })"""
                )
                if low_open["runM"] or not low_open["relM"]:
                    raise AssertionError(f"[low] releasing machine must auto-open log while running stays closed: {low_open}")
                cdp.select_tab("accounts")
                _capture_shot(cdp, out_dir, "low-accounts", DESKTOP_WIDTH, records)

            elif name == "auth":
                cdp.select_tab("accounts")
                _capture_shot(cdp, out_dir, "auth-accounts", DESKTOP_WIDTH, records)

            elif name == "catalog":
                cdp.select_tab("catalog")
                _capture_shot(cdp, out_dir, "catalog-tab", DESKTOP_WIDTH, records)

            elif name == "image_deploy":
                if not cdp.eval_js('document.querySelector(\'#m-p-img-m1 details[data-slot="log-details"]\').open'):
                    raise AssertionError("[image_deploy] deploying ComfyUI machine log must auto-open")
                steps_txt = cdp.eval_js('document.querySelector(\'[data-slot="steps-list"]\').textContent')
                for expected in ("安装 ComfyUI", "下载", "转换", "启动", "冒烟测试", "转换中 168/297 张量"):
                    if expected not in steps_txt:
                        raise AssertionError(f"[image_deploy] missing ComfyUI step text {expected!r} in {steps_txt!r}")

            elif name == "image_run":
                dep_txt = cdp.eval_js('document.getElementById("deploy").textContent')
                for expected in ("计算后端 cuda", "已出图 4 张", "计算后端 triton（慢路径）", "已出图 1 张", "未在服务超时自动释放"):
                    if expected not in dep_txt:
                        raise AssertionError(f"[image_run] deploy page missing {expected!r}")
                non_cuda_warn = cdp.eval_js(
                    """(() => {
                      const tags = [...document.querySelectorAll('[data-slot="inst-backend"]')];
                      return tags.some((t) => !t.hidden && t.textContent.includes("triton（慢路径）") && t.classList.contains("tag-warn"));
                    })()"""
                )
                if not non_cuda_warn:
                    raise AssertionError("[image_run] non-cuda compute_backend must render with tag-warn")

                cdp.select_tab("gateway")
                img_test_ready = cdp.eval_js(
                    """(() => {
                      const btn = document.querySelector('tr[data-served-name="qwen-image-2.1"] [data-action="test-route"]');
                      return Boolean(btn) && !btn.hidden && !btn.disabled;
                    })()"""
                )
                if not img_test_ready:
                    raise AssertionError("[image_run-gateway] available /image route must show enabled 测试 button")
                gw_txt = cdp.eval_js('document.getElementById("gateway").textContent')
                if "/image/<模型名>/ws" not in gw_txt:
                    raise AssertionError("[image_run-gateway] missing API-client-only /image/<模型名>/ws guidance")
                comfy_links = cdp.eval_js(
                    """[...document.querySelectorAll('#gateway a[href]')].filter((a) => !a.hidden).map((a) => a.href)"""
                )
                if comfy_links:
                    raise AssertionError(f"[image_run-gateway] Decision #12 forbids browser ComfyUI links: {comfy_links}")
                _capture_shot(cdp, out_dir, "image_run-gateway", DESKTOP_WIDTH, records)

                cdp.select_tab("catalog")
                cat_txt = cdp.eval_js('document.getElementById("catalog").textContent')
                for expected in ("图像 · /image", "Qwen-Image 2.1 无审查完整版", "ComfyUI", "qwen-image-2.1"):
                    if expected not in cat_txt:
                        raise AssertionError(f"[image_run-catalog] missing {expected!r}")
                _capture_shot(cdp, out_dir, "image_run-catalog", DESKTOP_WIDTH, records)

                cdp.navigate_and_wait_ready(f"{base}/?fixture=image_run&mobile=1#tab=deploy", MOBILE_WIDTH)
                mob_shifts = cdp.eval_js(_NAV_SHIFT_CHECK_JS)
                if mob_shifts:
                    raise AssertionError(f"[image_run-mobile] mobile nav shifts: {mob_shifts}")
                _capture_shot(cdp, out_dir, "image_run-mobile", MOBILE_WIDTH, records)

            elif name == "ended":
                # Verify NB-1: ended machine duration stays frozen at (data_at - started_at) even as Date.now() advances across polls.
                elapsed_before = cdp.eval_js('document.querySelector(\'[data-slot="meta-elapsed"]\').textContent')
                if "1 小时 41 分" not in elapsed_before:
                    raise AssertionError(f"[ended] unexpected frozen duration: {elapsed_before!r}")
                req_before = srv.state_requests
                cdp.eval_js(f"window.__nowMs = {FIXTURE_T0_MS + 600_000};")
                deadline = time.monotonic() + 5.0
                while srv.state_requests <= req_before:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("Timed out waiting for next 2s /api/state poll in ended NB-1 check")
                    time.sleep(0.05)
                cdp.wait_until("true", desc="flush frame")
                elapsed_after = cdp.eval_js('document.querySelector(\'[data-slot="meta-elapsed"]\').textContent')
                if elapsed_after != elapsed_before:
                    raise AssertionError(f"[ended] NB-1 regression: elapsed ticked from {elapsed_before!r} to {elapsed_after!r}")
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
    from manager.contract import ImageTestResult, LlmTestResult, LogSource, PresetDraft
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
    from tests.fixtures.fakes import FakeRunner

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
        ss_bin=Path("/usr/sbin/ss"),
        notify_bin=None,
        manager_port=0,
        gateway_port=18000,
    )
    cat_store = CatalogStore(cfg.catalog_path)
    cat_store.reload()
    store = JsonStore(cfg.state_path)
    oauth = OAuthManager()
    accounts = AccountManager(cfg, store, oauth)
    presets = PresetManager(store)
    ssh = SshLink(runner=FakeRunner())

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
    email = "a1@example.test"
    email2 = "a2@example.test"
    cred1_name = cfg.account_cred_path(email).name
    cred2_name = cfg.account_cred_path(email2).name
    server_lists: dict[str, list[ServerAssignment]] = {
        cred1_name: [orphan_assign],
        cred2_name: [],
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
        ss_bin=cfg.ss_bin,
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
        lan_ip_fn=lambda: "192.0.2.20",
        test_llm_fn=lambda **_kw: LlmTestResult(reply="接口正常", ttft_s=0.42, tok_per_s=81.0),
        test_image_fn=lambda **_kw: ImageTestResult(width=64, height=48, elapsed_s=1.25),
        unassign_fn=fake_unassign,
        list_fn=fake_list,
        self_check_fn=lambda: None,
        export_keyring_fn=lambda: None,
        async_stop=False,
    )

    # Seed two isolated accounts: a1 (unmanaged + running LLM) and a2 (running ComfyUI image + not_serving ended)
    for em in (email, email2):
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

    # Seed ComfyUI image machine initially in `deploying` phase (to test auto-open logs + stay-open transition to `running`).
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
            phase="deploying",
            steps=(
                {"key": "install:comfyui", "state": "done", "progress": None},
                {"key": "download:qwen-image-2.1-uc", "state": "current", "progress": "已完成 4/7 份"},
            ),
            instances=(
                {
                    "entry_id": "qwen-image-2.1-uc",
                    "port": 8188,
                    "state": "downloading",
                    "error": None,
                    "busy": False,
                    "activity": None,
                    "view": None,
                },
            ),
            resources={
                "vram_used_gib": 0.0,
                "vram_total_gib": 96.0,
                "ram_used_gib": 14.0,
                "ram_total_gib": 180.0,
                "disk_used_gib": 36.0,
                "disk_total_gib": 235.0,
                "at": time.time(),
            },
            idle={"minutes": 30, "idle_seconds": None, "since": None, "kind": None},
            error=None,
            deterministic=False,
            release_reason=None,
            release_error=None,
        ),
    )
    deploy.append_log(mid_img, LogSource.agent, "agent", "实时生图部署日志行 1")

    srv = ManagerServer(app, host="127.0.0.1", port=0)
    srv.start()
    try:
        url = f"http://127.0.0.1:{srv.bound_port}/"
        cdp.navigate_and_wait_ready(url, DESKTOP_WIDTH)

        # 1. Initial hydration on unified `deploy` tab: presets + machines + auto-open deploying log + not_serving + no machine rate
        health = cdp.eval_js(_DOM_HEALTH_JS)
        _assert_health("live-init", health, cdp.console_errors, cdp.page_errors)
        has_um = cdp.eval_js('!document.getElementById("unmanaged").hidden && document.querySelectorAll(".unmanaged-row").length === 1')
        if not has_um:
            raise AssertionError("live-init: unmanaged row not rendered")
        if cdp.eval_js('document.querySelectorAll("#deploy .plist-item").length < 2 || document.querySelectorAll("#deploy .machine").length < 3'):
            raise AssertionError("live-init: deploy page must render presets and machines on the same tab")
        machine_meta = cdp.eval_js('document.querySelector(".machine-meta").textContent')
        if "/ 小时" in machine_meta or "/ 时" in machine_meta:
            raise AssertionError(f"live-init: per-machine hourly burn rate must not appear: {machine_meta!r}")
        if "未在服务超时自动释放" not in cdp.eval_js('document.getElementById("deploy").textContent'):
            raise AssertionError("live-init: deploy page missing not_serving label")

        # 2. Deploying machine auto-opens log and fetches real log without clicking; stays open when transitioning to running!
        cdp.wait_until(
            f'document.querySelector(\'#m-{mid_img} details[data-slot="log-details"]\').open && document.querySelector(\'#m-{mid_img} [data-slot="log-pre"]\').textContent.includes("实时生图部署日志行 1")',
            desc="deploying machine auto-opened log and fetched live lines",
        )
        if cdp.eval_js(f'document.querySelector(\'#m-{mid} details[data-slot="log-details"]\').open'):
            raise AssertionError("live-init: already-running LLM machine log should remain closed initially")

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
                    "at": time.time(),
                },
                idle={"minutes": 30, "idle_seconds": 60.0, "since": time.time() - 60.0, "kind": "serving_idle"},
                error=None,
                deterministic=False,
                release_reason=None,
                release_error=None,
            ),
        )
        cdp.wait_until(
            f'document.querySelector(\'#m-{mid_img}\').textContent.includes("计算后端 eager（慢路径）") && document.querySelector(\'#m-{mid_img}\').textContent.includes("已出图 3 张")',
            desc="image machine transitioned to running with eager backend & images_done",
        )
        if not cdp.eval_js(f'document.querySelector(\'#m-{mid_img} details[data-slot="log-details"]\').open'):
            raise AssertionError("auto-opened log must stay open when machine transitions from deploying to running")
        eager_warn = cdp.eval_js(
            f'document.querySelector(\'#m-{mid_img} [data-slot="inst-backend"]\').classList.contains("tag-warn")'
        )
        if not eager_warn:
            raise AssertionError("live-init: non-cuda compute_backend must have tag-warn class")

        # 3. Tab persistence across URL hash reload + legacy hash redirect
        cdp.select_tab("accounts")
        if cdp.eval_js("location.hash") != "#tab=accounts":
            raise AssertionError(f"expected #tab=accounts, got {cdp.eval_js('location.hash')!r}")
        cdp.reload_and_wait_ready(DESKTOP_WIDTH)
        if cdp.eval_js('document.getElementById("accounts").hidden') or cdp.eval_js("location.hash") != "#tab=accounts":
            raise AssertionError("URL hash #tab=accounts did not persist on reload")
        cdp.select_tab("deploy")

        # 4. On-demand log polling when <details> opens (+ single-line log-span check)
        cdp.eval_js(f'document.querySelector(\'#m-{mid} details[data-slot="log-details"] summary\').click()')
        cdp.wait_until(
            f'document.querySelector(\'#m-{mid} [data-slot="log-pre"]\').textContent.includes("实时接线测试日志行 1")',
            desc="on-demand machine log line",
        )
        log_time_display = cdp.eval_js(f'getComputedStyle(document.querySelector(\'#m-{mid} [data-slot="log-time"]\')).display')
        if log_time_display != "inline":
            raise AssertionError(f"log-time span must stay inline (got display={log_time_display!r})")

        # 5. Unmanaged release -> 502 upstream inline error on deploy tab + screenshot
        cdp.eval_js('document.querySelector(\'[data-action="release-unmanaged"]\').click()')
        cdp.wait_until(
            '!document.querySelector(\'[data-slot="um-error"]\').hidden && document.querySelector(\'[data-slot="um-error"]\').textContent.includes("google 502 boom") && !document.querySelector(\'[data-action="release-unmanaged"]\').disabled',
            desc="unmanaged 502 inline error",
        )
        shot_502 = out_dir / "shot-unmanaged-502.png"
        w502, h502 = cdp.screenshot(shot_502, DESKTOP_WIDTH)

        # 6. Unmanaged release -> 200 {released: true} immediate refresh removes row
        unmanaged_fail[0] = False
        cdp.eval_js('document.querySelector(\'[data-action="release-unmanaged"]\').click()')
        cdp.wait_until('document.getElementById("unmanaged").hidden', desc="unmanaged block hidden after 200")

        # 7. Machine idle update on deploy tab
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

        # 8. Gateway tab: key reveal + 3x toggle zero-shift check + regenerate + LLM & Image route tests
        cdp.select_tab("gateway")
        regen_left_0 = cdp.eval_js('document.querySelector(\'[data-action="regen-gw-key"]\').getBoundingClientRect().left')
        for _ in range(3):
            cdp.eval_js('document.querySelector(\'[data-action="toggle-gw-key"]\').click()')
            cdp.wait_until('document.querySelector(\'[data-action="toggle-gw-key"]\').textContent === "隐藏"', desc="gateway key shown")
            left_shown = cdp.eval_js('document.querySelector(\'[data-action="regen-gw-key"]\').getBoundingClientRect().left')
            if abs(left_shown - regen_left_0) > 0.5:
                raise AssertionError(f"gateway key show shifted regen button: {left_shown - regen_left_0}px")
            cdp.eval_js('document.querySelector(\'[data-action="toggle-gw-key"]\').click()')
            cdp.wait_until('document.querySelector(\'[data-action="toggle-gw-key"]\').textContent === "显示"', desc="gateway key hidden")
            left_hidden = cdp.eval_js('document.querySelector(\'[data-action="regen-gw-key"]\').getBoundingClientRect().left')
            if abs(left_hidden - regen_left_0) > 0.5:
                raise AssertionError(f"gateway key hide shifted regen button: {left_hidden - regen_left_0}px")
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

        # 9. Deploy tab presets section: new preset -> debounced check -> save -> detail selected -> 3x selection zero-shift -> delete
        cdp.select_tab("deploy")
        cdp.eval_js('document.querySelector(\'[data-slot="btn-new-preset"]\').click()')
        cdp.wait_until('!document.getElementById("preset-editor").hidden', desc="preset editor opened")
        cdp.eval_js(
            """(() => {
              const inp = document.querySelector('[data-slot="editor-name"]');
              inp.value = "新测试预设";
              inp.dispatchEvent(new Event("input", { bubbles: true }));
            })()"""
        )
        cdp.wait_until(
            '!document.querySelector(\'#preset-editor [data-slot="em-verdict"]\').hidden',
            desc="debounced /api/presets/check FitView",
        )
        cdp.eval_js('document.querySelector(\'[data-action="save-preset"]\').click()')
        cdp.wait_until(
            'document.getElementById("preset-editor").hidden && document.querySelector(\'[data-slot="pd-name"]\').textContent === "新测试预设"',
            desc="saved preset selected in detail pane",
        )
        p_shifts = cdp.eval_js(_PRESET_SWITCH_SHIFT_JS)
        if p_shifts:
            raise AssertionError(f"live preset selection shifts: {p_shifts}")
        cdp.eval_js(
            """(() => {
              const item = [...document.querySelectorAll('#presets .plist-item')].find((x) => x.textContent.includes("新测试预设"));
              item.querySelector('.plist-btn').click();
            })()"""
        )
        cdp.wait_until('document.querySelector(\'[data-slot="pd-name"]\').textContent === "新测试预设"', desc="reselect new preset")
        cdp.eval_js('document.querySelector(\'[data-slot="preset-detail"] [data-action="delete-preset"]\').click()')
        cdp.wait_until(
            '!document.querySelector(\'[data-slot="presets-list"]\').textContent.includes("新测试预设")',
            desc="deleted preset removed",
        )

        # 10. Accounts tab: raise threshold to trigger real #todo item -> cross-tab jump from deploy to accounts -> restore threshold
        cdp.select_tab("accounts")
        cdp.eval_js(
            """(() => {
              const inp = document.querySelector('#acct-a1 [data-slot="threshold-input"]');
              inp.value = "150";
              inp.dispatchEvent(new Event("change", { bubbles: true }));
            })()"""
        )
        cdp.wait_until(
            '!document.querySelector(\'#acct-a1 [data-slot="threshold-input"]\').disabled && Number(document.querySelector(\'#acct-a1 [data-slot="threshold-input"]\').value) === 150',
            desc="threshold updated to 150",
        )
        cdp.select_tab("deploy")
        cdp.wait_until(
            'Boolean(document.querySelector(\'#todo a[href="#acct-a1"]\'))',
            desc="todo low_balance anchor rendered on deploy page",
        )
        cdp.eval_js('document.querySelector(\'#todo a[href="#acct-a1"]\').click()')
        cdp.wait_until(
            '!document.getElementById("accounts").hidden && location.hash === "#tab=accounts"',
            desc="cross-tab #todo click switched to accounts tab",
        )
        cdp.eval_js(
            """(() => {
              const inp = document.querySelector('#acct-a1 [data-slot="threshold-input"]');
              inp.value = "25";
              inp.dispatchEvent(new Event("change", { bubbles: true }));
            })()"""
        )
        cdp.wait_until(
            '!document.querySelector(\'#acct-a1 [data-slot="threshold-input"]\').disabled && Number(document.querySelector(\'#acct-a1 [data-slot="threshold-input"]\').value) === 25',
            desc="threshold restored to 25",
        )
        if app.accounts.get_config(email).threshold != 25.0:
            raise AssertionError("backend threshold did not update to 25.0")

        # 11. Catalog tab: reload catalog
        cdp.select_tab("catalog")
        cdp.eval_js('document.querySelector(\'[data-action="reload-catalog"]\').click()')
        cdp.wait_until('!document.querySelector(\'[data-action="reload-catalog"]\').disabled', desc="catalog reload completed")

        final_health = cdp.eval_js(_DOM_HEALTH_JS)
        _assert_health("live-final", final_health, cdp.console_errors, cdp.page_errors)
        return {
            "ok": True,
            "shot_unmanaged_502": str(shot_502),
            "shot_unmanaged_502_size": f"{w502}x{h502}",
            "console_errors": len(cdp.console_errors),
            "page_errors": len(cdp.page_errors),
            "checks": [
                "unified_deploy_presets_machines_and_not_serving",
                "auto_open_deploying_log_and_stay_open_on_running",
                "tab_hash_persistence_on_reload",
                "on_demand_machine_log",
                "unmanaged_release_502_inline_error",
                "unmanaged_release_200_immediate_refresh",
                "machine_idle_update",
                "gateway_key_reveal_3x_zero_shift_regen_llm_and_image_route_test",
                "preset_split_editor_check_create_select_zero_shift_delete",
                "cross_tab_todo_anchor_jump_and_account_threshold",
                "catalog_reload",
            ],
        }
    finally:
        srv.stop()


def main() -> int:
    _ensure_venv_if_needed()
    out_dir = PROJECT_ROOT / ".pp" / "tmp" / "ui"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_ui_shots_work"

    with _HeadlessChrome(work_dir) as cdp:
        fixture_records = run_fixture_shots(cdp, out_dir)
        live_summary = run_live_manager_wiring_check(cdp, work_dir, out_dir)

    print(f"[ui_shots] rendered {len(fixture_records)} fixture screenshots:")
    for rec in fixture_records:
        print(f"  - {rec['name']}: {rec['path']} ({rec['size']})")
    print(f"  - unmanaged-502 (live): {live_summary['shot_unmanaged_502']} ({live_summary['shot_unmanaged_502_size']})")
    print(
        f"[ui_shots] PASS - fixtures={len(fixture_records)} live_checks={len(live_summary['checks'])} "
        f"console_errors={live_summary['console_errors']} page_errors={live_summary['page_errors']} layout_shifts=0"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
