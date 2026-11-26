"""Zero-unit real chain of 局域网访问管理页 (A8) in a real browser through this machine's private address.

A real manager is started the way production starts it (manager/__main__.py: app.startup without the monitor,
the page server, then the monitor), with Colab replaced by offline stand-ins. The instance behind its image
route is a real local CPU ComfyUI loading the real `colab_routers` package and the test-only stand-ins of the
heavy model nodes (tests/real/test_real_image_cpu.py), reached through a real AF_UNIX socket.

Headless Chrome ticks 局域网访问管理页 on the page at 127.0.0.1 and reads the LAN URL it shows; then, at that
private address: the page loads without a script error, one generation runs from the 生成 page (schema, upload,
submit, event stream, job list, media), and the native ComfyUI interface opens and runs a job; finally the switch
is turned off from the LAN page: the answer arrives, every open LAN connection (page port and native listener)
is closed and new ones get nothing, and a job accepted before the switch still finishes. It fails, not skips,
when the machine has no private IPv4 address. Its own module: the paid runs' zero-unit precondition
(test_real_native_ui_cpu and the others) does not depend on a private address.

Run: TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v tests.real.test_real_lan_cpu
"""

from __future__ import annotations

import json
import time
import unittest
from typing import Any

from manager.server import ManagerServer
from scripts.gate import comfy_cpu
from scripts.gate.ui_shots import DESKTOP_WIDTH, _HeadlessChrome
from tests.fixtures.lan import RawClient, private_ip
from tests.real import build_real_app, isolated_real_dir, make_isolated_config, persist_running_machine, say
from tests.real.generate_page import run_generation
from tests.real.native_ui import check_native_interface
from tests.real.test_real_comfy_cpu import _http_call, _make_solid_rgb_png, _UnixToTcpBridge
from tests.real.test_real_image_cpu import ENTRY_ID, start_stand_in_image_instance
from tests.real.test_real_video_cpu import StandInInstance, _stop_proc

ACCOUNT = "lan@example.test"
SERVED_NAME = "qwen-image-2.1"
SWITCH = '[data-slot="pa-switch"]'


class TestRealLanCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        missing = comfy_cpu.missing()
        if missing is not None:
            raise unittest.SkipTest(missing)

    def test_lan_page_generation_native_interface_and_switching_off(self) -> None:
        ip = private_ip()  # fails, not skips, without one
        with isolated_real_dir("lan-cpu") as work:
            stand_in: StandInInstance | None = None
            bridge: _UnixToTcpBridge | None = None
            app: Any = None
            srv: ManagerServer | None = None
            try:
                stand_in = start_stand_in_image_instance(work)
                bridge = _UnixToTcpBridge(work / "c.sock", stand_in.port)
                app, srv = build_real_app(make_isolated_config(work / "mgr"), offline=True)
                mid = persist_running_machine(app, ACCOUNT, {ENTRY_ID: work / "c.sock"})
                app.startup(start_gateway=True, start_monitor=False)
                srv.start()
                app.monitor.start()
                port = srv.bound_port
                listener_port = app.state().machines[0].instances[0].comfy_ui.port
                self.assertIsNotNone(listener_port)
                lan_page = f"http://{ip}:{port}"
                image = work / "ref.png"
                image.write_bytes(_make_solid_rgb_png(320, 180, (40, 120, 200)))
                diagnostics = lambda: "ComfyUI log tail:\n" + stand_in.log_path.read_text(encoding="utf-8")[-3000:]  # noqa: E731

                chrome = _HeadlessChrome(work / "chrome")
                with chrome as cdp:
                    # 1. At 127.0.0.1: tick 局域网访问管理页; the page shows the private address with the page port.
                    cdp.navigate_and_wait_ready(f"http://127.0.0.1:{port}/?visit=lan-on#tab=gateway", DESKTOP_WIDTH)
                    cdp.eval_js(f"document.querySelector({json.dumps(SWITCH)}).click()")
                    shown = cdp.wait_until(
                        '(() => { const l = document.querySelector(\'[data-slot="pa-url-line"]\'); '
                        'return l.hidden ? null : document.querySelector(\'[data-slot="pa-url"]\').textContent; })()',
                        desc="LAN URL shown after ticking the switch",
                    )
                    self.assertEqual(shown, lan_page)
                    say(f"[LAN 1/4] switched on at 127.0.0.1; the page shows the LAN URL with port {port}")

                    # 2. At the private address: the page loads with no script error.
                    cdp.navigate_and_wait_ready(f"{lan_page}/?visit=lan-page#tab=running", DESKTOP_WIDTH)
                    cdp.wait_until('Boolean(document.querySelector(".nav-item[data-tab]"))', desc="page rendered at the LAN URL")
                    self.assertEqual((cdp.console_errors, cdp.page_errors), ([], []))
                    say("[LAN 2/4] the page loads at the LAN URL without a script error")

                    # 3. One generation through the 生成 page, then the native interface, both at the LAN URL.
                    result = run_generation(
                        cdp, page_url=lan_page, served_name=SERVED_NAME, prompt="雨后江南古镇", image=image
                    )
                    self.assertTrue(result["img"].startswith(f"/api/generate/{mid}/{ENTRY_ID}/media?"), result)
                    self.assertGreaterEqual(result["recent"], 1, result)
                    self.assertTrue(any(u.startswith(f"ws://{ip}:{port}/api/generate/") for u in result["ws"]["urls"]), result["ws"])
                    self.assertIn("execution_success", result["ws"]["types"], result["ws"])
                    self.assertEqual((cdp.console_errors, cdp.page_errors), ([], []))
                    say("[LAN 3/4] generation done on the LAN page: upload, submit, event stream, job list, media image")
                    check_native_interface(
                        cdp, chrome, host=ip, page_port=port, listener_port=listener_port,
                        prompt_ids=lambda: self._comfy_prompt_ids(stand_in.port), diagnostics=diagnostics,
                    )
                    say("[LAN 3/4] native ComfyUI interface loaded and ran a job at the LAN address")

                    # 4. Switch off from the LAN page: answered, then every LAN connection is closed.
                    page_conn, native_conn = RawClient(ip, port), RawClient(ip, listener_port)
                    self.addCleanup(page_conn.close)
                    self.addCleanup(native_conn.close)
                    self.assertEqual(page_conn.get("/api/ping")[0], 200)  # type: ignore[index]
                    self.assertEqual(native_conn.get("/")[0], 200)  # type: ignore[index]
                    accepted = self._submit_through_loopback(port, mid)
                    cdp.navigate_and_wait_ready(f"{lan_page}/?visit=lan-off#tab=gateway", DESKTOP_WIDTH)
                    cdp.wait_until(f"document.querySelector({json.dumps(SWITCH)}).checked", desc="switch drawn on at the LAN page")
                    cdp.eval_js(f"document.querySelector({json.dumps(SWITCH)}).click()")
                    cdp.wait_until(
                        f'!document.querySelector({json.dumps(SWITCH)}).checked && !document.querySelector({json.dumps(SWITCH)}).disabled'
                        ' && document.querySelector(\'[data-slot="pa-error"]\').hidden',
                        desc="the LAN page drew the manager's answer (off)",
                    )
                    self.assertTrue(page_conn.ended_by_server(), "an open LAN connection to the page outlived the switch")
                    self.assertTrue(native_conn.ended_by_server(), "an open LAN connection to the native listener outlived the switch")
                    for after_port, path in ((port, "/api/ping"), (listener_port, "/")):
                        after = RawClient(ip, after_port)
                        self.addCleanup(after.close)
                        self.assertIsNone(after.get(path), f"a new LAN connection to port {after_port} was answered")
                    self.assertFalse(app.page_access.enabled())
                    self._wait_finished(stand_in.port, accepted)
                    say("[LAN 4/4] switched off from the LAN page: answered, LAN connections closed, the accepted job finished")
            finally:
                if srv is not None:
                    srv.stop()
                if app is not None:
                    app.shutdown()
                if bridge is not None:
                    bridge.close()
                _stop_proc(stand_in.proc if stand_in is not None else None)

    def _submit_through_loopback(self, port: int, mid: str) -> str:
        """A job accepted before the switch: a text-to-image submit through the manager on loopback."""
        page = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}", "Content-Type": "application/json"}
        base = f"/api/generate/{mid}/{ENTRY_ID}"
        st, raw = _http_call(port, "GET", base + "/schema", headers=page)
        self.assertEqual(st, 200, raw)
        params = {p["name"]: ([] if p["type"] == "media" else p["default"]) for p in json.loads(raw)["params"]}
        body = json.dumps({"client_id": "lan-accepted", "params": {**params, "prompt": "开关前已接受的任务", "steps": 3}}).encode()
        st, raw = _http_call(port, "POST", base + "/jobs", headers=page, body=body, timeout=60)
        self.assertEqual(st, 200, raw)
        return str(json.loads(raw)["prompt_id"])

    def _comfy_prompt_ids(self, comfy_port: int) -> set[str]:
        """Every prompt ComfyUI knows (queued, running, or done), asked directly."""
        st, raw = _http_call(comfy_port, "GET", "/queue", headers={})
        self.assertEqual(st, 200, raw)
        queue = json.loads(raw)
        ids = {item[1] for item in queue["queue_running"] + queue["queue_pending"]}
        st, raw = _http_call(comfy_port, "GET", "/history", headers={})
        self.assertEqual(st, 200, raw)
        return ids | set(json.loads(raw))

    def _wait_finished(self, comfy_port: int, prompt_id: str, timeout_s: float = 600.0) -> None:
        deadline = time.monotonic() + timeout_s
        while True:
            st, raw = _http_call(comfy_port, "GET", f"/history/{prompt_id}", headers={})
            entry = json.loads(raw).get(prompt_id) if st == 200 else None
            if entry and entry.get("status", {}).get("status_str"):
                self.assertEqual(entry["status"]["status_str"], "success", entry["status"])
                return
            if time.monotonic() >= deadline:
                raise AssertionError(f"the job accepted before the switch did not finish within {timeout_s:.0f} s")
            time.sleep(0.5)  # polling ComfyUI's history for a CPU run that takes minutes


if __name__ == "__main__":
    unittest.main()
