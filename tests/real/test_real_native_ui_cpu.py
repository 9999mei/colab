"""Zero-unit real check of the native ComfyUI interface in a real browser (A8).

A real manager is started the way production starts it (manager/__main__.py: app.startup without the
monitor, the page server, then the monitor), with Colab replaced by offline stand-ins (no account, no
network); the app's own ComfyUiListeners open the listener when startup publishes the image route. The
instance behind the route is a real local CPU ComfyUI (scripts/gate/comfy_cpu.py) reached through a real
AF_UNIX socket. Headless Chrome opens the manager page at 127.0.0.1 and at localhost, clicks 打开 ComfyUI,
and in the tab that opens checks the native frontend loads and a job queued from that page runs; the same
request and a WebSocket from the manager page's origin to the listener are refused and queue nothing.

Run: TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v tests.real.test_real_native_ui_cpu
"""

from __future__ import annotations

import json
import subprocess
import time
import unittest
from pathlib import Path
from typing import Any

from manager.colab_lib import CcuSnapshot
from manager.contract import AuthStatus, InstanceState, MachinePhase, PresetDraft, PresetMachineDraft
from manager.server import ManagerServer
from scripts.gate import comfy_cpu
from scripts.gate.ui_shots import DESKTOP_WIDTH, _CdpClient, _HeadlessChrome
from tests.real import build_real_app, isolated_real_dir, make_isolated_config
from tests.real.test_real_comfy_cpu import _http_call, _UnixToTcpBridge
from tests.real.test_real_video_cpu import _start_comfy_cpu, _stop_proc

ENTRY_ID = "qwen-image-2.1-uc"
ACCOUNT = "native-ui@example.test"
# Core nodes only: runs on CPU with no model file.
GRAPH = {
    "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0}},
    "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "rt_e"}},
}
LINK = '#generate [data-slot="gen-models"] .panel-head a'


class TestRealNativeUiCpu(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        missing = comfy_cpu.missing()
        if missing is not None:
            raise unittest.SkipTest(missing)

    def test_native_interface_from_both_hostnames(self) -> None:
        with isolated_real_dir("native-ui") as work:
            comfy_proc: subprocess.Popen[Any] | None = None
            bridge: _UnixToTcpBridge | None = None
            app: Any = None
            srv: ManagerServer | None = None
            try:
                io = work / "io"
                comfy_proc, comfy_port = _start_comfy_cpu(
                    base_dir=work / "base", models_dir=work / "models", user_dir=io / "user", input_dir=io / "input",
                    output_dir=io / "output", temp_dir=io / "temp", log_path=work / "comfy.log",
                )
                bridge = _UnixToTcpBridge(work / "c.sock", comfy_port)
                app, srv = build_real_app(make_isolated_config(work / "mgr"), offline=True)
                self._persist_running_image_machine(app, work / "c.sock")
                # manager/__main__.py: startup (listeners start, routes published), the page server, the monitor.
                app.startup(start_gateway=True, start_monitor=False)
                srv.start()
                app.monitor.start()
                comfy_ui = app.state().machines[0].instances[0].comfy_ui
                self.assertTrue(comfy_ui.allowed, comfy_ui)

                chrome = _HeadlessChrome(work / "chrome")
                with chrome as cdp:
                    for host in ("127.0.0.1", "localhost"):
                        with self.subTest(host=host):
                            self._check_host(cdp, chrome, host, srv.bound_port, comfy_ui.port, comfy_port, work)
            finally:
                if srv is not None:
                    srv.stop()
                if app is not None:
                    app.shutdown()
                if bridge is not None:
                    bridge.close()
                _stop_proc(comfy_proc)

    def _persist_running_image_machine(self, app: Any, sock: Path) -> None:
        """A machine as a finished deployment leaves it, persisted before startup publishes the routes."""
        app.accounts._store.update(lambda d: d.setdefault("accounts", {}).__setitem__(ACCOUNT, {"threshold": 0.0, "action": "remind"}))
        app.accounts.record_facts(ACCOUNT, auth=AuthStatus.ok, assignments=[], ccu=CcuSnapshot(100.0, 0.0, 0, frozenset({"G4"}), frozenset()))
        pid = app.presets.create(PresetDraft(name="原生界面", idle_minutes=30, machines=[
            PresetMachineDraft(account=ACCOUNT, gpu="G4", models=[ENTRY_ID])]))
        mid = app.deploy.start_preset(pid)[0]
        with app.deploy._lock:
            rec = app.deploy._machines[mid]
            rec.phase = MachinePhase.running
            rec.workflow_sha256 = {}
            rec.instances[0].state = InstanceState.ready
            rec.instances[0].forward_ready = True
            rec.instances[0].sock_path = str(sock)
            app.deploy._persist_locked()

    def _wait_native_loaded(self, native: _CdpClient, expected: str, host: str, work: Path) -> None:
        """The native frontend at the listener's address, its graph app and canvas up; fails with what it saw."""
        probe = """({ href: location.href, ready: document.readyState, title: document.title,
                      app: Boolean(window.app && window.app.graph), canvas: document.querySelectorAll("canvas").length,
                      text: (document.body ? document.body.innerText : "").slice(0, 300) })"""
        deadline = time.monotonic() + 90
        while True:
            seen = native.eval_js(probe)
            # the static page is titled "ComfyUI"; the frontend retitles it "<workflow> - ComfyUI" once a graph opens
            if seen["href"] == expected and seen["title"].endswith("ComfyUI") and seen["app"] and seen["canvas"]:
                return
            if time.monotonic() >= deadline:
                log = (work / "comfy.log").read_text(encoding="utf-8")[-2000:]
                self.fail(f"[{host}] native ComfyUI frontend did not load through the listener: {seen}; "
                          f"console errors {native.console_errors[-5:]}; page errors {native.page_errors[-3:]}\ncomfy.log tail:\n{log}")
            time.sleep(0.2)  # polling the page until the condition holds

    def _comfy_prompt_ids(self, comfy_port: int) -> set[str]:
        """Every prompt ComfyUI knows (queued, running, or done), asked directly."""
        st, raw = _http_call(comfy_port, "GET", "/queue", headers={})
        self.assertEqual(st, 200, raw)
        queue = json.loads(raw)
        ids = {item[1] for item in queue["queue_running"] + queue["queue_pending"]}
        st, raw = _http_call(comfy_port, "GET", "/history", headers={})
        self.assertEqual(st, 200, raw)
        return ids | set(json.loads(raw))

    def _check_host(self, cdp: _CdpClient, chrome: _HeadlessChrome, host: str, port: int, listener_port: int,
                    comfy_port: int, work: Path) -> None:
        cdp.navigate_and_wait_ready(f"http://{host}:{port}/#tab=generate", DESKTOP_WIDTH)
        expected = f"http://{host}:{listener_port}/"
        link = cdp.wait_until(f"(document.querySelector({json.dumps(LINK)}) || {{}}).href", desc=f"[{host}] 打开 ComfyUI link")
        self.assertEqual(link, expected)

        before = {t["id"] for t in chrome.page_targets()}
        cdp.eval_js(f"document.querySelector({json.dumps(LINK)}).click()", user_gesture=True)
        deadline = time.monotonic() + 15
        while not (opened := [t for t in chrome.page_targets() if t["id"] not in before]):
            self.assertLess(time.monotonic(), deadline, f"[{host}] 打开 ComfyUI opened no tab")
            time.sleep(0.05)  # waiting for the browser to create the tab
        native = _CdpClient(opened[0]["webSocketDebuggerUrl"])
        try:
            native.call("Page.enable")
            native.call("Runtime.enable")
            self._wait_native_loaded(native, expected, host, work)
            queued = native.eval_js(
                f"""(async () => {{
                  const r = await fetch("/prompt", {{ method: "POST", headers: {{ "Content-Type": "application/json" }},
                                                      body: JSON.stringify({{ prompt: {json.dumps(GRAPH)}, client_id: "rt-e-native" }}) }});
                  return {{ status: r.status, body: await r.json() }};
                }})()"""
            )
            self.assertEqual(queued["status"], 200, queued)
            prompt_id = queued["body"]["prompt_id"]
            outcome = native.wait_until(
                f"""(async () => {{
                  const h = await (await fetch("/history/{prompt_id}")).json();
                  const e = h[{json.dumps(prompt_id)}];
                  return e && e.status ? e.status.status_str : null;  // history holds a prompt once it has finished
                }})()""",
                timeout=120.0, desc=f"[{host}] job queued from the native page finished",
            )
            self.assertEqual(outcome, "success", (work / "comfy.log").read_text(encoding="utf-8")[-3000:])
        finally:
            native.close()
            chrome.close_target(opened[0]["id"])

        known = self._comfy_prompt_ids(comfy_port)
        refused = cdp.eval_js(
            f"""(async () => {{
              await fetch({json.dumps(expected + "prompt")}, {{ method: "POST", mode: "no-cors", headers: {{ "Content-Type": "text/plain" }},
                                                                body: JSON.stringify({{ prompt: {json.dumps(GRAPH)}, client_id: "rt-e-foreign" }}) }});
              return await new Promise((resolve) => {{
                const ws = new WebSocket({json.dumps(f"ws://{host}:{listener_port}/ws?clientId=rt-e-foreign")});
                ws.onopen = () => {{ ws.close(); resolve("open"); }};
                ws.onerror = () => resolve("refused");
              }});
            }})()"""
        )
        self.assertEqual(refused, "refused", f"[{host}] a WebSocket from the manager page's origin reached the instance")
        self.assertEqual(self._comfy_prompt_ids(comfy_port), known, f"[{host}] a POST from the manager page's origin queued a job")


if __name__ == "__main__":
    unittest.main()
