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
import unittest
from typing import Any

from manager.server import ManagerServer
from scripts.gate import comfy_cpu
from scripts.gate.ui_shots import _HeadlessChrome
from tests.real import build_real_app, isolated_real_dir, make_isolated_config, persist_running_machine
from tests.real.native_ui import check_native_interface
from tests.real.test_real_comfy_cpu import _http_call, _UnixToTcpBridge
from tests.real.test_real_video_cpu import _start_comfy_cpu, _stop_proc

ENTRY_ID = "qwen-image-2.1-uc"
ACCOUNT = "native-ui@example.test"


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
                persist_running_machine(app, ACCOUNT, {ENTRY_ID: work / "c.sock"})  # before startup, which publishes the routes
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
                            check_native_interface(
                                cdp, chrome, host=host, page_port=srv.bound_port, listener_port=comfy_ui.port,
                                prompt_ids=lambda: self._comfy_prompt_ids(comfy_port),
                                diagnostics=lambda: "comfy.log tail:\n" + (work / "comfy.log").read_text(encoding="utf-8")[-2000:],
                            )
            finally:
                if srv is not None:
                    srv.stop()
                if app is not None:
                    app.shutdown()
                if bridge is not None:
                    bridge.close()
                _stop_proc(comfy_proc)

    def _comfy_prompt_ids(self, comfy_port: int) -> set[str]:
        """Every prompt ComfyUI knows (queued, running, or done), asked directly."""
        st, raw = _http_call(comfy_port, "GET", "/queue", headers={})
        self.assertEqual(st, 200, raw)
        queue = json.loads(raw)
        ids = {item[1] for item in queue["queue_running"] + queue["queue_pending"]}
        st, raw = _http_call(comfy_port, "GET", "/history", headers={})
        self.assertEqual(st, 200, raw)
        return ids | set(json.loads(raw))


if __name__ == "__main__":
    unittest.main()
