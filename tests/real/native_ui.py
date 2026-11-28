"""The native ComfyUI interface checked in a real browser (A8): the steps the zero-unit test runs against a
local CPU ComfyUI (test_real_native_ui_cpu.py) and the paid image test runs against the real instance.

From a manager page opened at `host`: 打开 ComfyUI points at the instance's listener on the same hostname
and opens it in a new tab; the native frontend loads there through the listener; a job queued from that
page (core nodes only, no model file) finishes with success; the same request and a WebSocket from the
manager page's origin are refused and queue nothing. Failures raise AssertionError with what was seen.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from scripts.gate.ui_shots import DESKTOP_WIDTH, _CdpClient, _HeadlessChrome
from scripts.gate.ui_shots_generate import COMFY

LINK = COMFY  # 打开 ComfyUI in the 生成 page's top bar (the screenshot tool's selector)
GRAPH = {
    "1": {"class_type": "EmptyImage", "inputs": {"width": 64, "height": 64, "batch_size": 1, "color": 0}},
    "2": {"class_type": "SaveImage", "inputs": {"images": ["1", 0], "filename_prefix": "native_ui"}},
}


def _wait_native_loaded(native: _CdpClient, expected: str, host: str, diagnostics: Callable[[], str]) -> None:
    """The native frontend at the listener's address, its graph app and canvas up; fails with what it saw."""
    probe = """({ href: location.href, title: document.title, app: Boolean(window.app && window.app.graph),
                  canvas: document.querySelectorAll("canvas").length,
                  text: (document.body ? document.body.innerText : "").slice(0, 300) })"""
    deadline = time.monotonic() + 90
    while True:
        seen = native.eval_js(probe)
        # the static page is titled "ComfyUI"; the frontend retitles it "<workflow> - ComfyUI" once a graph opens
        if seen["href"] == expected and seen["title"].endswith("ComfyUI") and seen["app"] and seen["canvas"]:
            return
        if time.monotonic() >= deadline:
            raise AssertionError(
                f"[{host}] native ComfyUI frontend did not load through the listener: {seen}; console errors "
                f"{native.console_errors[-5:]}; page errors {native.page_errors[-3:]}\n{diagnostics()}"
            )
        time.sleep(0.2)  # polling the page until the condition holds


def check_native_interface(
    cdp: _CdpClient,
    chrome: _HeadlessChrome,
    *,
    host: str,
    page_port: int,
    listener_port: int,
    prompt_ids: Callable[[], set[str]],
    job_timeout: float = 120.0,
    diagnostics: Callable[[], str] = lambda: "",
) -> None:
    """prompt_ids: every prompt the instance knows (queued, running, done), asked without the browser."""
    # A URL of its own: a tab already on the page's URL does not load it again for a new #fragment, so no
    # load event comes and navigate_and_wait_ready fails with TimeoutError after its 10 s wait (wait_event)
    # (the paid run's page step opens the same page first, in the same tab).
    cdp.navigate_and_wait_ready(f"http://{host}:{page_port}/?visit=native-ui#tab=generate", DESKTOP_WIDTH)
    expected = f"http://{host}:{listener_port}/"
    link = cdp.wait_until(f"(document.querySelector({json.dumps(LINK)}) || {{}}).href", desc=f"[{host}] 打开 ComfyUI link")
    if link != expected:
        raise AssertionError(f"[{host}] 打开 ComfyUI should point at {expected}, points at {link}")

    before = {t["id"] for t in chrome.page_targets()}
    cdp.eval_js(f"document.querySelector({json.dumps(LINK)}).click()", user_gesture=True)
    deadline = time.monotonic() + 15
    while not (opened := [t for t in chrome.page_targets() if t["id"] not in before]):
        if time.monotonic() >= deadline:
            raise AssertionError(f"[{host}] 打开 ComfyUI opened no tab")
        time.sleep(0.05)  # waiting for the browser to create the tab
    native = _CdpClient(opened[0]["webSocketDebuggerUrl"])
    try:
        native.call("Page.enable")
        native.call("Runtime.enable")
        _wait_native_loaded(native, expected, host, diagnostics)
        queued: dict[str, Any] = native.eval_js(
            f"""(async () => {{
              const r = await fetch("/prompt", {{ method: "POST", headers: {{ "Content-Type": "application/json" }},
                                                  body: JSON.stringify({{ prompt: {json.dumps(GRAPH)}, client_id: "native-ui-check" }}) }});
              return {{ status: r.status, body: await r.json() }};
            }})()"""
        )
        if queued["status"] != 200:
            raise AssertionError(f"[{host}] the native page could not queue a job: {queued}")
        prompt_id = queued["body"]["prompt_id"]
        outcome = native.wait_until(
            f"""(async () => {{
              const h = await (await fetch("/history/{prompt_id}")).json();
              const e = h[{json.dumps(prompt_id)}];
              return e && e.status ? e.status.status_str : null;  // history holds a prompt once it has finished
            }})()""",
            timeout=job_timeout, desc=f"[{host}] job queued from the native page finished",
        )
        if outcome != "success":
            raise AssertionError(f"[{host}] the job queued from the native page ended {outcome!r}\n{diagnostics()}")
    finally:
        native.close()
        chrome.close_target(opened[0]["id"])

    known = prompt_ids()
    refused = cdp.eval_js(
        f"""(async () => {{
          await fetch({json.dumps(expected + "prompt")}, {{ method: "POST", mode: "no-cors", headers: {{ "Content-Type": "text/plain" }},
                                                            body: JSON.stringify({{ prompt: {json.dumps(GRAPH)}, client_id: "native-ui-foreign" }}) }});
          return await new Promise((resolve) => {{
            const ws = new WebSocket({json.dumps(f"ws://{host}:{listener_port}/ws?clientId=native-ui-foreign")});
            ws.onopen = () => {{ ws.close(); resolve("open"); }};
            ws.onerror = () => resolve("refused");
          }});
        }})()"""
    )
    if refused != "refused":
        raise AssertionError(f"[{host}] a WebSocket from the manager page's origin reached the instance")
    if prompt_ids() != known:
        raise AssertionError(f"[{host}] a POST from the manager page's origin queued a job")
