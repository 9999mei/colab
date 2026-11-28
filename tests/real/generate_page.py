"""One generation driven through the 生成 page in a real browser against a real manager (zero-unit real tests).

Opens the page at `page_url` on the 云 GPU side, picks the instance from the model menu, fills the composer's
prompt, uploads a reference image through the page's own file input, submits with 生成, and waits until the
结果 view shows 完成 with the image loaded from the manager's media address. The page's event stream is
observed from inside the page (a wrapper on WebSocket installed before the page loads), so the check proves
the stream delivered ComfyUI's events, not only that the job list caught up. Selectors and the result probe are the screenshot tool's
(scripts/gate/ui_shots_generate.py). Failures raise AssertionError with what was seen.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from scripts.gate.ui_shots import DESKTOP_WIDTH, _CdpClient
from scripts.gate.ui_shots_generate import _RESULT_JS, MODEL_BTN, PARAMS, PROMPT, RECENT, ROWS, SUBMIT

# The 生成 page keeps its connection side per tab; a cloud instance is listed on the 云 GPU side.
_CLOUD_SIDE = 'sessionStorage.setItem("colab.generate.conn", "cloud");'

# Records the page's WebSocket URLs and the type of every JSON frame they deliver.
_WS_OBSERVER = """(() => {
  const Native = window.WebSocket;
  window.__wsSeen = { urls: [], types: [] };
  function Observed(url, protocols) {
    const ws = protocols === undefined ? new Native(url) : new Native(url, protocols);
    window.__wsSeen.urls.push(String(url));
    ws.addEventListener("message", (ev) => {
      try { window.__wsSeen.types.push(JSON.parse(ev.data).type); } catch (_e) { /* binary preview frames */ }
    });
    return ws;
  }
  Observed.prototype = Native.prototype;
  for (const k of ["CONNECTING", "OPEN", "CLOSING", "CLOSED"]) Observed[k] = Native[k];
  window.WebSocket = Observed;
})();"""


def run_generation(
    cdp: _CdpClient,
    *,
    page_url: str,
    served_name: str,
    prompt: str,
    image: Path,
    media_param: str = "images",
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """The finished result as the page shows it, plus `ws` (URLs and frame types the page's stream received)."""
    observer = cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": _CLOUD_SIDE + _WS_OBSERVER})["identifier"]
    try:
        # No sessionStorage reset here: the page may already have opened its stream under the stored id, and a
        # submit under a new id would name a stream that does not exist.
        cdp.navigate_and_wait_ready(f"{page_url}/?visit=lan-generate#tab=generate", DESKTOP_WIDTH)
        cdp.wait_until(f"Boolean(document.querySelector({json.dumps(MODEL_BTN)}))", desc="生成 model button")
        cdp.eval_js(f"document.querySelector({json.dumps(MODEL_BTN)}).click()")
        cdp.wait_until(f"document.querySelectorAll({json.dumps(ROWS)}).length > 0", desc="生成 model menu rows")
        picked = cdp.eval_js(
            f"""(() => {{
              const row = [...document.querySelectorAll({json.dumps(ROWS)})]
                .find((r) => (r.querySelector("code") || {{}}).textContent === {json.dumps(served_name)});
              if (row) row.click();
              return Boolean(row);
            }})()"""
        )
        if not picked:
            raise AssertionError(f"the 生成 model menu has no row for {served_name!r}")
        cdp.wait_until(
            f"Boolean(document.querySelector({json.dumps(SUBMIT)}) && document.querySelector({json.dumps(PROMPT)}))",
            desc="生成 composer",
        )
        cdp.eval_js(
            f"""(() => {{
              const t = document.querySelector({json.dumps(PROMPT)});
              t.value = {json.dumps(prompt)};
              t.dispatchEvent(new Event("input", {{ bubbles: true }}));
            }})()"""
        )
        root = cdp.call("DOM.getDocument", {"depth": 0})["root"]["nodeId"]
        selector = f'{PARAMS} .g-att-tray[data-media="{media_param}"] input[type="file"]'
        node = cdp.call("DOM.querySelector", {"nodeId": root, "selector": selector})
        if not node.get("nodeId"):
            raise AssertionError(f"the 生成 composer has no file input for {media_param!r}")
        cdp.call("DOM.setFileInputFiles", {"nodeId": node["nodeId"], "files": [str(image)]})
        cdp.wait_until(
            f"""(() => {{
              const p = document.querySelector({json.dumps(PARAMS)});
              const chips = [...p.querySelectorAll(".g-att")];
              return chips.some((c) => (c.dataset.tip || "").includes({json.dumps(image.name)})) &&
                     !p.querySelector(".g-att.is-uploading") &&
                     !document.querySelector({json.dumps(SUBMIT)}).disabled;
            }})()""",
            timeout=60.0,
            desc="reference image uploaded through the page",
        )
        cdp.eval_js(f"document.querySelector({json.dumps(SUBMIT)}).click()")
        deadline = time.monotonic() + timeout_s
        view: dict[str, Any] | None = None
        while True:
            view = cdp.eval_js(_RESULT_JS)
            if view and view["error"]:
                raise AssertionError(f"the generation failed on the page: {view}")
            if view and view["tag"] == "完成" and view["img"]:
                break
            if time.monotonic() >= deadline:
                raise AssertionError(f"the generation did not finish on the page within {timeout_s:.0f} s: {view}")
            time.sleep(0.2)  # a CPU run takes minutes; the page is polled, not waited on for a fixed time
        recent = cdp.eval_js(f"document.querySelectorAll({json.dumps(RECENT)}).length")
        ws = cdp.eval_js("window.__wsSeen")
        return {**view, "recent": recent, "ws": ws}
    finally:
        cdp.call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": observer})
