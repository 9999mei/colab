"""Generations driven through the 生成 page in a real browser against a real manager (zero-unit real tests).

run_generation: opens the page at `page_url` on the 云 GPU side, picks the instance from the model menu, fills the
composer's prompt, uploads a reference image through the page's own file input, submits with 生成, and waits until
the 结果 view shows 完成 with the image loaded from the manager's media address. The page's event stream is observed
from inside the page (a wrapper on WebSocket installed before the page loads), so the check proves the stream
delivered ComfyUI's events, not only that the job list caught up.

run_base_and_compare: the v7 scenario (two images, the 底图 mark, reordering, the corner keys writing the model's tags
into the prompt, a generation that goes from its progress card straight to the picture, and the full-screen viewer's
compare against each input and against an older record). It returns what the page showed; the caller compares it
with the records the manager answers.

Selectors, the result probe and the end-card recorder are the screenshot tool's (scripts/gate/ui_shots_generate.py).
Failures of the page's own steps raise AssertionError (or TimeoutError) with what was seen.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from scripts.gate.ui_shots import DESKTOP_WIDTH, _CdpClient
from scripts.gate.ui_shots_generate import (
    _RESULT_JS,
    END_CARD_SEEN_JS,
    END_CARD_START_JS,
    LAYER,
    MODEL_BTN,
    PARAMS,
    PROMPT,
    RECENT,
    ROWS,
    SUBMIT,
    VIEWER,
)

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

# The thumbnails of the images tray as drawn: their tip (number, file name, …), base mark, ring and insert key.
_TRAY = f'{PARAMS} .g-att-tray[data-media="images"]'
_CHIPS_JS = f"""(() => [...document.querySelectorAll({json.dumps(_TRAY + " .g-att-chips > .g-att")})].map((c) => {{
  const key = c.querySelector(".g-att-ins");
  return {{ tip: c.dataset.tip || "", base: Boolean(c.querySelector(".g-att-base")), ring: c.classList.contains("is-first"),
           insert: key ? key.getAttribute("aria-label") : null }};
}}))()"""
_USAGE_JS = f"(() => {{ const u = document.querySelector({json.dumps(_TRAY + ' .g-att-tip')}); return u && !u.hidden ? u.textContent : null; }})()"
# The viewer as shown: its title and place, compare's toggle, the left (input) image, the divider, the picker, the foot.
_VIEW_JS = f"""(() => {{
  const v = document.querySelector({json.dumps(VIEWER)});
  if (!v || v.hidden) return null;
  const q = (s) => v.querySelector(s);
  const toggle = q('button[aria-label="对比"]');
  const left = q(".g-vw-in:not([hidden]) img");
  const line = q(".g-vw-stage > .g-vs-line");
  const pick = q(".g-vw-tagbtn");
  const result = q(".g-vw-img");
  return {{
    title: q(".g-vw-title").textContent, count: q(".g-vw-count").textContent,
    result: result && result.complete && result.naturalWidth > 0 ? [result.naturalWidth, result.naturalHeight] : null,
    pressed: toggle.getAttribute("aria-pressed"), disabled: toggle.getAttribute("aria-disabled"), tip: toggle.dataset.tip,
    frameCmp: q(".g-vw-frame").classList.contains("is-cmp"),
    left: left && left.complete && left.naturalWidth > 0 ? {{ src: left.getAttribute("src"), size: [left.naturalWidth, left.naturalHeight], fit: getComputedStyle(left).objectFit }} : null,
    line: line && !line.hidden ? parseFloat(line.style.left) : null,
    pick: pick && !pick.hidden ? pick.textContent : null,
    foot: q(".g-vw-foot .g-num").textContent,
  }};
}})()"""


def _open_composer(cdp: _CdpClient, page_url: str, served_name: str, visit: str) -> None:
    """The 生成 tab at `page_url` with `served_name` picked from the model menu and its composer drawn."""
    cdp.navigate_and_wait_ready(f"{page_url}/?visit={visit}#tab=generate", DESKTOP_WIDTH)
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


def _upload(cdp: _CdpClient, images: list[Path], media_param: str) -> None:
    """The files go in through the composer's own file input, in order; returns once all are uploaded and 生成 is usable."""
    root = cdp.call("DOM.getDocument", {"depth": 0})["root"]["nodeId"]
    selector = f'{PARAMS} .g-att-tray[data-media="{media_param}"] input[type="file"]'
    node = cdp.call("DOM.querySelector", {"nodeId": root, "selector": selector})
    if not node.get("nodeId"):
        raise AssertionError(f"the 生成 composer has no file input for {media_param!r}")
    cdp.call("DOM.setFileInputFiles", {"nodeId": node["nodeId"], "files": [str(p) for p in images]})
    cdp.wait_until(
        f"""(() => {{
          const p = document.querySelector({json.dumps(PARAMS)});
          const tips = [...p.querySelectorAll(".g-att")].map((c) => c.dataset.tip || "");
          return {json.dumps([p.name for p in images])}.every((n) => tips.some((t) => t.includes(n))) &&
                 !p.querySelector(".g-att.is-uploading") &&
                 !document.querySelector({json.dumps(SUBMIT)}).disabled;
        }})()""",
        timeout=60.0,
        desc="reference images uploaded through the page",
    )


def _wait_result(cdp: _CdpClient, timeout_s: float) -> dict[str, Any]:
    """The 结果 view once it shows 完成 with the image loaded; a failed job raises with what the page showed."""
    deadline = time.monotonic() + timeout_s
    while True:
        view = cdp.eval_js(_RESULT_JS)
        if view and view["error"]:
            raise AssertionError(f"the generation failed on the page: {view}")
        if view and view["tag"] == "完成" and view["img"]:
            return view
        if time.monotonic() >= deadline:
            raise AssertionError(f"the generation did not finish on the page within {timeout_s:.0f} s: {view}")
        time.sleep(0.2)  # a CPU run takes minutes; the page is polled, not waited on for a fixed time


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
        _open_composer(cdp, page_url, served_name, "lan-generate")
        cdp.eval_js(
            f"""(() => {{
              const t = document.querySelector({json.dumps(PROMPT)});
              t.value = {json.dumps(prompt)};
              t.dispatchEvent(new Event("input", {{ bubbles: true }}));
            }})()"""
        )
        _upload(cdp, [image], media_param)
        cdp.eval_js(f"document.querySelector({json.dumps(SUBMIT)}).click()")
        view = _wait_result(cdp, timeout_s)
        recent = cdp.eval_js(f"document.querySelectorAll({json.dumps(RECENT)}).length")
        ws = cdp.eval_js("window.__wsSeen")
        return {**view, "recent": recent, "ws": ws}
    finally:
        cdp.call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": observer})


def _center(cdp: _CdpClient, selector: str) -> tuple[float, float]:
    box = cdp.eval_js(f"(() => {{ const e = document.querySelector({json.dumps(selector)}); if (!e) return null; const r = e.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }})()")
    if box is None:
        raise AssertionError(f"the page has no {selector}")
    return box[0], box[1]


def _mouse_click(cdp: _CdpClient, selector: str) -> None:
    """A real mouse click (move, press, release) at the middle of `selector`."""
    x, y = _center(cdp, selector)
    cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
    cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
    cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x, "y": y, "button": "left", "clickCount": 1})


# key -> (code, Windows virtual key code) for the keys the scenario presses
_KEYS = {"ArrowLeft": ("ArrowLeft", 37), "ArrowRight": ("ArrowRight", 39), "]": ("BracketRight", 221)}


def _key(cdp: _CdpClient, key: str, *, alt: bool = False) -> None:
    """A real key press at the focused element."""
    code, vk = _KEYS[key]
    base = {"key": key, "code": code, "windowsVirtualKeyCode": vk, "modifiers": 1 if alt else 0}
    cdp.call("Input.dispatchKeyEvent", {"type": "keyDown", **base, **({"text": key} if len(key) == 1 else {})})
    cdp.call("Input.dispatchKeyEvent", {"type": "keyUp", **base})


def run_base_and_compare(
    cdp: _CdpClient, *, page_url: str, served_name: str, first: Path, second: Path, timeout_s: float = 600.0
) -> dict[str, Any]:
    """Scenario 9 on the page: `first` and `second` go in in that order; `second` is moved to the front with Alt + ←;
    the prompt is typed with both corner keys between the words; 生成 runs; the result opens full screen, 对比 goes on,
    the divider is dragged, ] switches to 图2, and → steps to the next (older) record with compare still on.

    Returns {chips, chips_moved, usage, prompt, seen (the stage layer's states from submit to the picture), result
    (its src), view_1 / view_2 / view_next (the viewer, see _VIEW_JS), line_moved (divider x before, after)}."""
    out: dict[str, Any] = {}
    side = cdp.call("Page.addScriptToEvaluateOnNewDocument", {"source": _CLOUD_SIDE})["identifier"]
    try:
        _open_composer(cdp, page_url, served_name, "v7-scenario")
        _upload(cdp, [first, second], "images")
        # the mark comes with the manager's preview: image 1 is the base in the edit mode (the default)
        out["chips"] = cdp.wait_until(f"(() => {{ const c = {_CHIPS_JS}; return c.length === 2 && c[0].base ? c : null; }})()", desc="the 底图 mark on chip 1")
        out["usage"] = cdp.eval_js(_USAGE_JS)
        chip = lambda n: f"{_TRAY} .g-att-chips > .g-att:nth-child({n})"  # noqa: E731
        cdp.eval_js(f"document.querySelector({json.dumps(chip(2))}).focus()")
        _key(cdp, "ArrowLeft", alt=True)
        out["chips_moved"] = cdp.wait_until(
            f"(() => {{ const c = {_CHIPS_JS}; return c.length === 2 && c[0].tip.includes({json.dumps(second.name)}) && c[0].base ? c : null; }})()",
            desc=f"{second.name} first after Alt + ←, with the 底图 mark",
        )

        cdp.eval_js(f"document.querySelector({json.dumps(PROMPT)}).focus()")
        for text, n in (("以", 1), ("为底图，参考", 2), ("的细节", None)):
            cdp.call("Input.insertText", {"text": text})
            if n is not None:
                _mouse_click(cdp, f"{chip(n)} .g-att-ins")
                cdp.wait_until(f"document.activeElement === document.querySelector({json.dumps(PROMPT)})", desc=f"the prompt focused again after chip {n}'s key")
        out["prompt"] = cdp.eval_js(f"document.querySelector({json.dumps(PROMPT)}).value")

        cdp.eval_js(END_CARD_START_JS)  # before 生成: the recorder runs through the whole progress card
        cdp.eval_js(f"document.querySelector({json.dumps(SUBMIT)}).click()")
        out["result"] = _wait_result(cdp, timeout_s)["img"]
        out["seen"] = cdp.eval_js(END_CARD_SEEN_JS)

        # full screen, then 对比 (it is usable once the record's detail, with its inputs, is read)
        cdp.eval_js(f"document.querySelector({json.dumps(LAYER + ' img.g-res-img')}).click()")
        toggle = f'{VIEWER} button[aria-label="对比"]'
        cdp.wait_until(f"(() => {{ const v = {_VIEW_JS}; return v && v.result && v.disabled === null; }})()", timeout=30.0, desc="the viewer with 对比 usable")
        _mouse_click(cdp, toggle)
        # the foot names the input's size once that image is drawn
        out["view_1"] = cdp.wait_until(
            f"(() => {{ const v = {_VIEW_JS}; return v && v.pressed === 'true' && v.left && v.line !== null && /图1 \\d+×\\d+/.test(v.foot) ? v : null; }})()",
            timeout=30.0, desc="compare on 图1",
        )
        # slide: a press on the divider and a move to the left drags it
        x, y = cdp.eval_js(f"(() => {{ const r = document.querySelector({json.dumps(VIEWER + ' .g-vw-stage > .g-vs-line')}).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }})()")
        cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x, "y": y})
        cdp.call("Input.dispatchMouseEvent", {"type": "mousePressed", "x": x, "y": y, "button": "left", "clickCount": 1})
        cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": x - 120, "y": y, "button": "left", "buttons": 1})
        cdp.call("Input.dispatchMouseEvent", {"type": "mouseReleased", "x": x - 120, "y": y, "button": "left", "clickCount": 1})
        out["line_moved"] = (out["view_1"]["line"], cdp.eval_js(f"({_VIEW_JS}).line"))
        _key(cdp, "]")
        out["view_2"] = cdp.wait_until(
            f"(() => {{ const v = {_VIEW_JS}; return v && v.pick && v.pick.startsWith('图2') && v.left && v.left.src !== {json.dumps(out['view_1']['left']['src'])} && /图2 \\d+×\\d+/.test(v.foot) ? v : null; }})()",
            timeout=30.0, desc="compare on 图2",
        )
        _key(cdp, "ArrowRight")
        out["view_next"] = cdp.wait_until(
            f"(() => {{ const v = {_VIEW_JS}; return v && v.count.startsWith('2 /') && v.pressed === 'true' && v.left && v.result && /图1 \\d+×\\d+/.test(v.foot) ? v : null; }})()",
            timeout=30.0, desc="the next record, compare still on, on its 图1",
        )
        return out
    finally:
        cdp.call("Page.removeScriptToEvaluateOnNewDocument", {"identifier": side})
