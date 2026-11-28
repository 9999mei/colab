"""显存 checks of the 生成 page: the local connection's GPU memory in the connection pill (the 显存 chip) and in
本机设置 (the 显存 row with its meter). Run by scripts/gate/ui_shots_generate.py at the desktop width with its
GenerateChecks.

Each state shows the figures of its fixture (LocalComfyView vram_*, tests/fixtures/states, written from the backend
code): this PC's card with what the project's ComfyUI holds of it (local_ready), the card nearly full in amber
(local_busy), the card once that ComfyUI is stopped (local_stopped), what a ComfyUI on another machine reports of its
own device (local_lan); and no chip or row without figures (local_unreachable) or on the 云 GPU side. Going from
local_ready to local_busy, as a poll does, changes only what the chip and the row say: their nodes, and the rest of
the top bar, are kept. Expected texts are made from the fixtures' figures; the only literals are the page's own words
and which state is meant to be amber.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Callable

from scripts.gate.ui_shots_generate import MODEL_BTN, SHEET, TOP

if TYPE_CHECKING:
    from scripts.gate.ui_shots_generate import GenerateChecks

CHIP = f"{TOP} .g-vram"
ROW = f"{SHEET} .g-vram-row"
SETTINGS = f'{TOP} [aria-label="本机 ComfyUI 设置"]'
_CHIP_JS = f"""(() => {{ const c = document.querySelector({json.dumps(CHIP)});
  return c ? {{ shown: !c.hidden && c.offsetParent !== null, chip: c.textContent, tip: c.dataset.tip || null, high: c.classList.contains("is-high") }} : null; }})()"""
_ROW_JS = f"""(() => {{ const r = document.querySelector({json.dumps(ROW)}); const m = r.querySelector(".g-meter");
  const fill = m.querySelector(".g-meter-fill").getBoundingClientRect().width, all = m.getBoundingClientRect().width;
  return {{ shown: !r.hidden && r.offsetParent !== null, value: r.querySelector(".g-vram-val").textContent, note: r.querySelector(".g-row-main span").textContent,
            now: m.getAttribute("aria-valuenow"), max: m.getAttribute("aria-valuemax"), share: all ? Math.round(fill / all * 100) / 100 : null, high: m.classList.contains("is-high") }}; }})()"""


def _gb(v: float) -> str:
    """A figure as the page writes a total (and as JavaScript writes a number): a whole number as it is, else one decimal."""
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


# What each state's figures cover, in the page's words, from its view; and whether its card is meant to be nearly full.
CASES: dict[str, tuple[Callable[[dict[str, Any]], str], bool]] = {
    "local_ready": (lambda local: f"其中本机 ComfyUI {local['comfy_vram_gib']:.1f} GB", False),
    "local_busy": (lambda local: f"其中本机 ComfyUI {local['comfy_vram_gib']:.1f} GB", True),
    "local_stopped": (lambda local: "本机 ComfyUI 已关闭", False),
    "local_lan": (lambda local: f"读数来自 {local['url']} 上的 ComfyUI", False),
}


def _want(name: str, local: dict[str, Any]) -> dict[str, Any]:
    note, high = CASES[name][0](local), CASES[name][1]
    used, total = local["vram_used_gib"], local["vram_gib"]
    value = f"{used:.1f} / {_gb(total)} GB"
    return {
        "chip": {"shown": True, "chip": f"显存 {used:.1f}/{_gb(total)} GB", "tip": f"显卡已用 {value} · {note}", "high": high},
        "row": {"shown": True, "value": value, "note": note, "now": _gb(used), "max": _gb(total), "share": used / total, "high": high},
    }


def _chip(checks: GenerateChecks, name: str, want: dict[str, Any]) -> None:
    got = checks.wait(f"(() => {{ const v = {_CHIP_JS}; return v && v.chip === {json.dumps(want['chip'])} ? v : null; }})()", f"[{name}] 显存 chip")
    if got != want:
        raise AssertionError(f"[{name}] the pill's 显存 chip should be {want}: {got}")


def _row(checks: GenerateChecks, name: str, want: dict[str, Any]) -> None:
    """The row says `want`, and its meter is filled to the share in use (to the pixel)."""
    got = checks.wait(f"(() => {{ const v = {_ROW_JS}; return v.value === {json.dumps(want['value'])} ? v : null; }})()", f"[{name}] 显存 row")
    if {**got, "share": None} != {**want, "share": None} or abs(got["share"] - want["share"]) > 0.01:
        raise AssertionError(f"[{name}] 本机设置's 显存 row should be {want}: {got}")


def _open_settings(checks: GenerateChecks, name: str) -> None:
    checks.click(SETTINGS)
    checks.wait(f"!document.querySelector({json.dumps(SHEET)}).hidden && getComputedStyle(document.querySelector('{SHEET} .g-sheet')).opacity === '1'", f"[{name}] 本机设置 shown")


def run(checks: GenerateChecks, width: int) -> None:
    states = checks.srv.fixtures
    ready, busy = (_want(n, states[n]["local_comfy"]) for n in ("local_ready", "local_busy"))
    checks.open("local_ready", width, conn="local")
    _chip(checks, "local_ready", ready["chip"])
    checks.shot("local-vram", width)
    _open_settings(checks, "local_ready")
    _row(checks, "local_ready", ready["row"])

    # a poll with other figures: the chip and the row say them, in place
    kept = {"chip": CHIP, "row": ROW, "fill": f"{ROW} .g-meter-fill", "model": MODEL_BTN, "status": f"{TOP} .g-conn-status .g-tag"}
    checks.remember(kept)
    checks.srv.current_name = "local_busy"
    _chip(checks, "local_busy", busy["chip"])
    _row(checks, "local_busy", busy["row"])
    checks.kept(kept, "local_busy: the 显存 figures of a poll")
    checks.shot("local-vram-busy-settings", width)

    for name in ("local_stopped", "local_lan"):
        want = _want(name, states[name]["local_comfy"])
        checks.open(name, width, conn="local")
        _chip(checks, name, want["chip"])
        _open_settings(checks, name)
        _row(checks, name, want["row"])
    checks.shot("local-vram-lan-settings", width)

    checks.open("local_unreachable", width, conn="local")
    _open_settings(checks, "local_unreachable")
    shown = checks.js(f"({{ chip: {_CHIP_JS}.shown, row: {_ROW_JS}.shown }})")
    if shown != {"chip": False, "row": False}:
        raise AssertionError(f"[local_unreachable] without figures there is no 显存 chip or row: {shown}")
    checks.open("local_ready", width, conn="cloud")
    if checks.js(_CHIP_JS)["shown"]:
        raise AssertionError("[local_ready] the 显存 chip is the 本机 side's: none on 云 GPU")
