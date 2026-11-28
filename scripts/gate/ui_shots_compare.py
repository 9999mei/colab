"""对比 checks of the 生成 page's full-screen viewer (design/ui-v7-c-chip-key.html). Run by
scripts/gate/ui_shots_generate.py at the desktop width with its GenerateChecks.

P-6. local_ready: the inpaint record opens in the viewer and C compares it with its 图1 (the record's first input) under
a divider; ] and the input menu switch to 图2 and back; + and a drag move the input with the result, Shift+→ moves the
divider. Only the record shown has its detail read — at open and at a step — and when a stepped-to record's inputs
arrive the viewer stays on it and its place. A record without inputs (文生图) turns compare off with its reason; a
record whose input cannot be read keeps compare on with that input's label red. gen_ready: a video turns compare off
with its reason, and a record whose detail cannot be read (job-1: 404) has 对比 off, on the stage and in the viewer,
with the error. Expected values are read from the fixtures (records, their inputs, the error); the only literals are
the page's own words. (Every fixture picture is the same 1600×900 PNG: the fit of an input of another shape is checked
on the real chain.)
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from scripts.gate.api_fixtures import VIDEO_INSTANCE
from scripts.gate.ui_shots_generate import HEAD, LAYER, RECENT, SIDE, VIEWER, _instance, _no, _shown_media

if TYPE_CHECKING:
    from scripts.gate.ui_shots_generate import GenerateChecks

TOGGLE = f'{VIEWER} button[aria-label="对比"]'
PICK = f"{VIEWER} .g-vw-tagbtn"
MENU = f"{VIEWER} .g-vw-menu"
READING = "对比 · 正在读取这条记录的输入图"  # the toggle while the shown record's detail is being read

# The viewer's compare as shown: the record, its toggle, the input under the result, the left label, the divider,
# the note, and the boxes of the result image and the input layer (they move together).
_CMP_JS = f"""(() => {{ const v = document.querySelector({json.dumps(VIEWER)}); if (v.hidden) return null;
  const t = v.querySelector('button[aria-label="对比"]'); const layer = v.querySelector('.g-vw-in'); const inImg = layer && !layer.hidden ? layer.querySelector('img') : null;
  const tags = [...v.querySelectorAll('.g-vw-stage > .g-vs-tag')]; const pick = v.querySelector('.g-vw-tagbtn'); const line = v.querySelector('.g-vs-line');
  const note = v.querySelector('.g-vw-note'); const box = (e) => {{ const r = e.getBoundingClientRect(); return [r.left, r.top, r.width, r.height].map((x) => Math.round(x * 10) / 10); }};
  const label = pick && !pick.hidden ? pick : tags[0] && !tags[0].hidden ? tags[0] : null;
  return {{ title: v.querySelector('.g-vw-title').textContent, count: v.querySelector('.g-vw-count').textContent,
            on: t.getAttribute('aria-pressed') === 'true', off: t.getAttribute('aria-disabled') === 'true', tip: t.dataset.tip,
            input: inImg ? inImg.getAttribute('src') : null, label: label ? label.textContent : null, red: label ? label.classList.contains('is-danger') : null,
            menu: Boolean(pick && !pick.hidden), cut: line && !line.hidden ? parseFloat(line.style.left) : null, note: note && !note.hidden ? note.textContent : null,
            img: box(v.querySelector('.g-vw-img')), layer: layer && !layer.hidden ? box(layer) : null }}; }})()"""

# The record details the page has asked for so far (its resource timing), as ids in order.
_DETAILS_JS = """performance.getEntriesByType('resource').map((e) => e.name).filter((n) => /\\/jobs\\/[^/?]+$/.test(n)).map((n) => decodeURIComponent(n.split('/jobs/')[1]))"""


def _cmp(c: GenerateChecks, label: str, cond: str = "true") -> dict[str, Any]:
    """The viewer's compare once `cond` (an expression on `s`, the shown state) holds."""
    return c.wait(f"(() => {{ const s = {_CMP_JS}; return s && ({cond}) ? s : null; }})()", label)


def _key(c: GenerateChecks, key: str, **mods: bool) -> None:
    opts = json.dumps({"key": key, "bubbles": True, **{f"{m}Key": v for m, v in mods.items()}})
    c.js(f"document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {opts}))")


def _same_box(a: list[float], b: list[float]) -> bool:
    return all(abs(x - y) <= 1 for x, y in zip(a, b))


def local_viewer(c: GenerateChecks, width: int) -> None:
    c.open("local_ready", width, conn="local")
    shown = _shown_media(c.fx("jobs_local"))
    ids = [j["id"] for j in shown]
    inpaint, reference, t2i, foreign = (c.fx(n) for n in ("job_inpaint", "job_reference", "job_t2i", "job_foreign"))
    first = ids.index(inpaint["job"]["id"])
    c.wait(f"document.querySelector('{SIDE} .g-rc[data-id=\"{ids[first]}\"]')", "[compare] the inpaint record in 最近")
    c.click(f'{SIDE} .g-rc[data-id="{ids[first]}"] .g-rc-view')
    c.wait_result(lambda v: v["img"] == inpaint["job"]["media"]["url"], "[compare] the inpaint record on 结果")
    before = c.js(_DETAILS_JS)
    c.click(f"{LAYER} img.g-res-img")
    s = _cmp(c, "[compare] the viewer, compare offered", "!s.off && s.title.startsWith(" + json.dumps(_no(inpaint["job"]["id"])) + ")")
    opened = c.js(_DETAILS_JS)[len(before):]
    if s["on"] or any(i != inpaint["job"]["id"] for i in opened):
        raise AssertionError(f"[compare] opened from 放大查看 compare is off, and only the record shown is read: {s}, read {opened}")
    inputs = [r["url"] for r in inpaint["params"]["images"]]
    c.view_key("c")
    s = _cmp(c, "[compare] C compares with 图1", f"s.input === {json.dumps(inputs[0])} && s.cut !== null")
    if not (s["on"] and s["label"] == "图1" and s["menu"] and s["img"][0] < s["cut"] < s["img"][0] + s["img"][2]):
        raise AssertionError(f"[compare] C should put a divider between 图1 ({inputs[0]}) and the result, with the input menu: {s}")
    c.wait(f"getComputedStyle(document.querySelector('{VIEWER} .g-vw')).opacity === '1'", "[compare] the viewer faded in")
    c.shot("local-compare-viewer", width)
    c.view_key("]")
    _cmp(c, "[compare] ] switches to 图2", f"s.input === {json.dumps(inputs[1])} && s.label === '图2'")
    c.click(PICK)
    c.wait(f"!document.querySelector({json.dumps(MENU)}).hidden", "[compare] the input menu")
    c.js(f"document.querySelectorAll({json.dumps(MENU + ' .g-vw-mi')})[0].click()")
    _cmp(c, "[compare] the menu switches back to 图1", f"s.input === {json.dumps(inputs[0])} && s.label === '图1'")
    # the input moves with the result: one frame for both
    c.view_key("+")
    s = _cmp(c, "[compare] + zooms both", "s.layer !== null")
    stage = c.js(f"(() => {{ const r = document.querySelector('{VIEWER} .g-vw-stage').getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }})()")
    c.drag(f"{VIEWER} .g-vw-stage", [(0.15, 0.5), (0.12, 0.47), (0.1, 0.45)])
    s2 = c.js(_CMP_JS)
    if not (_same_box(s["layer"], s["img"]) and _same_box(s2["layer"], s2["img"]) and s2["img"][0] != s["img"][0]):
        raise AssertionError(f"[compare] + and a drag should move the input with the result: {s['img']} / {s['layer']} -> {s2['img']} / {s2['layer']} (stage {stage})")
    _key(c, "ArrowRight", shift=True)
    s3 = _cmp(c, "[compare] Shift+→ moves the divider", f"s.cut > {s2['cut']}")
    if not _same_box(s3["img"], s2["img"]):
        raise AssertionError(f"[compare] Shift+→ should move the divider only: {s2} -> {s3}")
    # a step reads that record only, and its inputs arriving keep the viewer on it
    before = c.js(_DETAILS_JS)
    c.view_key("ArrowRight")
    at = ids.index(reference["job"]["id"])
    s = _cmp(c, "[compare] → the reference record, compared once its inputs are in", f"s.input === {json.dumps(reference['params']['images'][0]['url'])}")
    stepped = c.js(_DETAILS_JS)[len(before):]
    if at != first + 1 or stepped != [reference["job"]["id"]] or s["count"] != f"{at + 1} / {len(ids)}" or not s["title"].startswith(_no(reference["job"]["id"])):
        raise AssertionError(f"[compare] the step should read the shown record only ({stepped}) and stay on it, {at + 1} / {len(ids)}: {s}")
    # on to the text-to-image record (no inputs), then the foreign one (its input cannot be read)
    while ids[at] != t2i["job"]["id"]:
        c.view_key("ArrowRight")
        at += 1
    s = _cmp(c, "[compare] the 文生图 record, its detail read", f"s.title.startsWith({json.dumps(_no(t2i['job']['id']))}) && s.off && s.tip !== {json.dumps(READING)}")
    if s["tip"] != "对比 · 这条记录没有输入图" or s["note"] != "这条记录没有输入图，只显示结果" or s["input"] is not None:
        raise AssertionError(f"[compare] a record without inputs should turn compare off with its reason: {s}")
    while ids[at] != foreign["job"]["id"]:
        c.view_key("ArrowRight")
        at += 1
    s = _cmp(c, "[compare] the foreign record, its input unreadable", f"s.title.startsWith({json.dumps(_no(foreign['job']['id']))}) && s.red")
    if not s["on"] or s["off"] or s["label"] != "图1 · 读取失败" or not (s["note"] or "").startswith("图1 读取失败"):
        raise AssertionError(f"[compare] an unreadable input keeps compare on with its label red: {s}")
    c.shot("local-compare-unreadable", width)
    c.view_key("Escape")
    c.wait(f"document.querySelector({json.dumps(VIEWER)}).hidden", "[compare] Esc closes the viewer")


def cloud_viewer(c: GenerateChecks, width: int) -> None:
    state = c.open("gen_ready", width)
    missing = c.fx("error_job_missing")["error"]["message"]
    job = _shown_media(c.fx("jobs_image"))[0]
    c.wait(f"document.querySelectorAll({json.dumps(RECENT)}).length === 1", "[compare] the cloud record in 最近")
    c.click(f"{RECENT} .g-rc-view")
    c.wait_result(lambda v: v["img"] == job["media"]["url"], "[compare] the cloud record on 结果")
    bar = c.wait(f"""(() => {{ const b = document.querySelector('{HEAD} [data-act="compare"]'); return b && b.dataset.tip !== {json.dumps(READING)} ? {{ off: b.getAttribute("aria-disabled"), tip: b.dataset.tip }} : null; }})()""",
                 "[compare] 对比 on the stage once the record's detail answered")
    if bar != {"off": "true", "tip": f"对比 · {missing}"}:
        raise AssertionError(f"[compare] a record whose detail cannot be read has 对比 off with the error: {bar}")
    c.click(f"{LAYER} img.g-res-img")
    s = _cmp(c, "[compare] the viewer on that record", "s.off")
    if s["tip"] != f"对比 · {missing}":
        raise AssertionError(f"[compare] the viewer's toggle should be off with the error: {s}")
    c.view_key("Escape")
    c.wait(f"document.querySelector({json.dumps(VIEWER)}).hidden", "[compare] Esc closes the viewer")
    c.pick_model(_instance(state, *VIDEO_INSTANCE)["served_name"])
    c.wait(f"document.querySelectorAll({json.dumps(RECENT)}).length === 1", "[compare] the video in 最近")
    c.hover(f"{RECENT} .g-rc-view")
    c.click(f"{RECENT} .g-rc-zoom")
    s = _cmp(c, "[compare] the video in the viewer", "s.off")
    if s["tip"] != "对比 · 视频结果不能对比":
        raise AssertionError(f"[compare] a video should turn compare off with its reason: {s}")
    c.view_key("Escape")
    c.wait(f"document.querySelector({json.dumps(VIEWER)}).hidden", "[compare] Esc closes the video")


def run(checks: GenerateChecks, width: int) -> None:
    local_viewer(checks, width)
    cloud_viewer(checks, width)

