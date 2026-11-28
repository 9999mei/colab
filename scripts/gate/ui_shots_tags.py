"""标记与底图 checks of the 生成 page (design/ui-v7-c-chip-key.html): the thumbnails of image 1's tray. Run by
scripts/gate/ui_shots_generate.py at the desktop width with its GenerateChecks.

P-1 (local_ready, three images, the preview's base on the images): 「底图」 and its ring on chip 1 and the usage line;
each corner key writes that chip's tag where the prompt's caret is — at the end while the prompt was never focused,
over a selection — gives the focus back, and Ctrl+Z takes it out again; the drag carries no text, and a press on the
key does not let the chip be dragged; Alt+→ and × reorder and remove without touching the prompt, and the mark stays
on chip 1. P-2 (the same page): a click or Enter on a thumbnail shows it on the stage — the tab names it, its badge is
neutral, the chip is marked as shown — while the mask tools give way to their reason and 「回到图1」 (on the stage and in
the composer's 遮罩), which brings image 1 back with its 「图1 · 底图」 badge; a click from 结果 switches too, a click
while painting ends the painting unsaved, and × on the shown chip falls back to image 1. P-4 (gen_ready, the h3 video
model): its images name themselves <Picture N>, and its reference videos (no tag declared) have no key and no line.
Expected values are read from the fixtures (the schema's tag, the previews' base); the only literals are the page's
own words.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

from scripts.gate.api_fixtures import VIDEO_INSTANCE
from scripts.gate.ui_shots_generate import HEAD, POP, PARAMS, PROMPT, ROOT, _instance, _png, tab, tool

if TYPE_CHECKING:
    from scripts.gate.ui_shots_generate import GenerateChecks

TRAY = f'{PARAMS} .g-att-tray[data-media="images"]'
PAINT = f"{ROOT} .g-mp-wrap"


def chip(n: int, tray: str = TRAY) -> str:
    return f"{tray} .g-att-chips > .g-att:nth-child({n})"


# Image 1's tray as shown: each chip's number, file (from its tip), marks and key; and the usage line.
_TRAY_JS = f"""(() => {{ const t = document.querySelector({json.dumps(TRAY)}); const u = t.querySelector('.g-att-tip');
  return {{ chips: [...t.querySelectorAll('.g-att-chips > .g-att')].map((c) => ({{ no: c.querySelector('.g-att-no').textContent,
              base: Boolean(c.querySelector('.g-att-base')), ring: c.classList.contains('is-first'), key: Boolean(c.querySelector('.g-att-ins')),
              shown: c.getAttribute('aria-current') === 'true' && c.classList.contains('is-shown'), tip: c.dataset.tip, up: c.classList.contains('is-uploading') }})),
            usage: u && !u.hidden ? u.textContent : null }}; }})()"""

# The stage as the image view shows it: the active tab, the painter's badge, the head's note and buttons.
_STAGE_JS = f"""(() => {{ const a = document.querySelector({json.dumps(HEAD + ' .g-vtab.is-active')}); const b = document.querySelector({json.dumps(PAINT + ' .g-img-badge')});
  const note = document.querySelector({json.dumps(HEAD + ' .g-head-note')});
  return {{ view: a ? a.dataset.view : null, tab: a ? a.getAttribute('aria-label') : null, badge: b && !b.hidden ? b.textContent : null,
            neutral: b ? b.classList.contains('is-neutral') : null, note: note ? note.textContent : null,
            back: [...document.querySelectorAll({json.dumps(HEAD + ' .g-btn')})].some((x) => x.textContent === '回到图1'),
            draw: Boolean(document.querySelector({json.dumps(HEAD + ' [aria-label="绘制遮罩"]')})), painting: Boolean(document.querySelector({json.dumps(HEAD + ' .g-paint-bar')})) }}; }})()"""

_PROMPT_JS = f"(() => {{ const t = document.querySelector({json.dumps(PROMPT)}); return {{ text: t.value, focus: document.activeElement === t, caret: t.selectionStart }}; }})()"


def _tray(c: GenerateChecks) -> dict[str, Any]:
    return c.js(_TRAY_JS)


def _stage(c: GenerateChecks, want: dict[str, Any], label: str) -> dict[str, Any]:
    """The stage once its image view shows what `want` names (every key given must match)."""
    return c.wait(f"(() => {{ const s = {_STAGE_JS}; return {json.dumps(want)} && Object.entries({json.dumps(want)}).every(([k, v]) => s[k] === v) ? s : null; }})()", label)


def _key_down(c: GenerateChecks, sel: str, key: str, **mods: bool) -> None:
    """A keydown on the element at `sel` (focused first), as the page's own key handlers read it."""
    opts = json.dumps({"key": key, "bubbles": True, **{f"{m}Key": v for m, v in mods.items()}})
    c.js(f"(() => {{ const e = document.querySelector({json.dumps(sel)}); e.focus(); e.dispatchEvent(new KeyboardEvent('keydown', {opts})); }})()")


def _center(c: GenerateChecks, sel: str) -> list[float]:
    return c.js(f"(() => {{ const r = document.querySelector({json.dumps(sel)}).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }})()")


def _mouse(c: GenerateChecks, kind: str, xy: list[float]) -> None:
    c.cdp.call("Input.dispatchMouseEvent", {"type": kind, "x": xy[0], "y": xy[1], "button": "left", "buttons": 1 if kind == "mousePressed" else 0, "clickCount": 1})


def _undo(c: GenerateChecks) -> None:
    """Ctrl+Z, as the keyboard sends it to the focused prompt (the box's own undo)."""
    for kind in ("rawKeyDown", "keyUp"):
        c.cdp.call("Input.dispatchKeyEvent", {"type": kind, "key": "z", "code": "KeyZ", "windowsVirtualKeyCode": 90, "modifiers": 2, **({"commands": ["undo"]} if kind == "rawKeyDown" else {})})


def tags_page(c: GenerateChecks, width: int) -> None:
    """P-1 and P-2 on one page: three images of different shapes, the edit preview naming the images as the base."""
    c.open("local_ready", width, conn="local")
    schema = c.fx("schema_image_local")
    c.composer(schema, "tags")
    fmt = next(p for p in schema["params"] if p["name"] == "images")["media"]["tag"]
    tag = lambda n: fmt.replace("{n}", str(n))  # noqa: E731
    names = ["tag-a.png", "tag-b.png", "tag-c.png"]
    c.upload(f"{TRAY} input[type=file]", [_png(c.files / names[0], 640, 480, 50), _png(c.files / names[1], 480, 640, 120), _png(c.files / names[2], 600, 600, 200)])
    c.wait(f"(() => {{ const s = {_TRAY_JS}; return s.chips.length === 3 && !s.chips.some((x) => x.up); }})()", "[tags] three images uploaded")
    preview = c.fx("preview_edit")
    c.summary(preview, "tags")
    tray = _tray(c)
    marks = [(x["base"], x["ring"], x["key"]) for x in tray["chips"]]
    usage = tray["usage"] or ""
    if preview["base"] != "images" or marks != [(True, True, True), (False, False, True), (False, False, True)]:
        raise AssertionError(f"[tags] chip 1 should be marked 底图 with its ring, every chip with its key: {marks}")
    if not (tag(1) in usage and tag(2) in usage and "排序或移除后不改号" in usage and f"{tag(1)} 是底图" in usage):
        raise AssertionError(f"[tags] the usage line should show the tags, that they are not renumbered, and the base: {usage!r}")
    c.shot("local-tags", width)

    # never focused: the tag goes to the end; a press on the key pauses the chip's drag until it is released
    c.set_value(PROMPT, "以")
    c.hover(chip(1))
    key = _center(c, f"{chip(1)} .g-att-ins")
    _mouse(c, "mousePressed", key)
    pressed = c.js(f"document.querySelector({json.dumps(chip(1))}).draggable")
    _mouse(c, "mouseReleased", key)
    released = c.js(f"document.querySelector({json.dumps(chip(1))}).draggable")
    got = c.js(_PROMPT_JS)
    if (pressed, released) != (False, True):
        raise AssertionError(f"[tags] a press on the key should not let the chip be dragged (draggable while pressed {pressed}, after {released})")
    if got != {"text": f"以{tag(1)}", "focus": True, "caret": len(f"以{tag(1)}")}:
        raise AssertionError(f"[tags] the key should write {tag(1)} at the end of a prompt never focused and give the focus back: {got}")
    # over a selection, then Ctrl+Z
    typed = f"以{tag(1)}为底图，参考X的细节"
    c.set_value(PROMPT, typed)
    c.js(f"(() => {{ const t = document.querySelector({json.dumps(PROMPT)}); t.focus(); t.setSelectionRange({typed.index('X')}, {typed.index('X') + 1}); }})()")
    c.click(f"{chip(2)} .g-att-ins")
    swapped = typed.replace("X", tag(2))
    got = c.js(_PROMPT_JS)
    if got != {"text": swapped, "focus": True, "caret": swapped.index(tag(2)) + len(tag(2))}:
        raise AssertionError(f"[tags] the key should replace the selection with {tag(2)}: {got}")
    _undo(c)
    undone = c.wait(f"(() => {{ const t = document.querySelector({json.dumps(PROMPT)}); return t.value === {json.dumps(typed)} ? t.value : null; }})()", "[tags] Ctrl+Z takes the tag out")
    c.js(f"(() => {{ const t = document.querySelector({json.dumps(PROMPT)}); t.setSelectionRange(t.value.length, t.value.length); }})()")
    c.click(f"{chip(3)} .g-att-ins")
    prompt = f"{undone}{tag(3)}"
    if c.js(_PROMPT_JS)["text"] != prompt:
        raise AssertionError(f"[tags] the key of chip 3 should write {tag(3)} at the caret: {c.js(_PROMPT_JS)}")
    # the drag carries this page's own type only: dropped into the prompt it writes nothing
    drag = c.js(f"""(() => {{ const e = document.querySelector({json.dumps(chip(1))}); const dt = new DataTransfer();
      e.dispatchEvent(new DragEvent('dragstart', {{ dataTransfer: dt, bubbles: true }})); const r = {{ types: [...dt.types], text: dt.getData('text/plain') }};
      e.dispatchEvent(new DragEvent('dragend', {{ dataTransfer: dt, bubbles: true }})); return r; }})()""")
    if drag["text"] or any(t.startswith("text/") for t in drag["types"]):
        raise AssertionError(f"[tags] a dragged chip should carry no text: {drag}")
    # Alt+→ moves the first image to second place: the prompt keeps its tags, the mark stays on chip 1
    _key_down(c, chip(1), "ArrowRight", alt=True)
    moved = c.wait(f"(() => {{ const s = {_TRAY_JS}; return s.chips[0].tip.includes({json.dumps(names[1])}) ? s : null; }})()", "[tags] Alt+→ moved image 1")
    if [x["tip"].split(" · ")[2 if x["base"] else 1] for x in moved["chips"]] != [names[1], names[0], names[2]] or [x["base"] for x in moved["chips"]] != [True, False, False]:
        raise AssertionError(f"[tags] after Alt+→ the order should be b, a, c with the mark on chip 1: {moved['chips']}")
    if c.js(_PROMPT_JS)["text"] != prompt:
        raise AssertionError(f"[tags] reordering should leave the prompt's tags as they were: {c.js(_PROMPT_JS)['text']!r}")

    show_images(c, width, prompt, names)


def show_images(c: GenerateChecks, width: int, prompt: str, names: list[str]) -> None:
    """P-2: the order is b, a, c and image 1 (b) is the base."""
    mask_tool = tool("遮罩")
    c.click(f"{chip(3)} img")
    _stage(c, {"view": "image", "tab": "图3", "badge": "图3", "neutral": True}, "[show] chip 3 on the stage")
    st = _stage(c, {"note": "遮罩只能画在图1 上", "back": True, "draw": False}, "[show] the mask tools give way to their reason")
    tray = _tray(c)
    if [x["shown"] for x in tray["chips"]] != [False, False, True] or not tray["chips"][2]["tip"].endswith("舞台正在显示") or not tray["chips"][0]["tip"].endswith("点击在舞台上查看"):
        raise AssertionError(f"[show] chip 3 should be marked as shown, the others offer it: {tray['chips']}")
    tool_st = c.tool_state("遮罩")
    if not tool_st["disabled"] or tool_st["tip"] != "遮罩 · 遮罩只能画在图1 上，舞台现在显示的是图3":
        raise AssertionError(f"[show] the composer's 遮罩 should be off with the reason: {tool_st} (stage {st})")
    c.shot("local-tags-show-3", width)
    c.click(mask_tool)
    pop = c.wait(f"(() => {{ const p = document.querySelector({json.dumps(POP)}); return p.hidden ? null : {{ text: p.querySelector('.g-pop-text').textContent, back: [...p.querySelectorAll('.g-btn')].map((b) => b.textContent) }}; }})()", "[show] the 遮罩 popover")
    if pop != {"text": "遮罩只能画在图1 上，舞台现在显示的是图3", "back": ["回到图1"]}:
        raise AssertionError(f"[show] the 遮罩 popover should give the reason and 回到图1: {pop}")
    c.js(f"[...document.querySelectorAll({json.dumps(POP + ' .g-btn')})].find((b) => b.textContent === '回到图1').click()")
    _stage(c, {"view": "image", "tab": "图1", "badge": "图1 · 底图", "neutral": False, "note": None, "draw": True}, "[show] 回到图1 brings image 1 and the mask tools back")
    # Enter on a chip; a click from 结果
    _key_down(c, chip(2), "Enter")
    _stage(c, {"view": "image", "tab": "图2", "badge": "图2", "neutral": True}, "[show] Enter on chip 2")
    c.click(tab("result"))
    c.wait(f"document.querySelector({json.dumps(tab('result'))}).classList.contains('is-active')", "[show] 结果")
    c.click(f"{chip(3)} img")
    _stage(c, {"view": "image", "tab": "图3"}, "[show] a chip click from 结果 shows the image view")
    # a chip click while painting ends the painting, unsaved
    c.js(f"[...document.querySelectorAll({json.dumps(HEAD + ' .g-btn')})].find((b) => b.textContent === '回到图1').click()")
    _stage(c, {"tab": "图1", "draw": True}, "[show] the stage's 回到图1")
    c.click(f'{HEAD} [aria-label="绘制遮罩"]')
    _stage(c, {"painting": True}, "[show] painting on image 1")
    c.drag(f"{ROOT} .g-mp-mask", [(0.3, 0.4), (0.6, 0.45), (0.3, 0.5)])
    c.click(f"{chip(2)} img")
    _stage(c, {"tab": "图2", "painting": False}, "[show] a chip click ends the painting")
    if c.tool_state("遮罩")["dot"]:
        raise AssertionError("[show] the painting ended by a chip click should not be saved")
    # × on the shown chip: the stage falls back to image 1; the prompt and the mark stay as they were
    c.click(f"{chip(2)} .g-att-x")
    _stage(c, {"view": "image", "tab": "图1", "badge": "图1 · 底图"}, "[show] × on the shown chip falls back to image 1")
    tray = _tray(c)
    if [x["base"] for x in tray["chips"]] != [True, False] or c.js(_PROMPT_JS)["text"] != prompt:
        raise AssertionError(f"[show] × should leave the prompt as it was and the mark on chip 1: {tray['chips']}, {c.js(_PROMPT_JS)['text']!r}")


def h3_tags(c: GenerateChecks, width: int) -> None:
    """P-4: the h3 video model's images name themselves in its own format; its reference videos declare none."""
    state = c.open("gen_ready", width)
    c.pick_model(_instance(state, *VIDEO_INSTANCE)["served_name"])
    schema = c.fx("schema_video")
    c.composer(schema, "h3")
    tags = {p["name"]: p["media"]["tag"] for p in schema["params"] if p["type"] == "media"}
    c.upload(f"{TRAY} input[type=file]", [_png(c.files / "h3-a.png", 640, 480, 70), _png(c.files / "h3-b.png", 640, 480, 150)])
    c.wait(f"(() => {{ const s = {_TRAY_JS}; return s.chips.length === 2 && !s.chips.some((x) => x.up) && s.chips.every((x) => x.key); }})()", "[h3] two images, each with its key")
    c.click(f"{chip(2)} .g-att-ins")
    want = tags["images"].replace("{n}", "2")
    if c.js(_PROMPT_JS)["text"] != want:
        raise AssertionError(f"[h3] the key of image 2 should write {want}: {c.js(_PROMPT_JS)}")
    videos = f'{POP} .g-att-tray[data-media="ref_videos"]'
    c.click(tool("高级"))
    c.wait(f"document.querySelector({json.dumps(videos)})", "[h3] the reference videos in 高级")
    clips = []
    for name in ("clip-a.mp4", "clip-b.mp4"):
        (c.files / name).write_bytes(b"\x00\x00\x00\x18ftypmp42")
        clips.append(c.files / name)
    c.upload(f"{videos} input[type=file]", clips)
    got = c.wait(f"""(() => {{ const t = document.querySelector({json.dumps(videos)}); const ch = [...t.querySelectorAll('.g-att')];
      return ch.length === 2 && !ch.some((x) => x.classList.contains('is-uploading')) ? {{ keys: t.querySelectorAll('.g-att-ins').length, usage: !t.querySelector('.g-att-tip').hidden }} : null; }})()""", "[h3] two reference videos")
    if tags["ref_videos"] is not None or got != {"keys": 0, "usage": False}:
        raise AssertionError(f"[h3] a tray whose param declares no tag ({tags['ref_videos']!r}) has no key and no usage line: {got}")
    c.click(tool("高级"))


def run(checks: GenerateChecks, width: int) -> None:
    tags_page(checks, width)
    h3_tags(checks, width)
