"""生成 tab checks of the screenshot tool against its fixture server (design/ui-v5-b-composer.html).

Run by scripts/gate/ui_shots.py after the per-state shots, once per width it gives: every state of the page is
drawn and health-checked at each width; the interactive checks (upload, mask, submit and stream, history, record
actions, local settings) run at the desktop width. Expected values are read from the fixtures
(tests/fixtures/{states,generate}, written from the backend code), not retyped here; the only literals are the
page's own visible words the checks look for. Waits are on conditions, never fixed.
"""

from __future__ import annotations

import json
import shutil
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Callable

from manager.contract import TERMINAL_PHASES
from scripts.gate.api_fixtures import GONE_SOURCE, IMAGE_INSTANCE, LOCAL_ENTRY, RECENT_ENDED_AGO_S, RUNNING_FOR_S, VIDEO_INSTANCE
from scripts.gate.ui_shots import LAN_PAGE_HOST

Shot = Callable[[str, int], None]

ROOT = "#generate"
TOP = f'{ROOT} [data-slot="g-top"]'
MODEL_BTN = f"{TOP} .g-model-btn"
COMFY = f"{TOP} [data-comfy]"
ROWS = f"{ROOT} .g-pop .g-mrow"  # the model menu's rows (open it with MODEL_BTN)
PARAMS = f'{ROOT} [data-slot="g-composer-form"]'  # the composer drawn from the schema
PROMPT = f"{PARAMS} .g-cmp-input"
SUBMIT = f"{PARAMS} .g-go"
TOOLS = f"{PARAMS} .g-cmp-tools"
RECENT = f'{ROOT} [data-slot="g-side"] .g-rc'
HEAD = f'{ROOT} [data-slot="g-stage-head"]'
LAYER = f'{ROOT} [data-slot="g-stage-layer"]'
FOOT = f'{ROOT} [data-slot="g-stage-foot"]'
SIDE = f'{ROOT} [data-slot="g-side"]'
BAR = f'{ROOT} [data-slot="g-composer-bar"]'
POP = f"{ROOT} .g-pop"
SHEET = f'{ROOT} [data-slot="g-settings"]'
CONFIRM = f'{ROOT} [data-slot="g-confirm"]'
VIEWER = f'{ROOT} [data-slot="g-viewer"]'
TOASTS = f'{ROOT} [data-slot="g-toasts"]'


LOCAL = ("local", LOCAL_ENTRY)  # the local model's route ids (/api/generate/local/<entry>)
LOCAL_ONLY_HERE = "本机 ComfyUI 只能在这台电脑上打开"  # 打开 ComfyUI of the local connection, page not on this PC
# The page's card while the local ComfyUI is not enabled (its view then has no models and no reason).
LOCAL_OFF = ("本机 ComfyUI 未启用", "在本机设置里启用并填写这台电脑上 ComfyUI 的地址，就能用本机的显卡生成。")
# The note under 本机设置's switch: where the page may start and stop the runtime at the address, and where not.
SWITCH_RUNTIME = "关闭后同时关闭本机 ComfyUI，释放显存和内存；打开时自动启动"
SWITCH_CONNECTION = "这个地址不是本项目的本机运行时，开关只影响连接"


def tool(label: str) -> str:
    return f'{TOOLS} [aria-label="{label}"]'


def tab(view: str) -> str:
    return f'{HEAD} .g-vtab[data-view="{view}"]'


# The 结果 view as the page shows it: {tag, stage, meta, error, img (loaded src), video} or null when another
# view is open. tag: 排队中 / 生成中 / 完成, or the title of a failed / cancelled / unavailable job.
_RESULT_JS = f"""(() => {{
  const active = document.querySelector({json.dumps(HEAD + " .g-vtab.is-active")});
  const layer = document.querySelector({json.dumps(LAYER)});
  if (!active || !layer || active.dataset.view !== "result") return null;
  const prog = layer.querySelector(".g-prog");
  if (prog && prog.dataset.status) {{
    const queued = prog.dataset.status === "queued";
    const meta = prog.querySelector(".g-prog-meta span");
    return {{ tag: queued ? "排队中" : "生成中", stage: queued ? null : prog.querySelector(".g-prog-title b").textContent,
              meta: meta ? meta.textContent : "", note: (prog.querySelector(".g-prog-note") || {{}}).textContent || "",
              error: null, img: null, video: null }};
  }}
  if (prog) {{
    const err = prog.querySelector(".g-err");
    return {{ tag: prog.querySelector(".g-prog-title b").textContent, stage: null, meta: "",
              note: (prog.querySelector(".g-prog-note") || {{}}).textContent || "", error: err ? err.textContent : null, img: null, video: null }};
  }}
  const img = layer.querySelector("img.g-res-img");
  const video = layer.querySelector("video");
  if (img) return {{ tag: "完成", stage: null, meta: "", note: "", error: null, img: img.complete && img.naturalWidth > 0 ? img.getAttribute("src") : null, video: null }};
  if (video) return {{ tag: "完成", stage: null, meta: "", note: "", error: null, img: null, video: {{ src: video.getAttribute("src"), controls: video.controls }} }};
  return null;
}})()"""

# The end-of-job recorder (shared with the real chain's scenario): from the moment END_CARD_START_JS runs, every state
# the stage layer passes through, in order — "progress" (a queued or running card), "end" (a card without the picture,
# as a failed or cancelled job shows), "picture" (the result image or video) or "other" (an empty state). Read it with
# END_CARD_SEEN_JS; a job that ends on the page goes straight_to_picture.
END_CARD_START_JS = f"""(() => {{
  const layer = document.querySelector({json.dumps(LAYER)});
  const kind = () => {{
    const prog = layer.querySelector(".g-prog");
    if (prog) return prog.dataset.status ? "progress" : "end";
    return layer.querySelector("img.g-res-img, video") ? "picture" : "other";
  }};
  const seen = (window.__genLayerSeen = []);
  const note = () => {{ const k = kind(); if (seen[seen.length - 1] !== k) seen.push(k); }};
  if (window.__genLayerWatch) window.__genLayerWatch.disconnect();
  window.__genLayerWatch = new MutationObserver(note);
  window.__genLayerWatch.observe(layer, {{ childList: true, subtree: true, attributes: true }});
  note();
  return true;
}})()"""
END_CARD_SEEN_JS = "window.__genLayerSeen"


def straight_to_picture(seen: list[str]) -> bool:
    """From its progress card the layer went to the picture with nothing in between, and stays on it."""
    return "progress" in seen and seen[seen.index("progress"):] == ["progress", "picture"]


def _no(job_id: str) -> str:
    """A record as the page numbers it (generate_view.js idText): # + the last 6 characters of a long id."""
    return f"#{job_id[-6:] if len(job_id) > 8 else job_id}"


def _instance(state: dict[str, Any], machine_id: str, entry_id: str) -> dict[str, Any]:
    machine = next(m for m in state["machines"] if m["id"] == machine_id)
    return next(i for i in machine["instances"] if i["entry_id"] == entry_id)


def _listed(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The cloud instances the 生成 tab offers to pick: image / video instances of machines that have not ended."""
    return [i for m in state["machines"] if m["phase"] not in TERMINAL_PHASES for i in m["instances"] if i.get("generate")]


def _shown_media(jobs: dict[str, Any]) -> list[dict[str, Any]]:
    """What the recent rail lists: finished jobs with an image or video output, newest first."""
    return [j for j in jobs["jobs"] if j["status"] == "completed" and j["media"] and j["media"]["kind"] in ("image", "video")]


def _deleted(report: dict[str, Any], head: str) -> str:
    """The toast for what a delete / clear did (generate.js deletedToast): the manager's sentence when only the records
    went, else the counts."""
    if report["records_only"]:
        return report["reason"]
    files = f"和 {report['files_deleted']} 个输出文件" if report["files_deleted"] else ""
    return f"{head} {report['deleted']} 条记录{files}" + (f"；{report['reason']}" if report["reason"] else "")


def _png(path: Path, width: int, height: int, shade: int) -> Path:
    """A plain PNG of that size (a real image the page can read the size of before it uploads it)."""
    def chunk(tag: bytes, payload: bytes) -> bytes:
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

    row = b"\x00" + bytes((shade, 160, 220 - shade)) * width
    raw = row * height
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return path


class GenerateChecks:
    def __init__(self, cdp: Any, srv: Any, chrome: Any, base: str, shot: Shot, files: Path) -> None:
        self.cdp, self.srv, self.chrome, self.base, self.shot = cdp, srv, chrome, base, shot
        self.fx = lambda name: srv.api.fixture("generate", name)
        self.visits = 0
        self.files = files

    # ------------------------------------------------------------------ helpers

    def open(self, state: str, width: int, *, conn: str | None = None, host: str | None = None) -> dict[str, Any]:
        """Show the 生成 tab of `state` with nothing remembered by the page or the fixture server (conn: the
        connection the page starts on, by default the page's own choice; host: the page's address host)."""
        self.srv.current_name = state
        self.srv.api.reset()
        self.visits += 1  # a distinct URL: navigating to the current URL with its #fragment does not reload
        base = self.base if host is None else self.base.replace("127.0.0.1", host)
        self.cdp.navigate_and_wait_ready(f"{base}/?fixture={state}&visit={self.visits}#tab=generate", width)
        remember = f"sessionStorage.setItem('colab.generate.conn', {json.dumps(conn)});" if conn else ""
        self.cdp.eval_js(f"sessionStorage.clear(); {remember}")
        self.cdp.reload_and_wait_ready(width)
        self.wait(f"!document.getElementById('generate').hidden && document.querySelector({json.dumps(TOP + ' .g-conn-pill')})", f"[{state}] 生成 drawn")
        return self.srv.fixtures[state]

    def js(self, expr: str) -> Any:
        return self.cdp.eval_js(expr)

    def wait(self, expr: str, desc: str, timeout: float = 10.0) -> Any:
        """The value of `expr` once it is truthy (an element comes back as True: CDP sends a node as {})."""
        return self.cdp.wait_until(f"(() => {{ const v = ({expr}); return v === null || v === undefined || v === false ? null : v instanceof Node ? true : v; }})()", desc=desc, timeout=timeout)

    def ax_name(self, sel: str) -> str:
        """The accessible name the browser computes for the element at `sel`."""
        self.cdp.call("Accessibility.enable")
        root = self.cdp.call("DOM.getDocument", {"depth": 0})["root"]["nodeId"]
        node = self.cdp.call("DOM.querySelector", {"nodeId": root, "selector": sel})["nodeId"]
        tree = self.cdp.call("Accessibility.getPartialAXTree", {"nodeId": node, "fetchRelatives": False})
        return str(((tree["nodes"][0] if tree["nodes"] else {}).get("name") or {}).get("value", ""))

    def last_submit(self, instance: tuple[str, str], label: str, count: int) -> dict[str, Any]:
        """The body of the `count`-th submit on `instance` (waits for it)."""
        deadline = time.monotonic() + 10.0
        while len(sent := self.srv.api.submits(*instance)) < count:
            if time.monotonic() >= deadline:
                raise AssertionError(f"[{label}] no submit #{count} reached the manager: {sent}")
            time.sleep(0.05)
        return sent[count - 1]

    def exists(self, sel: str) -> bool:
        return bool(self.js(f"Boolean(document.querySelector({json.dumps(sel)}))"))

    def click(self, sel: str, *, gesture: bool = False) -> None:
        """Clicks `sel` (gesture: as a user action, so a target=_blank link opens its tab)."""
        found = self.cdp.eval_js(f"(() => {{ const e = document.querySelector({json.dumps(sel)}); if (!e) return false; e.click(); return true; }})()", user_gesture=gesture)
        if not found:
            raise AssertionError(f"[generate] nothing to click at {sel}")

    def text(self, sel: str) -> str:
        return self.js(f"(document.querySelector({json.dumps(sel)}) || {{ textContent: '' }}).textContent")

    def set_value(self, sel: str, value: Any, event: str = "input") -> None:
        self.js(f"""(() => {{ const e = document.querySelector({json.dumps(sel)}); e.value = {json.dumps(value)}; e.dispatchEvent(new Event({json.dumps(event)}, {{ bubbles: true }})); }})()""")

    def upload(self, sel: str, paths: list[Path]) -> None:
        root = self.cdp.call("DOM.getDocument", {"depth": 0})["root"]["nodeId"]
        node = self.cdp.call("DOM.querySelector", {"nodeId": root, "selector": sel})
        if not node.get("nodeId"):
            raise AssertionError(f"[generate] no file input at {sel}")
        self.cdp.call("DOM.setFileInputFiles", {"nodeId": node["nodeId"], "files": [str(p) for p in paths]})

    def drag(self, sel: str, points: list[tuple[float, float]]) -> None:
        """A mouse drag over `sel` (points as fractions of its box)."""
        box = self.js(f"(() => {{ const r = document.querySelector({json.dumps(sel)}).getBoundingClientRect(); return [r.left, r.top, r.width, r.height]; }})()")
        xy = [(box[0] + box[2] * fx, box[1] + box[3] * fy) for fx, fy in points]
        send = lambda kind, x, y, **more: self.cdp.call("Input.dispatchMouseEvent", {"type": kind, "x": x, "y": y, **more})  # noqa: E731
        send("mouseMoved", *xy[0])
        send("mousePressed", *xy[0], button="left", clickCount=1)
        for x, y in xy[1:]:
            send("mouseMoved", x, y, button="left", buttons=1)
        send("mouseReleased", *xy[-1], button="left", clickCount=1)

    def open_record(self, job_id: str) -> None:
        """Opens 历史 (once its list is there) and selects the card of `job_id`."""
        card = f'{LAYER} .g-hc[data-id="{job_id}"]'
        if not self.js(f"document.querySelector({json.dumps(tab('history'))}).classList.contains('is-active')"):
            self.click(tab("history"))
        self.wait(f"document.querySelector({json.dumps(card)})", f"history card {job_id}")
        self.click(card)

    def remember(self, sels: dict[str, str]) -> None:
        """Keeps the nodes each selector finds now (see kept)."""
        self.js(f"window.__kept = Object.fromEntries(Object.entries({json.dumps(sels)}).map(([k, s]) => [k, [...document.querySelectorAll(s)]]))")

    def kept(self, sels: dict[str, str], label: str) -> None:
        """Each selector still finds the very nodes remember() kept (none drawn again), and finds some."""
        got = self.js(f"""Object.fromEntries(Object.entries({json.dumps(sels)}).map(([k, s]) => {{
          const now = [...document.querySelectorAll(s)]; const was = window.__kept[k] || [];
          return [k, {{ found: now.length, same: now.length > 0 && now.length === was.length && now.every((n, i) => n === was[i]) }}]; }}))""")
        if not all(v["same"] for v in got.values()):
            raise AssertionError(f"[{label}] these were drawn again instead of kept (spinners restart, pictures reload): {got}")

    def spinners_in_phase(self, label: str) -> None:
        """Every spinner on the page turns in phase with the page clock, so one drawn again goes on at the same angle."""
        off = self.js(f"""(() => {{ const t = document.timeline.currentTime;
          return [...document.querySelectorAll({json.dumps(ROOT + ' .g-spin')})].map((s) => {{
            const a = s.getAnimations()[0]; const c = a.effect.getComputedTiming(); const want = (t % c.duration) / c.duration;
            const d = Math.abs(c.progress - want); return Math.round(Math.min(d, 1 - d) * 1000) / 1000; }}); }})()""")
        if not off or max(off) > 0.06:
            raise AssertionError(f"[{label}] every spinner should be in phase with the page clock (turns off phase: {off})")

    def hover(self, sel: str) -> None:
        """Moves the mouse over the middle of `sel` (CSS :hover applies)."""
        box = self.js(f"(() => {{ const r = document.querySelector({json.dumps(sel)}).getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }})()")
        self.cdp.call("Input.dispatchMouseEvent", {"type": "mouseMoved", "x": box[0], "y": box[1]})

    def opacity(self, sel: str) -> str:
        return self.js(f"getComputedStyle(document.querySelector({json.dumps(sel)})).opacity")

    def confirm_dialog(self, label: str) -> dict[str, Any]:
        return self.wait(f"""(() => {{ const c = document.querySelector({json.dumps(CONFIRM)});
          return c.hidden ? null : {{ title: c.querySelector('h2').textContent, note: c.querySelector('.g-note-box').textContent }}; }})()""", f"[{label}] confirmation")

    def toast(self, expected: str, label: str) -> None:
        self.wait(f"[...document.querySelectorAll({json.dumps(TOASTS + ' .g-toast')})].some((t) => t.textContent === {json.dumps(expected)})", f"[{label}] toast {expected!r}")

    def wait_result(self, pred: Callable[[dict[str, Any]], bool], desc: str) -> dict[str, Any]:
        deadline = time.monotonic() + 10.0
        while True:
            view = self.js(_RESULT_JS)
            if view and pred(view):
                return view
            if time.monotonic() >= deadline:
                raise AssertionError(f"[generate] timed out waiting for {desc}; result shows {view}")
            time.sleep(0.05)

    def release(self, client_id: str, count: int | None) -> None:
        deadline = time.monotonic() + 10.0
        while (sent := self.srv.api.release_frames(client_id, count)) == 0:
            if time.monotonic() >= deadline:
                raise AssertionError(f"[generate] no open event stream for {client_id}")
            time.sleep(0.05)
        if count is not None and sent != count:
            raise AssertionError(f"[generate] released {sent} frames, expected {count}")

    def pick_model(self, served_name: str) -> None:
        self.click(MODEL_BTN)
        self.wait(f"document.querySelectorAll({json.dumps(ROWS)}).length", "model menu")
        self.js(f"[...document.querySelectorAll({json.dumps(ROWS)})].find((r) => r.querySelector('code').textContent === {json.dumps(served_name)}).click()")
        self.wait(self.model_is(served_name), f"model {served_name} picked")

    @staticmethod
    def model_is(served_name: str) -> str:
        """The model button names the model `served_name` (its tooltip ends with it: the full name may be cut short)."""
        return f"(() => {{ const e = document.querySelector({json.dumps(MODEL_BTN)}); return Boolean(e) && e.dataset.tip.endsWith({json.dumps(f'（{served_name}）')}); }})()"

    @staticmethod
    def tip_is(sel: str, tip: str) -> str:
        return f"(() => {{ const e = document.querySelector({json.dumps(sel)}); return Boolean(e) && e.dataset.tip === {json.dumps(tip)}; }})()"

    def composer(self, schema: dict[str, Any], label: str) -> None:
        """The composer of `schema` is drawn: one tool per basic enum / bool, the prompt box, and 生成."""
        tools = [p["label"] for p in schema["params"] if not p["advanced"] and p["type"] in ("enum", "bool")]
        shown = self.wait(
            f"""(() => {{ const t = document.querySelector({json.dumps(TOOLS)}); const f = document.querySelector({json.dumps(PARAMS)});
              return t && !f.hidden && document.querySelector({json.dumps(SUBMIT)}) ? [...t.querySelectorAll(".g-ibtn")].map((b) => b.getAttribute("aria-label")) : null; }})()""",
            f"[{label}] composer",
        )
        missing = [t for t in tools if t not in shown]
        if missing:
            raise AssertionError(f"[{label}] the composer lacks the tools {missing} of the schema: {shown}")

    def comfy_link(self, href: str, label: str, *, open_tab: bool) -> None:
        got = self.js(f"(() => {{ const a = document.querySelector({json.dumps(COMFY)}); return {{ tag: a.tagName, href: a.getAttribute('href'), target: a.target }}; }})()")
        if got != {"tag": "A", "href": href, "target": "_blank"}:
            raise AssertionError(f"[{label}] 打开 ComfyUI should open {href} in a new tab: {got}")
        if not open_tab:
            return
        before = {t["id"] for t in self.chrome.page_targets()}
        self.click(COMFY, gesture=True)
        deadline = time.monotonic() + 10.0
        while not (opened := [t for t in self.chrome.page_targets() if t["id"] not in before and t["url"] == href]):
            if time.monotonic() >= deadline:
                raise AssertionError(f"[{label}] 打开 ComfyUI opened no new tab at {href}: {self.chrome.page_targets()}")
            time.sleep(0.05)
        for target in opened:
            self.chrome.close_target(target["id"])

    def comfy_off(self, reason: str, label: str) -> None:
        got = self.js(f"(() => {{ const b = document.querySelector({json.dumps(COMFY)}); return {{ tag: b.tagName, disabled: b.getAttribute('aria-disabled'), tip: b.dataset.tip }}; }})()")
        if got != {"tag": "BUTTON", "disabled": "true", "tip": f"打开 ComfyUI · {reason}"}:
            raise AssertionError(f"[{label}] 打开 ComfyUI should be disabled with {reason!r}: {got}")

    def unavailable(self, title: str, text: str, label: str) -> None:
        """The stage's reason card with the manager's reason."""
        got = self.wait(f"(() => {{ const c = document.querySelector({json.dumps(LAYER + ' .g-na')}); return c ? {{ title: c.querySelector('h2').textContent, text: c.querySelector('p').textContent }} : null; }})()", f"[{label}] reason card")
        if got != {"title": title, "text": text}:
            raise AssertionError(f"[{label}] the stage should say {title!r} / {text!r}: {got}")

    def pill(self) -> dict[str, Any]:
        return self.js(f"""(() => {{ const s = document.querySelector({json.dumps(TOP + ' .g-conn-status')}); const t = s.querySelector('.g-tag');
          return {{ tag: t.textContent, tip: t.dataset.tip || null, addr: (s.querySelector('.g-addr') || {{}}).textContent || null,
                    queue: (s.querySelector('.g-queue') || {{}}).textContent || null, retry: Boolean(s.querySelector('[aria-label="重试连接"]')) }}; }})()""")

    def summary(self, preview: dict[str, Any], label: str) -> None:
        want = {"mode": preview["mode_label"], "text": preview["summary"]}
        self.wait(
            f"""(() => {{ const s = document.querySelector({json.dumps(PARAMS + ' .g-cmp-summary')}); const m = s.querySelector('.g-mode-pill');
              const got = {{ mode: m.hidden ? null : m.textContent, text: s.querySelector('.g-sum-text').textContent }};
              return got.mode === {json.dumps(want['mode'])} && got.text === {json.dumps(want['text'])} ? got : null; }})()""",
            f"[{label}] summary {want}",
        )

    def tool_state(self, label: str) -> dict[str, Any]:
        sel = tool(label)
        return self.js(f"(() => {{ const b = document.querySelector({json.dumps(sel)}); return b ? {{ disabled: b.getAttribute('aria-disabled') === 'true', pressed: b.getAttribute('aria-pressed'), tip: b.dataset.tip, dot: Boolean(b.querySelector('.g-ib-dot')) }} : null; }})()")

    def ignored(self, schema: dict[str, Any], preview: dict[str, Any], label: str) -> None:
        """The tools of the params the mode ignores are grey; the other enum tools are not."""
        for p in schema["params"]:
            if p["advanced"] or p["type"] != "enum":
                continue
            state = self.tool_state(p["label"])
            if state["disabled"] != (p["name"] in preview["ignored"]):
                raise AssertionError(f"[{label}] the {p['label']} tool should be {'grey' if p['name'] in preview['ignored'] else 'usable'} in {preview['mode_label']}: {state}")

    # ------------------------------------------------------------------ every state, every width

    def states(self, width: int) -> None:
        """Each connection state draws, with its reason where the model is not offered (both widths)."""
        state = self.open("gen_ready", width)
        image = _instance(state, *IMAGE_INSTANCE)
        self.wait(self.tip_is(MODEL_BTN, f"切换模型 · {image['name']}（{image['served_name']}）"), "[gen_ready] cloud instance picked")
        self.composer(self.fx("schema_image"), "gen_ready")
        if width > 960:
            self.rail("gen_ready")
        self.shot("gen_ready-generate", width)

        for name in ("local_disabled", "local_connecting", "local_unreachable", "local_missing", "local_stopped"):
            state = self.open(name, width, conn="local")
            local = state["local_comfy"]
            pill = self.pill()
            if pill["tag"] != {"disabled": "未启用", "connecting": "连接中", "unreachable": "不可达", "connected": "已连接", "stopped": "已关闭"}[local["status"]]:
                raise AssertionError(f"[{name}] the pill should show the local status {local['status']}: {pill}")
            if local["models"]:
                model = local["models"][0]
                self.unavailable(f"{model['name']} 暂不能在本机生成", model["generate"]["reason"], name)
            else:
                self.unavailable(*LOCAL_OFF, name)
            self.shot(f"{name}-generate", width)

        self.open("local_ready", width, conn="local")
        self.composer(self.fx("schema_image_local"), "local_ready")
        self.summary(self.fx("preview_t2i"), "local_ready")
        self.shot("local_ready-generate", width)

        self.open("empty", width)
        self.unavailable(*LOCAL_OFF, "empty")
        self.click(f'{TOP} .g-seg-btn:nth-child(2)')
        self.unavailable("没有可用的云 GPU 图像 / 视频模型", "部署一台带图像或视频模型的机器，就绪后在这里直接生成。", "empty")
        acts = self.js(f"[...document.querySelectorAll({json.dumps(LAYER + ' .g-na button')})].map((b) => b.textContent)")
        if "部署设备" not in acts:
            raise AssertionError(f"[empty] the way to deploy should be offered: {acts}")
        self.shot("empty-generate", width)

    def rail(self, label: str) -> None:
        """On 生成 the nav is the icon rail: names hidden on screen but still each item's accessible name, and a
        tooltip with the name and its count; the 生成 panel is still named by its tab."""
        items = self.js("""[...document.querySelectorAll(".nav-item[data-tab]")].map((b) => {
          const t = b.querySelector(".nav-text"); const badge = b.querySelector(".nav-badge");
          return { tab: b.dataset.tab, name: t.textContent, shown: t.getBoundingClientRect().width > 1, tip: b.dataset.tip || null,
                   badge: badge && !badge.hidden ? badge.textContent : null };
        })""")
        for item in items:
            tip = f"{item['name']} · {item['badge']}" if item["badge"] else item["name"]
            name = self.ax_name(f'.nav-item[data-tab="{item["tab"]}"]')
            if item["shown"] or item["tip"] != tip or not name.startswith(item["name"]):
                raise AssertionError(f"[{label}] the rail item {item['tab']} should hide its text, say {tip!r} on hover and keep the name {item['name']!r}: {item}, name {name!r}")
        panel = self.ax_name("#generate")
        if not panel.startswith("生成"):
            raise AssertionError(f"[{label}] the 生成 panel should still be named by its tab: {panel!r}")

    # ------------------------------------------------------------------ cloud instance

    def cloud(self, width: int) -> None:
        state = self.open("gen_ready", width)
        listed = _listed(state)
        self.click(MODEL_BTN)
        rows = self.wait(f"(() => {{ const r = [...document.querySelectorAll({json.dumps(ROWS)})]; return r.length ? r.map((x) => x.querySelector('code').textContent) : null; }})()", "[gen_ready] model menu")
        if rows != [i["served_name"] for i in listed]:
            raise AssertionError(f"[gen_ready] the model menu should list {[i['served_name'] for i in listed]}: {rows}")
        self.shot("gen_ready-model-menu", width)
        self.click(MODEL_BTN)
        image = _instance(state, *IMAGE_INSTANCE)
        page = self.js("`${location.protocol}//${location.hostname}`")
        self.comfy_link(f"{page}:{image['comfy_ui']['port']}/", "gen_ready", open_tab=True)
        self.composer(self.fx("schema_image"), "gen_ready")
        recent = len(_shown_media(self.fx("jobs_image")))
        self.wait(f"document.querySelectorAll({json.dumps(RECENT)}).length === {recent}", "[gen_ready] recent results")
        caption = self.js(
            f"""(() => {{
              const d = new Date((window.__nowMs / 1000 - {RECENT_ENDED_AGO_S}) * 1000);
              const pad = (n) => String(n).padStart(2, "0");
              return {{ shown: document.querySelector({json.dumps(RECENT + " .g-rc-time")}).textContent, expected: `${{pad(d.getHours())}}:${{pad(d.getMinutes())}}` }};
            }})()"""
        )
        if caption["shown"] != caption["expected"]:
            raise AssertionError(f"[gen_ready] the recent item should show its end time {caption['expected']}, shows {caption['shown']}")
        # another client's running job: its elapsed time on the page's clock, no step details
        self.click(tab("result"))
        running = self.wait_result(lambda v: v["tag"] == "生成中", "another client's running job")
        elapsed = f"已用 {RUNNING_FOR_S // 60} 分 {RUNNING_FOR_S % 60} 秒"
        if running["meta"] != elapsed or "不是本页提交的" not in running["note"]:
            raise AssertionError(f"[gen_ready] the running job should show {elapsed!r} and say it is not this page's: {running}")
        self.shot("gen_ready-running-other", width)

    def rejected(self, width: int) -> None:
        self.open("gen_ready", width)
        self.composer(self.fx("schema_image"), "rejected")
        steps = next(p for p in self.fx("schema_image")["params"] if p["name"] == "steps")
        self.click(tool("高级"))
        self.set_value(f'{POP} input[id$="-steps"]', str(steps["max"] + 20))
        self.click(tool("高级"))
        self.click(SUBMIT)
        error = self.fx("error_rejected")["error"]
        expected = [error["message"], *error["details"]["reasons"]]
        shown = self.wait(
            f"(() => {{ const l = document.querySelector({json.dumps(PARAMS + ' .g-cmp-errs')}); return l && !l.hidden ? [...l.querySelectorAll('li')].map((x) => x.textContent) : null; }})()",
            "[rejected] reasons listed",
        )
        if shown != expected:
            raise AssertionError(f"[rejected] a refused submit should list {expected}: {shown}")
        self.shot("gen_ready-rejected", width)

    def stream(self, width: int) -> None:
        """Submit → 排队中 → step and stage → reload → the stage advances → 完成 with the image; then the video."""
        state = self.open("gen_ready", width)
        stages = self.fx("schema_image")["stages"]
        self.composer(self.fx("schema_image"), "stream")
        self.click(SUBMIT)
        self.wait_result(lambda v: v["tag"] == "排队中", "排队中 after submit")
        client = self.srv.api.submitted_client(*IMAGE_INSTANCE)
        if client is None:
            raise AssertionError("[stream] the submit carried no client id")
        self.release(client, 4)  # status, execution_start, executing (stage 1), progress 1/2
        self.wait_result(lambda v: v["stage"] == stages[0] and "第 1/2 步" in v["meta"] and f"阶段 1/{len(stages)}" in v["meta"], "step and stage 1")
        self.shot("gen-stream-step", width)

        opened = self.srv.api.connections(client)
        self.cdp.reload_and_wait_ready(width)
        deadline = time.monotonic() + 10.0
        while self.srv.api.connections(client) <= opened:
            if time.monotonic() >= deadline:
                raise AssertionError("[stream] the page did not reopen its event stream with the same id after reload")
            time.sleep(0.05)
        self.wait_result(lambda v: v["tag"] == "生成中", "生成中 resumed from the job list after reload")
        self.release(client, 3)  # progress 2/2, executing (stage 2), progress 1/2
        self.wait_result(lambda v: v["stage"] == stages[1] and f"阶段 2/{len(stages)}" in v["meta"], "stage 2 after reload")
        self.shot("gen-stream-resumed", width)

        self.js(END_CARD_START_JS)
        self.release(client, None)
        own = next(j for j in self.fx("jobs_image_completed")["jobs"] if j["id"] == self.fx("submit")["prompt_id"])
        done = self.wait_result(lambda v: v["tag"] == "完成" and v["img"] is not None, "完成 with the image")
        seen = self.js(END_CARD_SEEN_JS)
        if not straight_to_picture(seen):
            raise AssertionError(f"[stream] the job ending on the page should go from its progress card straight to the picture: {seen}")
        if done["img"] != own["media"]["url"] or not done["img"].startswith(f"/api/generate/{IMAGE_INSTANCE[0]}/{IMAGE_INSTANCE[1]}/media?"):
            raise AssertionError(f"[stream] the image should load from the manager media address {own['media']['url']}, got {done['img']}")
        recent = len(_shown_media(self.fx("jobs_image_completed")))
        self.wait(f"document.querySelectorAll({json.dumps(RECENT)}).length === {recent}", "[stream] the result joins 最近")
        self.shot("gen-stream-done", width)

        video = _instance(state, *VIDEO_INSTANCE)
        self.pick_model(video["served_name"])
        self.composer(self.fx("schema_video"), "video")
        page = self.js("`${location.protocol}//${location.hostname}`")
        self.comfy_link(f"{page}:{video['comfy_ui']['port']}/", "video", open_tab=False)
        job = _shown_media(self.fx("jobs_video"))[0]
        self.wait(f"document.querySelectorAll({json.dumps(RECENT)}).length === 1", "[video] recent results")
        self.click(f"{RECENT} .g-rc-view")
        shown = self.wait_result(lambda v: v["video"] is not None, "the video result")
        if shown["video"] != {"src": job["media"]["url"], "controls": True}:
            raise AssertionError(f"[video] a finished video should play with controls from {job['media']['url']}: {shown}")
        self.shot("gen-video-result", width)

    def steady(self, width: int) -> None:
        """While this page's job runs, its progress events change only what they say: the progress card (queued →
        running too), its step list, the history card and the record detail, and the recent rail keep their nodes —
        spinners keep turning (in phase with the page clock) and pictures do not reload; when the job ends, the other
        history cards are kept as they were."""
        self.open("gen_ready", width)
        self.composer(self.fx("schema_image"), "steady")
        self.click(SUBMIT)
        own = self.fx("submit")["prompt_id"]
        self.wait_result(lambda v: v["tag"] == "排队中", "排队中 after submit")
        card = {"card": f"{LAYER} .g-prog"}
        self.remember(card)
        client = self.srv.api.submitted_client(*IMAGE_INSTANCE)
        self.release(client, 4)  # status, execution_start, executing (stage 1), progress 1/2
        self.wait_result(lambda v: "第 1/2 步" in v["meta"], "[steady] step 1/2")
        self.kept(card, "steady: queued → running")
        running = {**card, "spinner": f"{LAYER} .g-prog .g-spin", "steps": f"{LAYER} .g-steps", "rail": f"{SIDE} .g-rc img", "run": f"{SIDE} .g-rc-run .g-spin"}
        self.remember(running)
        self.release(client, 1)  # progress 2/2, same stage
        self.wait_result(lambda v: "第 2/2 步" in v["meta"], "[steady] step 2/2")
        self.kept(running, "steady: result view, a step")

        self.click(tab("history"))
        own_card = f'{LAYER} .g-hc[data-id="{own}"]'
        live = f"{own_card} .g-hc-badge [data-live]"
        before = self.wait(f"(document.querySelector({json.dumps(live)}) || {{}}).textContent", "[steady] the card says the job runs (the list read at its start)")
        self.click(own_card)
        # the detail once its read has answered (here: no record yet for the fixture's own job)
        self.wait(f"document.querySelector('{SIDE} .g-dt-over .g-spin') && !document.querySelector('{SIDE} .g-dt-note .g-spin')", "[steady] detail of the running job")
        history = {"cards": f"{LAYER} .g-hc", "pictures": f"{LAYER} .g-hgrid img", "badge": f"{own_card} .g-spin", "detail": f"{SIDE} .g-dt", "over": f"{SIDE} .g-dt-over .g-spin"}
        self.remember(history)
        self.release(client, 3)  # executing (stage 2), progress 1/2, progress 2/2
        after = self.wait(f"(() => {{ const t = document.querySelector({json.dumps(live)}).textContent; return t !== {json.dumps(before)} ? t : null; }})()", "[steady] the card's percentage moves")
        detail = self.text(f"{SIDE} .g-dt-over")
        if detail != f"生成中 {after}":
            raise AssertionError(f"[steady] the detail should say 生成中 {after}: {detail!r}")
        self.kept(history, "steady: history view, three events")
        self.spinners_in_phase("steady")
        self.shot("gen-steady-history", width)

        # the job ends: its card changes, the others are kept as they were
        others = {"others": ", ".join(f'{LAYER} .g-hc[data-id="{j["id"]}"]' for j in self.fx("jobs_image_in_progress")["jobs"] if j["id"] != own)}
        self.remember(others)
        self.release(client, None)
        self.wait(f"document.querySelector('{own_card} img')", "[steady] the finished job's card shows its picture")
        self.kept(others, "steady: the other cards when a job finishes")

    def cancel_own(self, width: int) -> None:
        """This page's job cancelled while queued leaves the instance's list: 结果 no longer shows it (it falls back to
        the newest finished record), a reload no longer resumes it."""
        self.open("gen_ready", width)
        self.composer(self.fx("schema_image"), "cancel")
        self.click(SUBMIT)
        own = self.fx("submit")["prompt_id"]
        self.wait_result(lambda v: v["tag"] == "排队中", "排队中 after submit")
        self.click(f'{HEAD} [data-act="cancel"]')
        self.toast(f"已从队列取消 {_no(own)}", "cancel")
        # the list the instance answers once the queued job is gone (fixture_api: the pending list without it)
        newest = _shown_media({"jobs": [j for j in self.fx("jobs_image_pending")["jobs"] if j["id"] != own]})[0]
        self.wait_result(lambda v: v["tag"] == "完成" and v["img"] == newest["media"]["url"], "[cancel] 结果 falls back to the newest finished record")
        shown = self.text(LAYER) + self.text(FOOT)
        kept = self.js(f"sessionStorage.getItem({json.dumps('colab.generate.prompt.' + '/'.join(IMAGE_INSTANCE))})")
        if kept is not None or _no(own) in shown or _no(newest["id"]) not in shown:
            raise AssertionError(f"[cancel] the cancelled job should be forgotten (shown {shown!r}, kept for reload {kept!r})")
        self.shot("gen-cancel-queued", width)

    def lost(self, width: int) -> None:
        """The model stops being offered while this page's job runs: its reason replaces the composer."""
        self.open("gen_ready", width)
        self.composer(self.fx("schema_image"), "lost")
        self.click(SUBMIT)
        self.wait_result(lambda v: v["tag"] == "排队中", "排队中 after submit")
        self.release(self.srv.api.submitted_client(*IMAGE_INSTANCE), 2)  # status, execution_start
        self.wait_result(lambda v: v["tag"] == "生成中", "生成中")
        self.srv.current_name = "gen_lost"
        inst = _instance(self.srv.fixtures["gen_lost"], *IMAGE_INSTANCE)
        reason = inst["generate"]["reason"]
        bar = self.wait(
            f"(() => {{ const b = document.querySelector({json.dumps(BAR)}); const f = document.querySelector({json.dumps(PARAMS)}); return b && !b.hidden && f.hidden ? b.textContent : null; }})()",
            "[gen_lost] reason in place of the composer",
        )
        if inst["name"] not in bar or reason not in bar:
            raise AssertionError(f"[gen_lost] the bar should name {inst['name']} and say {reason!r}: {bar}")
        shown = self.wait_result(lambda v: v["tag"] == "已不可用", "已不可用")
        if reason not in shown["note"]:
            raise AssertionError(f"[gen_lost] the job should say the model is gone because {reason!r}: {shown}")
        self.comfy_off(inst["comfy_ui"]["reason"], "gen_lost")
        self.shot("gen-lost", width)

    def failed(self, width: int) -> None:
        """This page's job fails at the instance: 失败 with the instance's error text, parameters kept."""
        self.open("gen_ready", width)
        self.composer(self.fx("schema_image"), "failed")
        prompt = self.fx("ws_image_failed")["prompt"]
        self.set_value(PROMPT, prompt)
        self.click(SUBMIT)
        self.wait_result(lambda v: v["tag"] == "排队中", "排队中 after submit")
        self.release(self.srv.api.submitted_client(*IMAGE_INSTANCE), None)
        own = next(j for j in self.fx("jobs_image_failed")["jobs"] if j["id"] == self.fx("submit")["prompt_id"])
        shown = self.wait_result(lambda v: v["tag"] == "失败", "失败 after the instance reported the error")
        form = self.js(f"({{ prompt: document.querySelector({json.dumps(PROMPT)}).value, submit: !document.querySelector({json.dumps(SUBMIT)}).disabled }})")
        if shown["error"] != own["error"] or form != {"prompt": prompt, "submit": True}:
            raise AssertionError(f"[failed] 失败 should show the instance's error {own['error']!r} with the parameters kept: {shown}, {form}")
        self.shot("gen-failed", width)

    def reasons(self, width: int) -> None:
        state = self.open("gen_reasons", width)
        listed = _listed(state)
        self.click(MODEL_BTN)
        rows = self.wait(
            f"(() => {{ const r = [...document.querySelectorAll({json.dumps(ROWS)})]; return r.length === {len(listed)} ? r.map((x) => ({{ off: x.classList.contains('is-off'), why: (x.querySelector('.g-mrow-why') || {{}}).textContent }})) : null; }})()",
            "[gen_reasons] model rows",
        )
        if rows != [{"off": True, "why": i["generate"]["reason"]} for i in listed]:
            raise AssertionError(f"[gen_reasons] every row should be off with its reason: {rows}")
        self.shot("gen_reasons-model-menu", width)
        self.click(MODEL_BTN)
        first = listed[0]
        machine = next(m for m in state["machines"] if any(i is first for i in m["instances"]))
        self.unavailable(f"{first['name']}（{machine['label']}）暂不可用", first["generate"]["reason"], "gen_reasons")
        self.shot("gen_reasons-generate", width)
        # the third has no entry workflow, but its native interface is open
        self.pick_model(listed[2]["served_name"])
        page = self.js("`${location.protocol}//${location.hostname}`")
        self.comfy_link(f"{page}:{listed[2]['comfy_ui']['port']}/", "gen_reasons", open_tab=False)

    def not_ready(self, width: int) -> None:
        state = self.open("image_deploy", width)
        inst = _listed(state)[0]
        self.wait(f"document.querySelector({json.dumps(COMFY)})", "[image_deploy] top")
        self.comfy_off(inst["comfy_ui"]["reason"], "image_deploy")
        self.shot("image_deploy-generate", width)

    # ------------------------------------------------------------------ local ComfyUI

    def local_states(self, width: int) -> None:
        state = self.open("local_unreachable", width, conn="local")
        local = state["local_comfy"]
        pill = self.pill()
        if pill != {"tag": "不可达", "tip": f"不可达 · {local['reason']}", "addr": local["url"].split("//", 1)[1], "queue": None, "retry": True}:
            raise AssertionError(f"[local_unreachable] the pill should say 不可达 with its reason and offer 重试: {pill}")
        self.click(f'{TOP} [aria-label="重试连接"]')
        self.toast(f"仍然不可达：{self.fx('local_test_failed')['reason']}", "local_unreachable")
        self.comfy_off("本机 ComfyUI 不可达", "local_unreachable")
        self.shot("local_unreachable-retry", width)

        state = self.open("local_missing", width, conn="local")
        self.click(MODEL_BTN)
        rows = self.wait(f"(() => {{ const r = [...document.querySelectorAll({json.dumps(ROWS)})]; return r.length ? r.map((x) => (x.querySelector('.g-mrow-why') || {{}}).textContent) : null; }})()", "[local_missing] model menu")
        if rows != [m["generate"]["reason"] for m in state["local_comfy"]["models"]]:
            raise AssertionError(f"[local_missing] each local model row should give its reason: {rows}")
        self.shot("local_missing-model-menu", width)

        self.open("local_connecting", width, conn="local")
        if not self.exists(f"{MODEL_BTN} .g-skel-tag"):
            raise AssertionError("[local_connecting] the model's tag should wait (skeleton) while connecting")

        self.open("local_ready", width, conn="local", host=LAN_PAGE_HOST)
        self.comfy_off(LOCAL_ONLY_HERE, "local_ready from the LAN")

        self.open("local_disabled", width, conn="local")
        self.click(f'{LAYER} .g-na button')
        self.wait(f"!document.querySelector({json.dumps(SHEET)}).hidden && !document.querySelector({json.dumps(SHEET + ' [role=switch]')}).checked", "[local_disabled] settings with the switch off")
        self.shot("local_disabled-settings", width)

    def local_ready(self, width: int) -> None:
        """The user's PC: connected, the optional enhancer and 4K weights missing — their switches explain why."""
        state = self.open("local_ready", width, conn="local")
        local = state["local_comfy"]
        schema = self.fx("schema_image_local")
        pill = self.pill()
        if pill != {"tag": "已连接", "tip": None, "addr": local["url"].split("//", 1)[1], "queue": f"执行 {local['running']} · 排队 {local['pending']}", "retry": False}:
            raise AssertionError(f"[local_ready] the pill should show the connection and its queue: {pill}")
        self.comfy_link(local["url"], "local_ready", open_tab=False)
        self.composer(schema, "local_ready")
        self.summary(self.fx("preview_t2i"), "local_ready")
        self.ignored(schema, self.fx("preview_t2i"), "local_ready")
        for p in schema["params"]:
            if p["type"] != "bool" or not p["requires"]:
                continue
            reason = next(r["reason"] for r in p["requires"] if r["media_param"] is None or r["media_present"] is False)
            state_ = self.tool_state(p["label"])
            if state_ != {"disabled": True, "pressed": None, "tip": f"{p['label']} · 不可用：{reason}", "dot": True}:
                raise AssertionError(f"[local_ready] {p['label']} should be blocked with {reason!r}: {state_}")
        enhance = next(p for p in schema["params"] if p["name"] == "enhance")
        self.click(tool(enhance["label"]))
        pop = self.wait(f"(() => {{ const p = document.querySelector({json.dumps(POP)}); return p.hidden ? null : {{ text: p.querySelector('.g-pop-text').textContent, settings: Boolean(p.querySelector('.g-btn')) }}; }})()", "[local_ready] blocked popover")
        if pop != {"text": enhance["requires"][0]["reason"], "settings": True}:
            raise AssertionError(f"[local_ready] the 增强 popover should give the reason and 打开本机设置: {pop}")
        self.shot("local_ready-enhance-blocked", width)
        self.click(tool(enhance["label"]))

    def wait_polls(self, count: int, label: str) -> None:
        """Until the page has asked for /api/state `count` more times (each answer before the last is drawn)."""
        target = self.srv.state_requests + count
        deadline = time.monotonic() + 15.0
        while self.srv.state_requests < target:
            if time.monotonic() >= deadline:
                raise AssertionError(f"[{label}] the page did not poll /api/state {count} times")
            time.sleep(0.05)

    def uploads_mask(self, width: int) -> None:
        """Polls keep the form; uploads (done, failed), 编辑 summary, the mask on image 1, then 参考生成 keeping it unused."""
        self.open("local_ready", width, conn="local")
        schema = self.fx("schema_image_local")
        self.composer(schema, "uploads")
        file_input = f'{PARAMS} .g-att-tray[data-media="images"] input[type=file]'
        # the upload bug: a poll must not replace the form's nodes (a picked file, a focused box, a typed value)
        self.js(f"""(() => {{ window.__genInput = document.querySelector({json.dumps(file_input)}); const t = document.querySelector({json.dumps(PROMPT)});
          window.__genPrompt = t; t.focus(); t.value = "轮询期间正在输入"; t.dispatchEvent(new Event("input", {{ bubbles: true }})); }})()""")
        self.wait_polls(2, "uploads")
        kept = self.js(f"""(() => {{ const t = document.querySelector({json.dumps(PROMPT)});
          return {{ input: window.__genInput === document.querySelector({json.dumps(file_input)}) && window.__genInput.isConnected,
                    prompt: window.__genPrompt === t && t.value === "轮询期间正在输入" && document.activeElement === t }}; }})()""")
        if kept != {"input": True, "prompt": True}:
            raise AssertionError(f"[uploads] a state poll replaced the form's nodes (file input / focused prompt): {kept}")
        first = (832, 624)  # image 1's size: the mask file must have it
        images = [_png(self.files / "cottage.png", *first, 60), _png(self.files / "portrait.png", 512, 768, 140)]
        self.upload(file_input, images)
        chips = self.wait(
            f"(() => {{ const c = [...document.querySelectorAll({json.dumps(PARAMS + ' .g-att')})]; return c.length === 2 && !c.some((x) => x.classList.contains('is-uploading')) ? c.map((x) => x.querySelector('.g-att-no').textContent) : null; }})()",
            "[uploads] two images uploaded",
        )
        if chips != ["图1", "图2"]:
            raise AssertionError(f"[uploads] the images should be numbered 图1 图2: {chips}")
        self.wait(f"document.querySelector({json.dumps(LAYER)}).classList.contains('is-overlay') && document.querySelector('{ROOT} .g-mp-wrap')", "[uploads] image 1 on the stage")
        self.summary(self.fx("preview_edit"), "uploads")
        self.ignored(schema, self.fx("preview_edit"), "uploads")
        enhance = next(p for p in schema["params"] if p["name"] == "enhance")
        i2i = next(r["reason"] for r in enhance["requires"] if r["media_present"] is True)
        if self.tool_state(enhance["label"])["tip"] != f"{enhance['label']} · 不可用：{i2i}":
            raise AssertionError(f"[uploads] with images 增强 needs the I2I enhancer: {self.tool_state(enhance['label'])}")
        self.shot("local-uploads-edit", width)

        notes = self.files / "notes.txt"
        notes.write_text("not an image", encoding="utf-8")
        self.upload(file_input, [notes])
        failed = self.wait(f"(() => {{ const l = document.querySelector({json.dumps(PARAMS + ' .g-att-tray .g-att-errs')}); return l && !l.hidden ? l.textContent : null; }})()", "[uploads] failed file")
        note = self.text(f"{PARAMS} .g-go-note")
        if "不是图片文件" not in failed or note != "先移除上传失败的文件" or not self.js(f"document.querySelector({json.dumps(SUBMIT)}).disabled"):
            raise AssertionError(f"[uploads] a failed file should be named with its reason and block 生成: {failed!r}, {note!r}")
        self.shot("local-upload-failed", width)
        self.click(f"{PARAMS} .g-att.is-failed .g-att-x")
        self.wait(f"!document.querySelector({json.dumps(SUBMIT)}).disabled", "[uploads] 生成 usable again")

        self.click(f'{HEAD} [aria-label="绘制遮罩"]')
        self.wait(f"document.querySelector({json.dumps(HEAD + ' .g-paint-bar')})", "[mask] paint bar")
        strokes = []
        for i in range(6):
            y = 0.4 + i * 0.05
            strokes += [(0.35, y), (0.6, y)] if i % 2 == 0 else [(0.6, y), (0.35, y)]
        self.drag(f"{ROOT} .g-mp-mask", strokes)
        self.wait(f"document.querySelector({json.dumps(FOOT + ' .g-mask-legend img')}).getAttribute('src').startsWith('data:image/png')", "[mask] export preview")
        if self.js(f"document.querySelector({json.dumps(HEAD + ' [aria-label=\"撤销\"]')}).getAttribute('aria-disabled')") == "true":
            raise AssertionError("[mask] a stroke should make 撤销 available")
        self.shot("local-mask-painting", width)
        self.click(f"{HEAD} .g-paint-done .is-primary")
        self.wait(f"document.querySelector({json.dumps(tab('image'))}).textContent === '图1 · 遮罩'", "[mask] tab names the mask")
        self.summary(self.fx("preview_inpaint"), "mask")
        mask = self.tool_state("遮罩")
        if not mask["dot"] or mask["disabled"]:
            raise AssertionError(f"[mask] the 遮罩 tool should show the drawn mask: {mask}")
        sent = [u for u in self.srv.api.uploads(*LOCAL) if u["name"] == "mask.png"]
        if [u["png"] for u in sent] != [first]:
            raise AssertionError(f"[mask] the mask file should be a PNG of image 1's size {first}: {sent}")
        self.shot("local-mask-saved", width)

        ref_mode = next(p for p in schema["params"] if p["name"] == "ref_mode")
        reference = next(o for o in ref_mode["options"] if o["value"] == "reference")
        self.click(tool(ref_mode["label"]))
        self.js(f"[...document.querySelectorAll({json.dumps(POP + ' .g-opt')})].find((o) => o.textContent.includes({json.dumps(reference['label'])})).click()")
        preview = self.fx("preview_mask_ignored")
        self.summary(preview, "reference")
        self.ignored(schema, preview, "reference")
        # the 底图 mark follows the preview's base: none in a mode that makes a new picture
        marks = self.js(f"[...document.querySelectorAll('{PARAMS} .g-att-tray[data-media=\"images\"] .g-att')].map((c) => [Boolean(c.querySelector('.g-att-base')), c.classList.contains('is-first')])")
        if preview["base"] is not None or marks != [[False, False]] * 2:
            raise AssertionError(f"[reference] no image is the base here (preview base {preview['base']!r}): marks {marks}")
        mask = self.tool_state("遮罩")
        # kept: still clickable (to clear it), with a warning dot and the reason it is unused
        if mask["disabled"] or not mask["dot"] or f"当前模式「{preview['mode_label']}」不使用遮罩；已保留" not in mask["tip"]:
            raise AssertionError(f"[reference] the kept mask should be unused in {preview['mode_label']}: {mask}")
        foot = self.text(f"{FOOT} .g-foot-r")
        if foot != "当前模式不使用遮罩，已保留":
            raise AssertionError(f"[reference] the stage should say the mask is kept but unused: {foot!r}")
        self.wait(f"getComputedStyle(document.querySelector('{ROOT} .g-mp-mask')).opacity === '0'", "[reference] the unused mask is not drawn over image 1")
        self.shot("local-reference-mask-kept", width)

    def offered_flip(self, width: int) -> None:
        """The local model stops being offered for a poll or two (re-probed after 本机设置 is saved) and comes back:
        the typed prompt and the uploaded image are still there, in the same composer."""
        self.open("local_ready", width, conn="local")
        self.composer(self.fx("schema_image_local"), "flip")
        self.set_value(PROMPT, "切换前写好的提示词")
        self.upload(f'{PARAMS} .g-att-tray[data-media="images"] input[type=file]', [_png(self.files / "flip.png", 640, 480, 90)])
        self.wait(f"document.querySelectorAll('{PARAMS} .g-att').length === 1 && !document.querySelector('{PARAMS} .g-att.is-uploading')", "[flip] image uploaded")
        # one image: no tag to write (the model's own rule) and no base to tell apart, though the preview names one
        preview = self.fx("preview_edit")
        self.summary(preview, "flip")
        one = self.js(f"""(() => {{ const t = document.querySelector('{PARAMS} .g-att-tray[data-media="images"]'); const c = t.querySelector('.g-att');
          return {{ key: Boolean(c.querySelector('.g-att-ins')), usage: !t.querySelector('.g-att-tip').hidden, base: Boolean(c.querySelector('.g-att-base')), ring: c.classList.contains('is-first') }}; }})()""")
        if preview["base"] != "images" or one != {"key": False, "usage": False, "base": False, "ring": False}:
            raise AssertionError(f"[flip] one image should have no insert key, usage line, 底图 or ring: {one}")
        self.js(f"window.__genFlip = document.querySelector({json.dumps(PROMPT)})")
        self.srv.current_name = "local_connecting"
        self.wait(f"document.querySelector({json.dumps(PARAMS)}).hidden", "[flip] composer hidden while not offered")
        self.srv.current_name = "local_ready"
        kept = self.wait(
            f"""(() => {{ const f = document.querySelector({json.dumps(PARAMS)}); const t = document.querySelector({json.dumps(PROMPT)});
              return f.hidden ? null : {{ same: t === window.__genFlip, prompt: t.value, chips: document.querySelectorAll('{PARAMS} .g-att').length }}; }})()""",
            "[flip] composer back",
        )
        if kept != {"same": True, "prompt": "切换前写好的提示词", "chips": 1}:
            raise AssertionError(f"[flip] the composer should come back with what was typed and uploaded: {kept}")
        self.shot("local-offered-again", width)

    def history(self, width: int) -> None:
        """Filters, a record's detail, multi-select with its confirmation, clear, and cancelling a running job."""
        self.open("local_ready", width, conn="local")
        jobs = self.fx("jobs_local")["jobs"]
        self.wait(f"document.querySelector({json.dumps(tab('history') + ' .g-vtab-count')}).textContent === '{len(jobs)}'", "[history] count on the tab")
        self.click(tab("history"))
        self.wait(f"document.querySelectorAll('{LAYER} .g-hc').length === {len(jobs)}", "[history] cards")
        chips = self.js(f"[...document.querySelectorAll('{LAYER} .g-fchip')].map((c) => c.textContent)")
        modes: list[str] = []
        for j in jobs:
            if j["mode_label"] and j["mode_label"] not in modes:
                modes.append(j["mode_label"])
        group = lambda j: "done" if j["status"] == "completed" else "failed" if j["status"] == "failed" else "active" if j["status"] in ("pending", "in_progress") else "other"  # noqa: E731
        want = [f"全部{len(jobs)}", *[f"{m}{sum(1 for j in jobs if j['mode_label'] == m)}" for m in modes],
                *[f"{label}{sum(1 for j in jobs if group(j) == key)}" for key, label in (("done", "成功"), ("failed", "失败"), ("active", "进行中"))]]
        if chips != want:
            raise AssertionError(f"[history] the filters should count the list: {chips} != {want}")

        detail = self.fx("job_inpaint")
        self.click(f'{LAYER} .g-hc[data-id="{detail["job"]["id"]}"]')
        shown = self.wait(
            f"""(() => {{ const d = document.querySelector('{SIDE} .g-dt'); if (!d || d.querySelector('.g-dt-head b').textContent !== '{_no(detail['job']['id'])}' || !d.querySelector('.g-dt-prompt')) return null;
              return {{ prompt: d.querySelector('.g-dt-prompt').textContent, kv: [...d.querySelectorAll('.g-dt-kv dt')].map((x) => x.textContent),
                        thumbs: d.querySelectorAll('.g-dt-thumb').length, mask: Boolean(d.querySelector('.g-dt-mask')) }}; }})()""",
            "[history] detail of the inpaint record",
        )
        if shown["prompt"] != detail["params"]["prompt"] or "源自" not in shown["kv"] or shown["thumbs"] != len(detail["params"]["images"]) or not shown["mask"]:
            raise AssertionError(f"[history] the detail should show the record's prompt, 源自, images and mask: {shown}")
        # the ring on 图1: the record's own preview says its picture was made on it (inpaint), not for a new picture
        self.wait(f"(() => {{ const t = [...document.querySelectorAll('{SIDE} .g-dt-thumb')]; return t.length === {len(detail['params']['images'])} && t.map((x) => x.classList.contains('is-first')).join() === 'true,{','.join(['false'] * (len(detail['params']['images']) - 1))}'; }})()",
                  f"[history] the ring on 图1 of {_no(detail['job']['id'])} (preview base {self.fx('preview_inpaint')['base']!r})")
        self.shot("local-history-detail", width)
        # a record lists only the parameters its mode used (the manager's preview for its parameters)
        params = self.fx("schema_image_local")["params"]
        # 步数 is what the run used (the record's `steps`), marked 自动 when the record asked for the automatic choice
        # (the input's min, 0); a job still in flight has no number yet and says 自动 — never the submitted 0
        steps_param = next(p for p in params if p["steps"])
        auto = steps_param["min"]
        for record in ("job_inpaint", "job_running"):
            job = self.fx(record)
            if job["params"][steps_param["name"]] != auto:
                raise AssertionError(f"[history] {record} should ask for the automatic steps ({auto}) for this check")
            want = "自动" if job["steps"] is None else f"{job['steps']}（自动）"
            self.click(f'{LAYER} .g-hc[data-id="{job["job"]["id"]}"]')
            got = self.wait(
                f"""(() => {{ const d = document.querySelector('{SIDE} .g-dt'); if (!d || d.querySelector('.g-dt-head b').textContent !== '{_no(job['job']['id'])}') return null;
                  const dt = [...d.querySelectorAll('.g-dt-kv dt')].find((x) => x.textContent === {json.dumps(steps_param['label'])}); return dt ? dt.nextElementSibling.textContent : null; }})()""",
                f"[history] 步数 of {record}",
            )
            if got != want:
                raise AssertionError(f"[history] {record} should show 步数 {want!r}, shows {got!r}")
        labels = {p["name"]: p["label"] for p in params}
        listed = {p["name"] for p in params if p["type"] != "media" and not p["seed"] and not p["multiline"]}  # the rows of the table
        for record, preview in (("job_inpaint", "preview_inpaint"), ("job_t2i", "preview_t2i")):
            job = self.fx(record)
            unused = [labels[n] for n in self.fx(preview)["ignored"]]
            used = [labels[n] for n in job["params"] if n in listed and n not in self.fx(preview)["ignored"]]
            self.click(f'{LAYER} .g-hc[data-id="{job["job"]["id"]}"]')
            self.wait(
                f"""(() => {{ const d = document.querySelector('{SIDE} .g-dt'); if (!d || d.querySelector('.g-dt-head b').textContent !== '{_no(job['job']['id'])}') return null;
                  const shown = [...d.querySelectorAll('.g-dt-kv dt, .g-dt-label')].map((x) => x.firstChild.textContent);
                  return {json.dumps(unused)}.every((l) => !shown.includes(l)) && {json.dumps(used)}.every((l) => shown.includes(l)); }})()""",
                f"[history] {record} lists {used} and leaves out {unused}",
            )
        gone = self.fx("job_reference")
        # the record's own preview (its base) is read once its detail is shown: its answer is awaited before the rings are read
        self.js("performance.clearResourceTimings()")
        self.click(f'{LAYER} .g-hc[data-id="{gone["job"]["id"]}"]')
        self.wait(f"document.querySelector('{SIDE} .g-dt-kv') && document.querySelector('{SIDE} .g-dt-kv').textContent.includes('{_no(GONE_SOURCE)}（已不在历史里）')", "[history] a deleted source")
        self.wait("performance.getEntriesByType('resource').some((e) => /\\/preview$/.test(e.name))", f"[history] the preview of {_no(gone['job']['id'])} answered")
        # no ring where the run made a new picture (its preview has no base); the old fixed rule rang 图1 of every record
        # read two frames after that answer, once the page has drawn what it said
        rings = self.wait(f"""new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(() => {{ const d = document.querySelector('{SIDE} .g-dt'); const t = [...d.querySelectorAll('.g-dt-thumb')];
          done(d.querySelector('.g-dt-head b').textContent === '{_no(gone['job']['id'])}' && t.length === {len(gone['params']['images'])} ? t.map((x) => x.classList.contains('is-first')) : null); }})))""",
                          f"[history] the images of {_no(gone['job']['id'])}")
        if any(rings):
            raise AssertionError(f"[history] a record that made a new picture has no base, so no ring (preview base {self.fx('preview_reference')['base']!r}): {rings}")

        done = [j["id"] for j in jobs if j["status"] in ("completed", "failed")][:2]
        for job_id in done:
            self.click(f'{LAYER} .g-hc[data-id="{job_id}"] .g-hc-check input')
            self.wait(f"document.querySelector('{LAYER} .g-hc[data-id=\"{job_id}\"]').classList.contains('is-picked')", f"[history] {job_id} picked")
        self.wait(f"document.querySelector('{HEAD} .g-pick-count').textContent === '已选 2 条'", "[history] 已选 2 条")
        self.shot("local-history-picked", width)
        self.click(f'{HEAD} [aria-label="删除所选 2 条"]')
        dialog = self.wait(f"(() => {{ const c = document.querySelector({json.dumps(CONFIRM)}); return c.hidden ? null : {{ title: c.querySelector('h2').textContent, thumbs: c.querySelectorAll('.g-cf-thumb').length }}; }})()", "[history] confirmation")
        if dialog != {"title": "删除所选 2 条记录？", "thumbs": 2}:
            raise AssertionError(f"[history] the confirmation should list the 2 records: {dialog}")
        self.shot("local-history-confirm-delete", width)
        self.click(f"{CONFIRM} .g-btn.is-danger")
        self.toast(_deleted(self.fx("delete"), "已删除"), "history")
        jobs = [j for j in jobs if j["id"] not in done]
        self.wait(f"document.querySelectorAll('{LAYER} .g-hc').length === {len(jobs)} && !document.querySelector('{LAYER} .g-hc[data-id=\"{done[0]}\"]')", "[history] the deleted cards gone")

        self.click(f'{HEAD} [aria-label="清空历史"]')
        body = self.wait(f"(() => {{ const c = document.querySelector({json.dumps(CONFIRM)}); return c.hidden ? null : c.querySelector('.g-modal-body p').textContent; }})()", "[history] clear confirmation")
        active = sum(1 for j in jobs if j["status"] in ("pending", "in_progress"))
        if body != f"将删除 {len(jobs) - active} 条记录；进行中的 {active} 个任务不受影响。":
            raise AssertionError(f"[history] clearing should count what it removes and keep the running ones: {body!r}")
        self.click(f"{CONFIRM} .g-btn.is-danger")
        self.toast(_deleted(self.fx("clear"), "历史已清空：删除了"), "history")

        running = self.fx("job_running")["job"]["id"]
        self.click(f'{LAYER} .g-hc[data-id="{running}"]')
        self.wait(f"document.querySelector('{SIDE} [data-act=\"cancel\"]')", "[history] cancel offered for the running job")
        self.click(f'{SIDE} [data-act="cancel"]')
        self.toast(f"已取消 {_no(running)}：正在执行的任务已中断，没有结果", "history")

    def deletes(self, width: int) -> None:
        """删除 where a record is seen: on a recent item and a history card on hover (as on 结果's toolbar), through the
        same confirmation; deleting the record 结果 shows falls back to what 结果 shows without a pick (here the job
        running on the ComfyUI). A cloud instance that drops the records only: its reason is the toast, and 删除 says so
        from then on."""
        self.open("local_ready", width, conn="local")
        shown = _shown_media(self.fx("jobs_local"))
        item = f'{SIDE} .g-rc[data-id="{shown[0]["id"]}"]'
        self.wait(f"document.querySelector({json.dumps(item)})", "[deletes] recent item")
        if not self.exists(f"{item} .g-rc-del"):
            raise AssertionError("[deletes] a recent item should offer 删除")
        self.click(f"{item} .g-rc-view")
        self.wait_result(lambda v: v["tag"] == "完成" and v["img"] == shown[0]["media"]["url"], "[deletes] the record on 结果")
        if self.opacity(f"{item} .g-rc-del") != "0":
            raise AssertionError("[deletes] a recent item's 删除 should wait for the pointer")
        self.hover(f"{item} .g-rc-view")
        self.wait(f"getComputedStyle(document.querySelector('{item} .g-rc-del')).opacity === '1'", "[deletes] 删除 on the hovered recent item")
        self.shot("local-recent-delete", width)
        self.click(f"{item} .g-rc-del")
        dialog = self.confirm_dialog("deletes")
        if dialog != {"title": f"删除记录 {_no(shown[0]['id'])}？", "note": "记录和它保存的输出文件一起删除，不能撤销。若这台 ComfyUI 的生成节点是旧版本，只能删除记录、输出文件保留，删除后会说明。"}:
            raise AssertionError(f"[deletes] the confirmation should name the record and say its files go too: {dialog}")
        rest = {"rest": ", ".join(f'{SIDE} .g-rc[data-id="{j["id"]}"] img' for j in shown[1:])}
        self.remember(rest)
        self.click(f"{CONFIRM} .g-btn.is-danger")
        self.toast(_deleted(self.fx("delete"), "已删除"), "deletes")
        self.wait_result(lambda v: v["tag"] == "生成中", "[deletes] 结果 falls back to the running job")
        self.wait(f"!document.querySelector({json.dumps(item)})", "[deletes] the record gone from 最近")
        self.kept(rest, "deletes: the recent items left")

        self.click(tab("history"))
        card = f'{LAYER} .g-hc[data-id="{shown[1]["id"]}"]'
        self.wait(f"document.querySelector({json.dumps(card)})", "[deletes] history card")
        running = [j["id"] for j in self.fx("jobs_local")["jobs"] if j["status"] in ("pending", "in_progress")]
        if any(self.exists(f'{LAYER} .g-hc[data-id="{i}"] .g-hc-del') for i in running):
            raise AssertionError("[deletes] a queued or running card offers no 删除 (it is cancelled instead)")
        if not self.exists(f"{card} .g-hc-del"):
            raise AssertionError("[deletes] a finished card should offer 删除")
        self.hover(card)
        self.wait(f"getComputedStyle(document.querySelector('{card} .g-hc-del')).opacity === '1'", "[deletes] 删除 on the hovered card")
        self.shot("local-history-card-delete", width)
        self.click(f"{card} .g-hc-del")
        if self.confirm_dialog("deletes card")["title"] != f"删除记录 {_no(shown[1]['id'])}？":
            raise AssertionError("[deletes] the card's 删除 should ask for that record")
        self.click(f"{CONFIRM} .g-btn.is-danger")
        self.wait(f"!document.querySelector({json.dumps(card)})", "[deletes] the card gone")

        self.open("gen_ready", width)
        first = _shown_media(self.fx("jobs_image"))[0]
        item = f'{SIDE} .g-rc[data-id="{first["id"]}"]'
        self.wait(f"document.querySelector({json.dumps(item)})", "[deletes] cloud recent item")
        self.hover(f"{item} .g-rc-view")
        self.click(f"{item} .g-rc-del")
        self.confirm_dialog("deletes cloud")
        self.click(f"{CONFIRM} .g-btn.is-danger")
        self.toast(_deleted(self.fx("delete_records_only"), "已删除"), "deletes cloud")
        self.click(tab("history"))
        left = next(j for j in self.fx("jobs_image")["jobs"] if j["status"] not in ("pending", "in_progress") and j["id"] != first["id"])
        tip = self.wait(f"(document.querySelector('{LAYER} .g-hc[data-id=\"{left['id']}\"] .g-hc-del') || {{}}).dataset?.tip", "[deletes] the next record's 删除")
        if tip != "删除记录 · 只删记录，输出文件保留":
            raise AssertionError(f"[deletes] once a delete here reported records only, 删除 should say so: {tip!r}")

    def view_state(self) -> dict[str, Any]:
        """The viewer as shown: the image's real size and drawn box, the stage's box, and what its bars say."""
        return self.js(f"""(() => {{ const v = document.querySelector({json.dumps(VIEWER)}); const i = v.querySelector('.g-vw-img');
          const r = i.getBoundingClientRect(); const s = v.querySelector('.g-vw-stage').getBoundingClientRect();
          return {{ nat: [i.naturalWidth, i.naturalHeight], box: [r.left, r.top, r.width, r.height], stage: [s.left, s.top, s.width, s.height],
                    zoom: v.querySelector('.g-vw-zoom').textContent, size: v.querySelector('.g-vw-foot .g-num').textContent,
                    title: v.querySelector('.g-vw-title').textContent, count: v.querySelector('.g-vw-count').textContent }}; }})()""")

    def view_key(self, key: str) -> None:
        """A key pressed where the focus is (the viewer takes it once open)."""
        self.js(f"document.activeElement.dispatchEvent(new KeyboardEvent('keydown', {{ key: {json.dumps(key)}, bubbles: true }}))")

    def viewer(self, width: int) -> None:
        """放大查看: a click on the result opens it fitted to the window with its real size; 1 shows it pixel for pixel,
        + and the wheel zoom in (the wheel keeps the point under the pointer still), a drag pans the zoomed image, 0 fits
        it again, → steps to the next finished record, Esc closes back to the page. A video opens with its controls."""
        self.open("local_ready", width, conn="local")
        shown = _shown_media(self.fx("jobs_local"))
        self.wait(f"document.querySelector('{SIDE} .g-rc[data-id=\"{shown[0]['id']}\"]')", "[viewer] recent item")
        self.click(f'{SIDE} .g-rc[data-id="{shown[0]["id"]}"] .g-rc-view')
        self.wait_result(lambda v: v["img"] == shown[0]["media"]["url"], "[viewer] the record on 结果")
        self.click(f"{LAYER} img.g-res-img")
        self.wait(f"(() => {{ const v = document.querySelector({json.dumps(VIEWER)}); const i = v.querySelector('.g-vw-img'); return !v.hidden && i && i.complete && i.naturalWidth > 0 && v.querySelector('.g-vw-zoom').textContent; }})()", "[viewer] open with the image")
        s = self.view_state()
        (nw, nh), (_, _, w, h), (_, _, sw, sh) = s["nat"], s["box"], s["stage"]
        if not (w <= sw and h <= sh and (abs(w - (sw - 48)) < 1.5 or abs(h - (sh - 48)) < 1.5)) or s["size"] != f"原图 {nw}×{nh}" or s["zoom"] != f"{round(w / nw * 100)}%":
            raise AssertionError(f"[viewer] it should open fitted to the window with the real size and the zoom shown: {s}")
        if not s["title"].startswith(f"{_no(shown[0]['id'])} · {shown[0]['mode_label']}") or s["count"] != f"1 / {len(shown)}":
            raise AssertionError(f"[viewer] it should name the record and its place among {len(shown)}: {s}")
        self.wait(f"getComputedStyle(document.querySelector('{VIEWER} .g-vw')).opacity === '1'", "[viewer] faded in")
        self.shot("local-viewer-fit", width)
        self.view_key("1")
        s = self.view_state()
        if abs(s["box"][2] - s["nat"][0]) > 0.5 or abs(s["box"][3] - s["nat"][1]) > 0.5 or s["zoom"] != "100%":
            raise AssertionError(f"[viewer] 1:1 should draw the image at its real size: {s}")
        self.view_key("+")
        s = self.view_state()
        if abs(s["box"][2] - s["nat"][0] * 1.25) > 0.5 or s["zoom"] != "125%":
            raise AssertionError(f"[viewer] + should zoom in one step (125%): {s}")
        # the wheel zooms around the pointer: the image point under it stays put
        px, py = s["stage"][0] + s["stage"][2] * 0.3, s["stage"][1] + s["stage"][3] * 0.4
        under = ((px - s["box"][0]) / s["box"][2], (py - s["box"][1]) / s["box"][3])
        self.cdp.call("Input.dispatchMouseEvent", {"type": "mouseWheel", "x": px, "y": py, "deltaX": 0, "deltaY": -100})
        s2 = self.wait(f"(() => {{ const i = document.querySelector('{VIEWER} .g-vw-img'); return i.getBoundingClientRect().width > {s['box'][2] + 1} ? true : null; }})()", "[viewer] the wheel zooms") and self.view_state()
        after = ((px - s2["box"][0]) / s2["box"][2], (py - s2["box"][1]) / s2["box"][3])
        if abs(s2["box"][2] - s["box"][2] * 1.25) > 1 or max(abs(after[0] - under[0]), abs(after[1] - under[1])) > 0.002:
            raise AssertionError(f"[viewer] one wheel notch should zoom a step around the pointer: {s['box']} -> {s2['box']}, point {under} -> {after}")
        self.drag(f"{VIEWER} .g-vw-stage", [(0.5, 0.5), (0.45, 0.47), (0.4, 0.45)])
        s3 = self.view_state()
        moved = (s3["box"][0] - s2["box"][0], s3["box"][1] - s2["box"][1])
        if abs(moved[0] + s2["stage"][2] * 0.1) > 1 or abs(moved[1] + s2["stage"][3] * 0.05) > 1:
            raise AssertionError(f"[viewer] a drag should pan the zoomed image with the pointer: moved {moved}")
        self.shot("local-viewer-zoomed", width)
        self.view_key("0")
        if self.view_state()["box"][2] > s["stage"][2]:
            raise AssertionError("[viewer] 0 should fit the image again")
        self.view_key("ArrowRight")
        self.wait(f"document.querySelector('{VIEWER} .g-vw-count').textContent === '2 / {len(shown)}' && document.querySelector('{VIEWER} .g-vw-title').textContent.startsWith('{_no(shown[1]['id'])}')", "[viewer] → steps to the next record")
        self.view_key("Escape")
        self.wait(f"document.querySelector({json.dumps(VIEWER)}).hidden", "[viewer] Esc closes it")

        state = self.open("gen_ready", width)
        self.pick_model(_instance(state, *VIDEO_INSTANCE)["served_name"])
        self.wait(f"document.querySelectorAll({json.dumps(RECENT)}).length === 1", "[viewer] the video in 最近")
        self.hover(f"{RECENT} .g-rc-view")
        self.click(f"{RECENT} .g-rc-zoom")
        got = self.wait(f"""(() => {{ const v = document.querySelector({json.dumps(VIEWER)}); const m = v.querySelector('video.g-vw-video');
          return !v.hidden && m ? {{ controls: m.controls, zoom: v.querySelector('[aria-label="放大"]').getAttribute('aria-disabled') }} : null; }})()""", "[viewer] the video")
        if got != {"controls": True, "zoom": "true"}:
            raise AssertionError(f"[viewer] a video should open with its controls and no zoom: {got}")
        self.view_key("Escape")
        self.wait(f"document.querySelector({json.dumps(VIEWER)}).hidden", "[viewer] Esc closes the video")

    def records(self, width: int) -> None:
        """复用参数 / 再来一次 / 以此图继续编辑 / 加入参考图 — what the page shows and what each submit sends — then a
        finished result, with no 对比 view of its own: its action bar's 对比 opens the viewer comparing it with image 1."""
        seed = next(p for p in self.fx("schema_image_local")["params"] if p["seed"])
        media = [p["name"] for p in self.fx("schema_image_local")["params"] if p["type"] == "media"]
        specs = lambda params: {k: [r["spec"] for r in params[k]] for k in media}  # noqa: E731

        self.open("local_ready", width, conn="local")
        inpaint = self.fx("job_inpaint")
        self.open_record(inpaint["job"]["id"])
        self.wait(f"document.querySelector('{SIDE} [data-act=\"reuse\"]:not([aria-disabled])')", "[reuse] offered")
        self.click(f'{SIDE} [data-act="reuse"]')
        basis = self.wait(f"(() => {{ const b = document.querySelector('{PARAMS} .g-cmp-basis'); return b && !b.hidden ? b.querySelector('.g-basis-title').textContent : null; }})()", "[reuse] source bar")
        form = self.js(f"({{ prompt: document.querySelector({json.dumps(PROMPT)}).value, chips: document.querySelectorAll('{PARAMS} .g-att').length, seed: (document.querySelector('{PARAMS} .g-seedseg [aria-checked=\"true\"]') || {{}}).textContent, mask: document.querySelector('{tool('遮罩')}').querySelector('.g-ib-dot') !== null }})")
        want = {"prompt": inpaint["params"]["prompt"], "chips": len(inpaint["params"]["images"]), "seed": f"沿用种子 {inpaint['seed']}", "mask": True}
        if basis != f"已复用 {_no(inpaint['job']['id'])} 的参数" or form != want:
            raise AssertionError(f"[reuse] the composer should hold the record's parameters with its seed: {basis!r}, {form} != {want}")
        self.shot("local-reuse-banner", width)
        self.js(f"[...document.querySelectorAll('{PARAMS} .g-seedseg button')].pop().click()")
        self.click(tool("高级"))
        value = self.wait(f"(document.querySelector('{POP} input[id$=\"-{seed['name']}\"]') || {{}}).value", "[reuse] seed field")
        if value != str(seed["min"]):
            raise AssertionError(f"[reuse] 随机种子 should set the seed to its random value {seed['min']}: {value}")
        self.click(tool("高级"))
        self.wait(f"!document.querySelector({json.dumps(SUBMIT)}).disabled", "[reuse] 生成 usable")
        self.click(SUBMIT)
        body = self.last_submit(LOCAL, "reuse", 1)
        sent = {"source_id": body.get("source_id"), "seed": body["params"][seed["name"]], **{k: body["params"][k] for k in media}}
        if sent != {"source_id": inpaint["job"]["id"], "seed": seed["min"], **specs(inpaint["params"])}:
            raise AssertionError(f"[reuse] the submit should name its source and send the record's files as they are: {sent}")

        t2i = self.fx("job_t2i")
        output = t2i["output"]["spec"]
        self.open("local_ready", width, conn="local")
        self.open_record(t2i["job"]["id"])
        self.wait(f"document.querySelector('{SIDE} [data-act=\"rerun\"]:not([aria-disabled])')", "[rerun] offered")
        self.click(f'{SIDE} [data-act="rerun"]')
        body = self.last_submit(LOCAL, "rerun", 1)
        sent = {"source_id": body.get("source_id"), "seed": body["params"][seed["name"]], "prompt": body["params"]["prompt"]}
        if sent != {"source_id": t2i["job"]["id"], "seed": seed["min"], "prompt": t2i["params"]["prompt"]}:
            raise AssertionError(f"[rerun] 再来一次 should send the record's parameters with a new random seed and its source: {sent}")
        self.toast(f"已提交：{_no(t2i['job']['id'])} 的参数 + 新的随机种子", "rerun")

        self.open("local_ready", width, conn="local")
        self.open_record(t2i["job"]["id"])
        self.wait(f"document.querySelector('{SIDE} [data-act=\"continue\"]:not([aria-disabled])')", "[continue] offered")
        self.click(f'{SIDE} [data-act="continue"]')
        cont = self.wait(
            f"(() => {{ const b = document.querySelector('{PARAMS} .g-cmp-basis'); const p = document.querySelector('{PARAMS} .g-cmp-prev'); return b && !b.hidden && p && !p.hidden ? {{ title: b.querySelector('.g-basis-title').textContent, prev: p.querySelector('span').textContent, chips: [...document.querySelectorAll('{PARAMS} .g-att')].map((c) => c.dataset.tip) }} : null; }})()",
            "[continue] source bar",
        )
        if cont["title"] != f"以 {_no(t2i['job']['id'])} 的结果继续编辑" or cont["prev"] != f"上一次：{t2i['params']['prompt']}" or len(cont["chips"]) != 1 or f"{_no(t2i['job']['id'])} 的结果" not in cont["chips"][0]:
            raise AssertionError(f"[continue] the result should become image 1 with the last prompt offered: {cont}")
        self.shot("local-continue-edit", width)
        self.set_value(PROMPT, "把天空改成晚霞")
        self.click(SUBMIT)
        body = self.last_submit(LOCAL, "continue", 1)
        if (body.get("source_id"), body["params"]["images"]) != (t2i["job"]["id"], [output]):
            raise AssertionError(f"[continue] the submit should send the record's output spec {output!r} as image 1 and name its source: {body}")

        self.open("local_ready", width, conn="local")
        self.open_record(t2i["job"]["id"])
        self.wait(f"document.querySelector('{SIDE} [data-act=\"addref\"]:not([aria-disabled])')", "[addref] offered")
        self.click(f'{SIDE} [data-act="addref"]')
        self.toast(f"{_no(t2i['job']['id'])} 的结果已加入为图1", "addref")
        self.click(tab("image"))
        self.wait(f"!document.querySelector({json.dumps(SUBMIT)}).disabled && document.querySelectorAll('{PARAMS} .g-att').length === 1", "[addref] image 1 ready")
        self.click(SUBMIT)
        body = self.last_submit(LOCAL, "addref", 1)
        if body["params"]["images"] != [output] or "source_id" in body:
            raise AssertionError(f"[addref] the submit should send the output spec {output!r} as a reference, with no source: {body}")

        self.open("local_ready", width, conn="local")
        edited = self.fx("job_continue")
        self.wait(f"document.querySelector('{RECENT}:has(.g-rc-view[aria-label^=\"查看 {_no(edited['job']['id'])} \"])')", "[result] the record in 最近")
        self.click(f'{RECENT}:has(.g-rc-view[aria-label^="查看 {_no(edited["job"]["id"])} "]) .g-rc-view')
        self.wait_result(lambda v: v["tag"] == "完成" and v["img"] == edited["job"]["media"]["url"], "the finished result")
        foot = self.wait(f"(() => {{ const t = document.querySelector({json.dumps(FOOT + ' .g-foot-l')}); return t && t.textContent.includes('种子') ? t.textContent : null; }})()", "[result] its line")
        if f"{_no(edited['job']['id'])} · {edited['width']}×{edited['height']} · {edited['job']['mode_label']} · 种子 {edited['seed']}" not in foot:
            raise AssertionError(f"[result] the line under the result should give size, mode and seed: {foot!r}")
        self.shot("local-result", width)
        tabs = self.js(f"[...document.querySelectorAll({json.dumps(HEAD + ' .g-vtab')})].map((t) => t.dataset.view)")
        if tabs != ["image", "result", "history"]:
            raise AssertionError(f"[compare] the stage should have no 对比 view of its own: {tabs}")
        self.wait(f"""(() => {{ const v = document.querySelector('{HEAD} [data-act="view"]'); const c = v && v.nextElementSibling;
          return c && c.dataset.act === "compare" && c.getAttribute("aria-disabled") !== "true" ? true : null; }})()""", "[compare] 对比 right after 放大查看, offered")
        self.click(f'{HEAD} [data-act="compare"]')
        got = self.wait(f"""(() => {{ const v = document.querySelector({json.dumps(VIEWER)}); const i = v.querySelector('.g-vw-in:not([hidden]) img');
          return !v.hidden && i ? {{ input: i.getAttribute("src"), result: v.querySelector('.g-vw-img').getAttribute("src"),
            on: v.querySelector('button[aria-label="对比"]').getAttribute("aria-pressed"), label: v.querySelectorAll('.g-vw-stage > .g-vs-tag')[0].textContent }} : null; }})()""",
            "[compare] the viewer opened comparing")
        if got != {"input": edited["params"]["images"][0]["url"], "result": edited["job"]["media"]["url"], "on": "true", "label": "图1"}:
            raise AssertionError(f"[compare] 对比 should open the viewer comparing the result with 图1: {got}")
        self.wait(f"getComputedStyle(document.querySelector('{VIEWER} .g-vw')).opacity === '1'", "[compare] the viewer faded in")
        self.shot("local-compare", width)
        self.view_key("Escape")
        self.wait(f"document.querySelector({json.dumps(VIEWER)}).hidden", "[compare] Esc closes the viewer")

    def power(self, width: int) -> None:
        """本机 ComfyUI on and off. The pill's power switch stops it after a confirmation that counts the local jobs it
        ends; the toast offers 切到云 GPU; the pill then says 已关闭 (not 不可达) and the stage offers 启动, which shows
        启动中 until it answers. The settings sheet has 关闭 / 释放显存 (启动 when it is off), and only the manager's reason
        where the page cannot start or stop the ComfyUI at the address."""
        state = self.open("local_ready", width, conn="local")
        local = state["local_comfy"]
        switch = f"{TOP} .g-power"
        got = self.wait(f"(() => {{ const b = document.querySelector({json.dumps(switch)}); return b ? {{ power: b.dataset.power, tip: b.dataset.tip }} : null; }})()", "[power] the switch")
        if got["power"] != "on" or not got["tip"].startswith("关闭本机 ComfyUI · "):
            raise AssertionError(f"[power] a running local ComfyUI should offer 关闭: {got}")
        self.click(switch)
        dialog = self.wait(f"(() => {{ const c = document.querySelector({json.dumps(CONFIRM)}); return c.hidden ? null : {{ title: c.querySelector('h2').textContent, jobs: c.querySelector('.g-modal-body p').textContent }}; }})()", "[power] confirmation")
        if dialog != {"title": "关闭本机 ComfyUI？", "jobs": f"正在执行的 {local['running']} 个、排队的 {local['pending']} 个本机任务会中断，不留结果。"}:
            raise AssertionError(f"[power] stopping should name the local jobs it ends: {dialog}")
        self.wait(f"getComputedStyle(document.querySelector('{CONFIRM} .g-modal')).opacity === '1'", "[power] confirmation shown")
        self.shot("local-power-confirm", width)
        self.click(f"{CONFIRM} .g-btn.is-danger")
        toast = f"{TOASTS} .g-toast:has(.g-toast-act)"
        self.wait(f"(() => {{ const t = document.querySelector({json.dumps(toast)}); return t && t.firstElementChild.nextElementSibling.textContent === '本机 ComfyUI 已关闭' && t.querySelector('.g-toast-act').textContent === '切到云 GPU'; }})()", "[power] stopped, with 切到云 GPU")
        if self.srv.api.power() != ["stop"]:
            raise AssertionError(f"[power] 关闭 should ask the manager to stop it once: {self.srv.api.power()}")
        self.wait(f"document.querySelector('{TOP} .g-conn-status .g-tag').textContent === '已关闭' && document.querySelector({json.dumps(switch)}).dataset.power === 'off'", "[power] the pill says 已关闭 and offers 启动")
        self.wait(f"[...document.querySelectorAll('{LAYER} .g-na button')].some((b) => b.textContent === '启动本机 ComfyUI')", "[power] the stage offers 启动")
        rail = self.wait(f"(() => {{ const e = document.querySelector('{SIDE} .g-rr-empty'); return e ? {{ text: e.textContent, items: document.querySelectorAll({json.dumps(RECENT)}).length, run: Boolean(document.querySelector('{SIDE} .g-rc-run')) }} : null; }})()", "[power] 最近 while stopped")
        if rail != {"text": "暂不可用", "items": 0, "run": False}:
            raise AssertionError(f"[power] a stopped ComfyUI's records cannot be read: 最近 should not list the ones read before: {rail}")
        self.wait(f"document.querySelector({json.dumps(CONFIRM)}).hidden", "[power] confirmation gone")
        self.shot("local-stopped", width)
        self.click(f"{toast} .g-toast-act")
        self.wait(f"document.querySelector('{TOP} .g-seg-btn.is-active').textContent === '云 GPU'", "[power] 切到云 GPU")
        self.click(f"{TOP} .g-seg-btn:first-child")
        self.wait(f"[...document.querySelectorAll('{LAYER} .g-na button')].some((b) => b.textContent === '启动本机 ComfyUI')", "[power] back on 本机")
        self.js(f"[...document.querySelectorAll('{LAYER} .g-na button')].find((b) => b.textContent === '启动本机 ComfyUI').click()")
        self.wait(f"document.querySelector('{TOP} .g-conn-status .g-tag').textContent === '启动中'", "[power] 启动中 while it starts")
        if self.srv.api.power() != ["stop", "start"]:
            raise AssertionError(f"[power] 启动 should ask the manager to start it: {self.srv.api.power()}")
        self.shot("local-starting", width)
        self.srv.current_name = "local_ready"
        self.wait(f"document.querySelector('{TOP} .g-conn-status .g-tag').textContent === '已连接'", "[power] 已连接 once it answers")

        self.click(f'{TOP} [aria-label="本机 ComfyUI 设置"]')
        run = self.wait(f"""(() => {{ const s = document.querySelector({json.dumps(SHEET)}); const a = s.querySelector('.g-run-acts');
          return s.hidden || !a.children.length ? null : {{ state: s.querySelector('.g-run-state').textContent, acts: [...a.querySelectorAll('button')].map((b) => b.textContent) }}; }})()""", "[power] the runtime row")
        if run != {"state": f"运行中 · pid {local['runtime']['pid']}", "acts": ["关闭", "释放显存"]}:
            raise AssertionError(f"[power] the sheet should show the running runtime with 关闭 and 释放显存: {run}")
        self.js(f"[...document.querySelectorAll('{SHEET} .g-run-acts button')].find((b) => b.textContent === '释放显存').click()")
        self.toast("已释放本机 ComfyUI 的显存：模型在下次生成时重新载入", "power")
        self.wait(f"getComputedStyle(document.querySelector('{SHEET} .g-sheet')).opacity === '1'", "[power] sheet shown")
        self.shot("local-settings-runtime", width)

        state = self.open("local_unreachable", width, conn="local")
        if self.exists(switch):
            raise AssertionError("[power] no switch where the page cannot start or stop the ComfyUI at the address")
        self.click(f'{TOP} [aria-label="本机 ComfyUI 设置"]')
        note = self.wait(f"(() => {{ const n = document.querySelector('{SHEET} .g-run-acts + .g-wt-hint, {SHEET} .g-row .g-wt-hint'); return n && !n.hidden ? n.textContent : null; }})()", "[power] why it cannot be controlled")
        acts = self.js(f"[...document.querySelectorAll('{SHEET} .g-run-acts button')].map((b) => b.textContent)")
        if note != state["local_comfy"]["runtime"]["reason"] or acts:
            raise AssertionError(f"[power] the sheet should give the manager's reason and no 启动 / 关闭: {note!r}, {acts}")

    def switch(self, width: int) -> None:
        """本机设置's switch is the runtime's too: its note says so where the page may start and stop the runtime, and that
        it only changes the connection elsewhere. Saving it off while local jobs run or wait asks first with the 关闭
        confirmation that names them, then the save stops the runtime and the toast says so; saving it on starts the
        runtime (启动中 until it answers)."""
        settings, note = f'{TOP} [aria-label="本机 ComfyUI 设置"]', f"{SHEET} .g-sw-note"
        note_is = lambda text: f"!document.querySelector({json.dumps(SHEET)}).hidden && document.querySelector({json.dumps(note)}).textContent === {json.dumps(text)}"  # noqa: E731
        tag_is = lambda text: f"document.querySelector('{TOP} .g-conn-status .g-tag').textContent === {json.dumps(text)}"  # noqa: E731
        local = self.open("local_ready", width, conn="local")["local_comfy"]
        self.click(settings)
        self.wait(note_is(SWITCH_RUNTIME), "[switch] the note where the page starts and stops the runtime")
        self.click(f"{SHEET} [role=switch]")
        self.click(f"{SHEET} .g-sheet-foot .is-primary")
        dialog = self.wait(f"(() => {{ const c = document.querySelector({json.dumps(CONFIRM)}); return c.hidden ? null : {{ title: c.querySelector('h2').textContent, jobs: c.querySelector('.g-modal-body p').textContent }}; }})()", "[switch] confirmation")
        if dialog != {"title": "关闭本机 ComfyUI？", "jobs": f"正在执行的 {local['running']} 个、排队的 {local['pending']} 个本机任务会中断，不留结果。"} or self.srv.api.power():
            raise AssertionError(f"[switch] saving it off should first name the local jobs it ends, and stop nothing yet: {dialog}, {self.srv.api.power()}")
        self.wait(f"getComputedStyle(document.querySelector('{CONFIRM} .g-modal')).opacity === '1'", "[switch] confirmation shown")
        self.shot("local-switch-off-confirm", width)
        self.click(f"{CONFIRM} .g-btn.is-danger")
        self.wait(f"[...document.querySelectorAll({json.dumps(TOASTS + ' .g-toast span')})].some((t) => t.textContent === '已停用，本机 ComfyUI 已关闭：显存和内存已释放')", "[switch] the toast says it was closed")
        if self.srv.api.power() != ["stop"]:
            raise AssertionError(f"[switch] the save should stop the runtime once: {self.srv.api.power()}")
        self.wait(tag_is("未启用"), "[switch] the pill says 未启用")

        self.open("local_disabled", width, conn="local")
        self.click(settings)
        self.wait(note_is(SWITCH_RUNTIME), "[switch] the note while off")
        self.click(f"{SHEET} [role=switch]")
        self.click(f"{SHEET} .g-sheet-foot .is-primary")
        self.toast("已启用，正在启动本机 ComfyUI，连接上后就能生成", "switch")
        if self.srv.api.power() != ["start"]:
            raise AssertionError(f"[switch] saving it on should start the runtime once: {self.srv.api.power()}")
        self.wait(tag_is("启动中"), "[switch] 启动中 while it starts")

        self.open("local_unreachable", width, conn="local")
        self.click(settings)
        self.wait(note_is(SWITCH_CONNECTION), "[switch] the note where the page cannot start or stop the ComfyUI at the address")

    def settings(self, width: int) -> None:
        """本机设置: optional rows marked, 测试连接, a refused address, a saved one."""
        state = self.open("local_ready", width, conn="local")
        model = state["local_comfy"]["models"][0]
        self.composer(self.fx("schema_image_local"), "settings")  # the switch names the sheet's hints use are read
        self.click(f'{TOP} [aria-label="本机 ComfyUI 设置"]')
        rows = self.wait(
            f"(() => {{ const s = document.querySelector({json.dumps(SHEET)}); const r = [...s.querySelectorAll('.g-wt')]; return !s.hidden && r.length ? r.map((x) => ({{ label: x.querySelector('.g-wt-head b').textContent, optional: x.classList.contains('is-optional') }})) : null; }})()",
            "[settings] weight rows",
        )
        want = sorted(({"label": w["label"], "optional": w["optional"]} for w in model["weights"]), key=lambda r: r["optional"])
        if rows != want:
            raise AssertionError(f"[settings] the rows should be the model's weights, required first: {rows} != {want}")
        role = model["weights"][0]["role"]
        self.wait("document.activeElement === document.getElementById('g-st-url')", "[settings] the sheet's own first focus")
        self.js(f"window.__genSelect = document.querySelector('{SHEET} select[data-role=\"{role}\"]'); window.__genSelect.focus()")
        self.wait_polls(2, "settings")
        kept = self.js(f"""({{ same: window.__genSelect === document.querySelector('{SHEET} select[data-role="{role}"]') && window.__genSelect.isConnected,
                               focused: document.activeElement === window.__genSelect }})""")
        if kept != {"same": True, "focused": True}:
            raise AssertionError(f"[settings] a state poll redrew the weight list under the user (the focused select): {kept}")
        self.click(f"{SHEET} .g-addr-line .g-ibtn")
        test = self.fx("local_test")
        line = "已连接{} {:g} GB".format(test["gpu"], test["vram_gib"])
        self.wait(f"document.querySelector('{SHEET} .g-test-line').textContent === {json.dumps(line)}", "[settings] 测试连接 result")
        self.shot("local-settings", width)
        self.set_value("#g-st-url", "http://8.8.8.8:8188")
        self.click(f"{SHEET} .g-sheet-foot .is-primary")
        error = self.fx("error_local_url")["error"]["message"]
        self.wait(f"(() => {{ const e = document.querySelector('{SHEET} .g-err'); return e && !e.hidden && e.textContent === {json.dumps('保存失败：' + error)}; }})()", "[settings] refused address")
        self.shot("local-settings-refused", width)
        self.set_value("#g-st-url", state["local_comfy"]["url"])
        self.click(f"{SHEET} .g-sheet-foot .is-primary")
        self.toast("已保存，正在重新连接本机 ComfyUI", "settings")
        self.wait(f"document.querySelector({json.dumps(SHEET)}).hidden", "[settings] closed after saving")

    def local_full(self, width: int) -> None:
        """A PC with every weight: the switches are usable."""
        self.open("local_full", width, conn="local")
        schema = self.fx("schema_image")
        self.composer(schema, "local_full")
        upscale = next(p for p in schema["params"] if p["name"] == "upscale_4k")
        if self.tool_state(upscale["label"])["disabled"]:
            raise AssertionError(f"[local_full] {upscale['label']} should be usable: {self.tool_state(upscale['label'])}")
        self.click(tool(upscale["label"]))
        self.wait(f"document.querySelector({json.dumps(tool(upscale['label']))}).getAttribute('aria-pressed') === 'true'", "[local_full] 4K switched on")
        self.shot("local_full-generate", width)
        # the 4K weights go away (the PC as the user has it): the switch, left on, becomes blocked and is sent off
        self.srv.current_name = "local_ready"
        self.wait(f"document.querySelector({json.dumps(tool(upscale['label']))}).getAttribute('aria-disabled') === 'true'", "[local_full] 4K blocked once its weights are gone")
        self.click(SUBMIT)
        body = self.last_submit(LOCAL, "local_full", 1)
        if body["params"][upscale["name"]] is not False:
            raise AssertionError(f"[local_full] a switch the target cannot run should be sent as false: {body['params']}")


def run(cdp: Any, srv: Any, chrome: Any, base: str, shot: Shot, widths: tuple[int, ...]) -> None:
    """Every state at every width; the interactive checks at the first (desktop) width."""
    files = Path(__file__).resolve().parents[2] / ".pp" / "tmp" / "ui" / "gen-files"
    files.mkdir(parents=True, exist_ok=True)
    try:
        checks = GenerateChecks(cdp, srv, chrome, base, shot, files)
        for width in widths:
            checks.states(width)
        desktop = widths[0]
        for step in (checks.cloud, checks.rejected, checks.stream, checks.steady, checks.cancel_own, checks.lost, checks.failed, checks.reasons, checks.not_ready,
                     checks.local_states, checks.local_ready, checks.uploads_mask, checks.offered_flip, checks.history, checks.deletes, checks.viewer, checks.records,
                     checks.settings, checks.power, checks.switch, checks.local_full):
            step(desktop)
        from scripts.gate import ui_shots_compare, ui_shots_tags, ui_shots_vram  # they build on this module's checks

        ui_shots_vram.run(checks, desktop)
        ui_shots_tags.run(checks, desktop)
        ui_shots_compare.run(checks, desktop)
    finally:
        shutil.rmtree(files)
