"""生成 tab checks of the screenshot tool against its fixture server (A5, A7, A10).

Run by scripts/gate/ui_shots.py after the per-state shots, once per width it gives. Expected values are read
from the fixtures (tests/fixtures/{states,generate}, written from the backend code), not retyped here; the
only literals are the page's own visible words the checks look for.
"""

from __future__ import annotations

import json
import time
from typing import Any, Callable

from manager.contract import TERMINAL_PHASES
from scripts.gate.api_fixtures import IMAGE_INSTANCE, RECENT_ENDED_AGO_S, RUNNING_FOR_S, VIDEO_INSTANCE

Shot = Callable[[str, int], None]

ROWS = '#generate [data-slot="gen-models"] .model-pick'
HEAD = '#generate [data-slot="gen-models"] .panel-head'
PARAMS = '#generate [data-slot="gen-params"]'
SUBMIT = '#generate [data-slot="gen-params"] .gen-submit button'
RESULT = '#generate [data-slot="gen-result"]'
RECENT = '#generate [data-slot="gen-recent"] .recent-item'
NOTICE = '#generate [data-slot="gen-notice"] .notice-bar'

_RESULT_JS = f"""(() => {{
  const r = document.querySelector({json.dumps(RESULT)});
  const tag = r && r.querySelector(".job-head .tag");
  if (!tag) return null;
  const strong = r.querySelector(".job-head strong");
  const fail = r.querySelector(".fail-line");
  const meta = r.querySelector(".job-head .muted.num");
  const img = r.querySelector(".result-frame img");
  const video = r.querySelector("video");
  return {{
    tag: tag.textContent.trim(),
    stage: strong ? strong.textContent : null,
    meta: meta ? meta.textContent : "",
    error: fail ? fail.textContent : null,
    img: img && img.complete && img.naturalWidth > 0 ? img.getAttribute("src") : null,
    video: video ? {{ src: video.getAttribute("src"), controls: video.controls }} : null,
  }};
}})()"""

_COMFY_JS = f"""(() => {{
  const head = document.querySelector({json.dumps(HEAD)});
  const a = head && head.querySelector("a");
  const off = head && head.querySelector("button");
  const reason = head && head.querySelector(".ext-reason");
  const note = document.querySelector("#generate .gen-comfy-note");
  return {{
    href: a ? a.getAttribute("href") : null,
    target: a ? a.target : null,
    text: (a || off) ? (a || off).textContent.trim() : null,
    disabled: off ? off.disabled : null,
    reason: reason ? reason.textContent : null,
    note: note && note.offsetParent !== null ? note.textContent : "",
    page: `${{location.protocol}}//${{location.hostname}}`,
  }};
}})()"""


def _instance(state: dict[str, Any], machine_id: str, entry_id: str) -> dict[str, Any]:
    machine = next(m for m in state["machines"] if m["id"] == machine_id)
    return next(i for i in machine["instances"] if i["entry_id"] == entry_id)


def _listed(state: dict[str, Any]) -> list[dict[str, Any]]:
    """The instances the 生成 tab lists: image / video instances of machines that have not ended."""
    return [i for m in state["machines"] if m["phase"] not in TERMINAL_PHASES for i in m["instances"] if i.get("generate")]


def _media_jobs(jobs: dict[str, Any]) -> list[dict[str, Any]]:
    return [j for j in jobs["jobs"] if j["status"] == "completed" and j["media"]]


class GenerateChecks:
    def __init__(self, cdp: Any, srv: Any, chrome: Any, base: str, shot: Shot) -> None:
        self.cdp, self.srv, self.chrome, self.base, self.shot = cdp, srv, chrome, base, shot
        self.fx = lambda name: srv.api.fixture("generate", name)
        self.visits = 0

    # ------------------------------------------------------------------ helpers

    def open(self, state: str, width: int, *, fresh: bool = False) -> dict[str, Any]:
        """Show the 生成 tab of `state`; fresh = no submit remembered by the page or the fixture server."""
        self.srv.current_name = state
        self.visits += 1  # a distinct URL: navigating to the current URL with its #fragment does not reload
        self.cdp.navigate_and_wait_ready(f"{self.base}/?fixture={state}&visit={self.visits}#tab=generate", width)
        if fresh:
            self.srv.api.reset()
            self.cdp.eval_js("sessionStorage.clear()")
            self.cdp.reload_and_wait_ready(width)
        self.cdp.wait_until(
            f'!document.getElementById("generate").hidden && (document.querySelectorAll({json.dumps(ROWS)}).length > 0'
            ' || !document.querySelector(\'[data-slot="gen-empty"]\').hidden)',
            desc=f"[{state}] 生成 tab rendered",
        )
        return self.srv.fixtures[state]

    def wait_result(self, pred: Callable[[dict[str, Any]], bool], desc: str) -> dict[str, Any]:
        deadline = time.monotonic() + 10.0
        while True:
            view = self.cdp.eval_js(_RESULT_JS)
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

    def click(self, selector: str) -> None:
        self.cdp.eval_js(f"document.querySelector({json.dumps(selector)}).click()")

    def select_row(self, served_name: str) -> None:
        self.cdp.eval_js(
            f"[...document.querySelectorAll({json.dumps(ROWS)})].find((r) => r.querySelector('code').textContent === {json.dumps(served_name)}).click()"
        )

    def wait_workflow(self, workflow: str, label: str) -> None:
        self.cdp.wait_until(
            f"(document.querySelector({json.dumps(PARAMS + ' .panel-head code')}) || {{}}).textContent === {json.dumps(workflow)}",
            desc=f"[{label}] 参数 names {workflow}",
        )

    def assert_comfy_link(self, inst: dict[str, Any], label: str) -> dict[str, Any]:
        view = self.cdp.eval_js(_COMFY_JS)
        expected = f"{view['page']}:{inst['comfy_ui']['port']}/"
        if view["href"] != expected or view["target"] != "_blank" or view["text"] != "打开 ComfyUI" or not view["note"]:
            raise AssertionError(f"[{label}] 打开 ComfyUI should open {expected} in a new tab with the note beside it: {view}")
        return view

    # ------------------------------------------------------------------ checks

    def ready(self, width: int) -> None:
        state = self.open("gen_ready", width, fresh=True)
        listed = _listed(state)
        self.cdp.wait_until(f"document.querySelectorAll({json.dumps(ROWS)}).length === {len(listed)}", desc="[gen_ready] model rows")
        if len(listed) != 2:
            raise AssertionError(f"[gen_ready] the fixture should list two models, lists {len(listed)}")
        image = _instance(state, *IMAGE_INSTANCE)
        view = self.assert_comfy_link(image, "gen_ready")
        before = {t["id"] for t in self.chrome.page_targets()}
        self.cdp.eval_js(f"document.querySelector({json.dumps(HEAD + ' a')}).click()", user_gesture=True)
        deadline = time.monotonic() + 10.0
        while not (opened := [t for t in self.chrome.page_targets() if t["id"] not in before and t["url"] == view["href"]]):
            if time.monotonic() >= deadline:
                raise AssertionError(f"[gen_ready] 打开 ComfyUI opened no new tab at {view['href']}: {self.chrome.page_targets()}")
            time.sleep(0.05)
        for target in opened:
            self.chrome.close_target(target["id"])
        self.wait_workflow(self.fx("schema_image")["workflow"], "gen_ready")
        recent = len(_media_jobs(self.fx("jobs_image")))
        self.cdp.wait_until(f"document.querySelectorAll({json.dumps(RECENT)}).length === {recent}", desc="[gen_ready] recent results")
        if recent != 1:
            raise AssertionError(f"[gen_ready] the fixture should hold one recent result, holds {recent}")
        self.assert_job_times()
        self.shot("gen_ready-generate", width)

    def assert_job_times(self) -> None:
        """Job times are Unix seconds: on the page's clock (the fixture clock) another client's running job
        shows how long it has run, and the recent item the time it ended."""
        running = self.wait_result(lambda v: v["tag"] == "生成中", "another client's running job")
        elapsed = f"已用 {RUNNING_FOR_S // 60} 分 {RUNNING_FOR_S % 60} 秒"
        if running["meta"] != elapsed:
            raise AssertionError(f"[gen_ready] the running job should show {elapsed!r}, shows {running['meta']!r}")
        caption = self.cdp.eval_js(
            f"""(() => {{
              const d = new Date((window.__nowMs / 1000 - {RECENT_ENDED_AGO_S}) * 1000);
              const pad = (n) => String(n).padStart(2, "0");
              return {{ shown: document.querySelector({json.dumps(RECENT + " .recent-cap")}).textContent,
                        expected: `${{pad(d.getHours())}}:${{pad(d.getMinutes())}}` }};
            }})()"""
        )
        if caption["shown"] != caption["expected"]:
            raise AssertionError(f"[gen_ready] the recent item should show its end time {caption['expected']}, shows {caption['shown']}")

    def rejected(self, width: int) -> None:
        steps = next(p for p in self.fx("schema_image")["params"] if p["name"] == "steps")
        self.cdp.eval_js(
            f"""(() => {{
              const i = document.querySelector({json.dumps(PARAMS + ' input[id$="-steps"]')});
              i.value = "{steps['max'] + 20}";
              i.dispatchEvent(new Event("input", {{ bubbles: true }}));
            }})()"""
        )
        self.click(SUBMIT)
        error = self.fx("error_rejected")["error"]
        expected = [error["message"], *error["details"]["reasons"]]
        shown = self.cdp.wait_until(
            f"""(() => {{
              const box = document.querySelector({json.dumps(PARAMS + ' .notice-stack')});
              const btn = document.querySelector({json.dumps(SUBMIT)});
              if (!box || box.hidden || btn.disabled) return null;
              return {{ texts: [...box.querySelectorAll(".fail-line")].map((p) => p.textContent),
                        above: Boolean(box.compareDocumentPosition(btn) & Node.DOCUMENT_POSITION_FOLLOWING) }};
            }})()""",
            desc="[gen_ready] rejected submit lists the reasons",
        )
        if shown != {"texts": expected, "above": True}:
            raise AssertionError(f"[gen_ready] rejected submit should list {expected} above 生成, shows {shown}")
        self.shot("gen_ready-rejected", width)

    def stream(self, width: int) -> None:
        """Submit → 排队中 → step and stage → reload → the stage advances → 完成 with the image."""
        state = self.open("gen_ready", width, fresh=True)
        stages = self.fx("schema_image")["stages"]
        self.wait_workflow(self.fx("schema_image")["workflow"], "stream")
        self.click(SUBMIT)
        self.wait_result(lambda v: v["tag"] == "排队中", "排队中 after submit")
        client = self.srv.api.submitted_client(*IMAGE_INSTANCE)
        if client is None:
            raise AssertionError("[stream] the submit carried no client id")

        self.release(client, 4)  # status, execution_start, executing (stage 1), progress 1/2
        self.wait_result(
            lambda v: v["stage"] == stages[0] and "第 1/2 步" in v["meta"] and f"阶段 1/{len(stages)}" in v["meta"],
            "step and stage 1",
        )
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

        self.release(client, None)
        own = next(j for j in self.fx("jobs_image_completed")["jobs"] if j["id"] == self.fx("submit")["prompt_id"])
        done = self.wait_result(lambda v: v["tag"] == "完成" and v["img"] is not None, "完成 with the image")
        if done["img"] != own["media"]["url"] or not done["img"].startswith(f"/api/generate/{IMAGE_INSTANCE[0]}/{IMAGE_INSTANCE[1]}/media?"):
            raise AssertionError(f"[stream] the image should load from the manager media address {own['media']['url']}, got {done['img']}")
        recent = len(_media_jobs(self.fx("jobs_image_completed")))
        self.cdp.wait_until(f"document.querySelectorAll({json.dumps(RECENT)}).length === {recent}", desc="[stream] the result joins 最近结果")
        self.shot("gen-stream-done", width)

        video = _instance(state, *VIDEO_INSTANCE)
        self.select_row(video["served_name"])
        self.wait_workflow(self.fx("schema_video")["workflow"], "video")
        self.assert_comfy_link(video, "video")
        job = _media_jobs(self.fx("jobs_video"))[0]
        self.cdp.wait_until(f"document.querySelectorAll({json.dumps(RECENT)}).length === 1", desc="[video] recent results")
        self.click(RECENT)
        shown = self.wait_result(lambda v: v["video"] is not None, "the video result")
        if shown["tag"] != "完成" or shown["video"] != {"src": job["media"]["url"], "controls": True}:
            raise AssertionError(f"[video] a finished video should show video[controls] at {job['media']['url']}, shows {shown}")
        self.shot("gen-video-result", width)

    def lost(self, width: int) -> None:
        """The model stops being offered while this page's job runs: notice, 已中断, 生成 disabled."""
        self.open("gen_ready", width, fresh=True)
        self.wait_workflow(self.fx("schema_image")["workflow"], "lost")
        self.click(SUBMIT)
        self.wait_result(lambda v: v["tag"] == "排队中", "排队中 after submit")
        client = self.srv.api.submitted_client(*IMAGE_INSTANCE)
        self.release(client, 2)  # status, execution_start
        self.wait_result(lambda v: v["tag"] == "生成中", "生成中")
        self.srv.current_name = "gen_lost"
        inst = _instance(self.srv.fixtures["gen_lost"], *IMAGE_INSTANCE)
        reason = inst["generate"]["reason"]
        shown = self.cdp.wait_until(
            f"""(() => {{
              const n = document.querySelector({json.dumps(NOTICE)});
              const b = document.querySelector({json.dumps(SUBMIT)});
              return n && b && b.disabled ? {{ notice: n.textContent, note: b.nextElementSibling.textContent }} : null;
            }})()""",
            desc="[gen_lost] notice and 生成 disabled",
        )
        if inst["name"] not in shown["notice"] or reason not in shown["notice"] or shown["note"] != reason:
            raise AssertionError(f"[gen_lost] notice / 生成 note should carry {inst['name']} and {reason!r}: {shown}")
        self.wait_result(lambda v: v["tag"] == "已中断", "已中断")
        comfy = self.cdp.eval_js(_COMFY_JS)
        if comfy["disabled"] is not True or comfy["reason"] != inst["comfy_ui"]["reason"]:
            raise AssertionError(f"[gen_lost] 打开 ComfyUI should be disabled with {inst['comfy_ui']['reason']!r}: {comfy}")
        self.shot("gen-lost", width)

    def failed(self, width: int) -> None:
        """This page's job fails at the instance: 失败 with the instance's error text, parameters kept."""
        self.open("gen_ready", width, fresh=True)
        self.wait_workflow(self.fx("schema_image")["workflow"], "failed")
        prompt = self.fx("ws_image_failed")["prompt"]
        field = PARAMS + ' [id$="-prompt"]'
        self.cdp.eval_js(
            f"""(() => {{
              const t = document.querySelector({json.dumps(field)});
              t.value = {json.dumps(prompt)};
              t.dispatchEvent(new Event("input", {{ bubbles: true }}));
            }})()"""
        )
        self.click(SUBMIT)
        self.wait_result(lambda v: v["tag"] == "排队中", "排队中 after submit")
        self.release(self.srv.api.submitted_client(*IMAGE_INSTANCE), None)
        own = next(j for j in self.fx("jobs_image_failed")["jobs"] if j["id"] == self.fx("submit")["prompt_id"])
        shown = self.wait_result(lambda v: v["tag"] == "失败", "失败 after the instance reported the error")
        form = self.cdp.eval_js(
            f"({{ prompt: document.querySelector({json.dumps(field)}).value, submit: !document.querySelector({json.dumps(SUBMIT)}).disabled }})"
        )
        if shown["error"] != own["error"] or form != {"prompt": prompt, "submit": True}:
            raise AssertionError(f"[failed] 失败 should show the instance's error {own['error']!r} with the parameters kept: {shown}, {form}")
        self.shot("gen-failed", width)

    def reasons(self, width: int) -> None:
        state = self.open("gen_reasons", width)
        listed = _listed(state)
        rows = self.cdp.wait_until(
            f"""(() => {{
              const rows = [...document.querySelectorAll({json.dumps(ROWS)})];
              return rows.length === {len(listed)} ? rows.map((r) => ({{ off: r.classList.contains("is-off"), text: r.textContent }})) : null;
            }})()""",
            desc="[gen_reasons] model rows",
        )
        if len(listed) != 3 or not all(r["off"] for r in rows):
            raise AssertionError(f"[gen_reasons] three grey rows expected: {rows}")
        for inst, row in zip(listed, rows):
            if inst["generate"]["reason"] not in row["text"]:
                raise AssertionError(f"[gen_reasons] row {inst['name']} should show {inst['generate']['reason']!r}: {row['text']!r}")
        # the first row is selected on open; the third has no entry workflow but its native interface is open
        for index in (0, 2):
            inst = listed[index]
            if index:
                self.select_row(inst["served_name"])
            self.cdp.wait_until(
                f"(() => {{ const p = document.querySelector({json.dumps(PARAMS)}); return p.textContent.includes({json.dumps(inst['generate']['reason'])}) && !p.querySelector('.gen-submit'); }})()",
                desc=f"[gen_reasons] reason in place of the form for {inst['name']}",
            )
            self.assert_comfy_link(inst, f"gen_reasons:{inst['name']}")
            if not index:
                self.shot("gen_reasons-generate", width)

    def not_ready(self, width: int) -> None:
        state = self.open("image_deploy", width)
        inst = _listed(state)[0]
        comfy = self.cdp.eval_js(_COMFY_JS)
        if comfy["disabled"] is not True or comfy["href"] is not None or comfy["reason"] != inst["comfy_ui"]["reason"]:
            raise AssertionError(f"[image_deploy] 打开 ComfyUI should be disabled with {inst['comfy_ui']['reason']!r} beside it: {comfy}")
        self.shot("image_deploy-generate", width)

    def empty(self, width: int) -> None:
        self.open("empty", width)
        shown = self.cdp.eval_js(
            """(() => {
              const box = document.querySelector('[data-slot="gen-empty"]');
              return { visible: !box.hidden && box.offsetParent !== null, split: !document.querySelector('[data-slot="gen-split"]').hidden,
                       buttons: [...box.querySelectorAll("button")].map((b) => b.textContent) };
            })()"""
        )
        if not shown["visible"] or shown["split"] or "部署设备" not in shown["buttons"]:
            raise AssertionError(f"[empty] the empty panel with the way to deploy expected: {shown}")
        self.shot("empty-generate", width)


def run(cdp: Any, srv: Any, chrome: Any, base: str, shot: Shot, widths: tuple[int, ...]) -> None:
    """Every 生成 check at every width (each step continues on the page the previous one left)."""
    checks = GenerateChecks(cdp, srv, chrome, base, shot)
    for width in widths:
        for step in (checks.ready, checks.rejected, checks.stream, checks.lost, checks.failed, checks.reasons, checks.not_ready, checks.empty):
            step(width)
