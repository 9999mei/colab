"""更换模型 checks of the screenshot tool (design/ui-v6-a-switch-modal.html).

`run` checks, against the fixture server and once per width it gives, every state the page's switch path can be in:
the entry (a machine that may switch offers 更换模型 in its row and drawer; one that may not shows it disabled with
MachineView.switch.reason); the dialog in switch mode (the fixed machine card with its hardware line and current
models, the catalog with the current models checked and marked 当前, the name and idle defaults) and the check of the
current models; a choice that does not fit (the reasons, no 更换影响, no submit); a choice that fits (更换影响 naming each
model stopped and deployed, the preset left, the failure rule); a machine with jobs (更换影响 says they are lost and
its ComfyUI outputs go, the submit names how many); the switch
submitted (the body sent, the drawer on the machine in 更换中 with what it replaces, a machine at the stopping step, the
idle choice locked and naming what applies once the new models are ready); a
failed switch (更换失败, the manager's message, the machine kept and billing, 重新选择模型 reopening the dialog); and the
machine running again. Expected values are read from the fixtures (tests/fixtures/{states,switch}), not retyped
here, except the page's own fixed texts.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from scripts.gate.ui_js import q, visible

Shot = Callable[[str, int], None]

MODAL = "#deploy-modal"
DRAWER = "#log-drawer"
ENTRY_STATE = "run"  # the machines before a switch, and again after it
SWITCHING_STATE = "switching"
FAILED_STATE = "switch_failed"
FIT_OK = "✓ 后端核算通过，可立即更换"
FIT_NO = "✗ 后端核算未通过，不能更换："
SUBMIT = "确定更换"
SWITCHING_TAG = "更换中"
FAILED_TAG = "更换失败"
KEPT_TEXT = "更换失败 · 机器保留，仍在计费"
STEP_TEXTS = {"stopping": "正在停止原模型（机器保留）", "deploying": "正在部署新模型"}
TERMINAL = ("alloc_failed", "ended")
LOG_LINE = "已连接机器并启动代理"  # the fixture server's first log line (scripts/gate/ui_shots.py)


def _fmt(value: float) -> str:
    """A figure as the page's fmtNum shows it."""
    rounded = round(float(value), 1)
    return str(int(rounded)) if rounded.is_integer() else str(rounded)


def _jobs(machine: dict[str, Any]) -> int:
    return sum((i["running"] or 0) + (i["pending"] or 0) for i in machine["instances"])


class SwitchChecks:
    def __init__(self, cdp: Any, srv: Any, base: str, shot: Shot) -> None:
        self.cdp, self.srv, self.base, self.shot = cdp, srv, base, shot
        self.answers = srv.api.switch
        self.visits = 0
        self.fit_current = self.answers.fixture("switch_fit_current")
        self.fit_ok = self.answers.fixture("switch_fit_ok")
        self.fit_refused = self.answers.fixture("switch_fit_refused")
        current = sorted(self.fit_current["models"])
        self.machine = next(
            m for m in srv.fixtures[ENTRY_STATE]["machines"]
            if m["switch"]["allowed"] and sorted(i["entry_id"] for i in m["instances"]) == current
        )
        self.row = f'#m-{self.machine["id"]}'
        self.catalog = {m["id"]: m for m in srv.fixtures[ENTRY_STATE]["catalog"]["models"]}

    # ---- helpers

    def open(self, state: str, width: int) -> None:
        self.srv.current_name = state
        self.visits += 1  # a distinct URL: navigating to the current URL with its #fragment does not reload
        self.cdp.navigate_and_wait_ready(f"{self.base}/?fixture={state}&switch={self.visits}#tab=running", width)

    def eval(self, js: str) -> Any:
        return self.cdp.eval_js(js)

    def open_dialog(self, width: int, machine: dict[str, Any] | None = None) -> None:
        """The dialog opened from the row of `machine` (the entry machine by default) in the entry state."""
        m = machine or self.machine
        self.open(ENTRY_STATE, width)
        button = q(f'#m-{m["id"]} [data-slot="mr-btn-switch"]')
        self.eval(f"{button}.click()")
        title = f"更换模型 · {m['preset_name']}"
        self.cdp.wait_until(
            f"!{q(MODAL)}.hidden && {q(MODAL + ' [data-slot=\"dm-title\"]')}.textContent === {json.dumps(title)}",
            desc="[switch] dialog opened in switch mode",
        )

    def choose(self, models: list[str]) -> None:
        """Check exactly `models` in the dialog, one click per change, as a user does."""
        offered = self.eval(
            f"""(() => {{ const want = new Set({json.dumps(models)}), boxes = [...document.querySelectorAll('{MODAL} [data-slot="model-check"]')];
              for (const cb of boxes) if (cb.checked !== want.has(cb.value)) cb.click();
              return boxes.map((cb) => cb.value); }})()"""
        )
        missing = [mid for mid in models if mid not in offered]
        if missing:
            raise AssertionError(f"[switch] the fixtures choose {missing}, which the dialog does not offer (its catalog: {offered})")

    def fit_shown(self, verdict: str, reasons: list[str], *, submit: str | None, what: str) -> dict[str, Any]:
        """The fit box shows `verdict` with `reasons`; the submit says `submit` and is enabled, or is disabled (None)."""
        state = self.cdp.wait_until(
            f"""(() => {{ const v = {q(MODAL + ' [data-slot="dm-fit-verdict"]')};
              if (!v || !v.textContent.startsWith({json.dumps(verdict)})) return null;
              const s = {q(MODAL + ' [data-slot="dm-submit"]')}, impact = {q(MODAL + ' [data-slot="dm-impact"]')};
              if (s.disabled !== ({json.dumps(submit is None)})) return null;
              return {{ reasons: {q(MODAL + ' [data-slot="dm-fit-reasons"]')}.textContent, text: s.textContent,
                       error: {q(MODAL + ' [data-slot="dm-error"]')}.hidden ? null : {q(MODAL + ' [data-slot="dm-error"]')}.textContent,
                       impact: impact.hidden ? null : [...impact.querySelectorAll(".impact-list li:not(.impact-sep-li)")]
                         .map((li) => ({{ key: li.querySelector(".tag").textContent, text: li.textContent }})) }}; }})()""",
            desc=f"[switch] {what}",
        )
        missing = [r for r in reasons if r not in state["reasons"]]
        if missing or state["error"] is not None or (submit is not None and state["text"] != submit):
            raise AssertionError(f"[switch] {what}: {state}; reasons missing {missing}; submit expected {submit!r}")
        return state

    def submit_text(self, machine: dict[str, Any] | None = None) -> str:
        jobs = _jobs(machine or self.machine)
        return f"{SUBMIT}（中断 {jobs} 个任务）" if jobs else SUBMIT

    def drawer_of(self, machine_id: str) -> None:
        self.eval(f"{q(f'#m-{machine_id} [data-action=\"open-machine-log\"]')}.click()")
        self.cdp.wait_until(
            f'!{q(DRAWER)}.hidden && {q(DRAWER)}.dataset.machineId === {json.dumps(machine_id)}'
            f' && {q(DRAWER + " [data-slot=dr-log-pre]")}.textContent.includes({json.dumps(LOG_LINE)})',
            desc=f"[switch] drawer on {machine_id} with its log",
        )

    def action_state(self, scope: str, button: str, reason: str) -> dict[str, Any]:
        return self.eval(
            f"""(() => {{ const b = {q(scope + f' [data-slot="{button}"]')}, r = {q(scope + f' [data-slot="{reason}"]')};
              return {{ shown: !b.hidden, disabled: b.disabled, reason: r.hidden ? null : r.textContent,
                       described: b.getAttribute("aria-describedby") === (r.hidden ? null : r.id) }}; }})()"""
        )

    # ---- the checks

    def entry(self, width: int) -> None:
        """Every machine that has not ended offers 更换模型 as MachineView.switch says, in its row and its drawer."""
        blocked_state, blocked = next(
            (name, m) for name in sorted(self.srv.fixtures) for m in self.srv.fixtures[name]["machines"]
            if m["phase"] not in TERMINAL and not m["switch"]["allowed"]
        )
        for state in (ENTRY_STATE, blocked_state):
            self.open(state, width)
            for m in self.srv.fixtures[state]["machines"]:
                if m["phase"] in TERMINAL:
                    continue
                got = self.action_state(f"#m-{m['id']}", "mr-btn-switch", "mr-switch-reason")
                allowed = m["switch"]["allowed"]
                want = {"shown": True, "disabled": not allowed, "reason": None if allowed else m["switch"]["reason"], "described": True}
                if got != want:
                    raise AssertionError(f"[switch] row {m['id']} in {state}: {got}, expected {want}")
        self.drawer_of(blocked["id"])
        got = self.action_state(DRAWER, "dr-switch-btn", "dr-switch-reason")
        want = {"shown": True, "disabled": True, "reason": f"更换模型：{blocked['switch']['reason']}", "described": True}
        if got != want:
            raise AssertionError(f"[switch] drawer of {blocked['id']} in {blocked_state}: {got}, expected {want}")
        self.shot("switch-entry-blocked", width)

    def dialog(self, width: int) -> None:
        """Switch mode: the check of the current models; the machine card fixed to this machine with the figure that
        check fitted on, its current models with their jobs, the catalog with the current models checked and marked
        当前, the name and idle defaults."""
        self.open_dialog(width)
        m = self.machine
        self.fit_shown(FIT_OK, [], submit=self.submit_text(), what="the check of the current models")
        state = self.eval(
            f"""(() => {{ const d = {q(MODAL)};
              const vis = (s) => {{ const e = d.querySelector(s); return Boolean(e) && !e.hidden && e.offsetParent !== null; }};
              const picks = [...d.querySelectorAll('[data-slot="model-check"]')];
              const idle = d.querySelector('input[name="dm-idle"]:checked');
              return {{ title: d.querySelector('[data-slot="dmm-title"]').textContent,
                       account: d.querySelector('[data-slot="dmm-account-text"]').textContent,
                       hardware: d.querySelector('[data-slot="dmm-measured"]').textContent,
                       current: [...d.querySelectorAll('[data-slot="dmm-current"] .cur-name')].map((e) => e.textContent),
                       checked: picks.filter((c) => c.checked).map((c) => c.value).sort(),
                       marked: picks.filter((c) => !c.closest(".model-pick").querySelector('[data-slot="model-current"]').hidden).map((c) => c.value).sort(),
                       name: d.querySelector('[data-slot="dm-name"]').value,
                       idle: idle ? Number(idle.value) : null,
                       idleCurrent: [...d.querySelectorAll('[data-slot="dm-idle-current"]')].filter((e) => !e.hidden).map((e) => Number(e.closest(".choice").querySelector("input").value)),
                       controls: ["dm-preset-wrap", "dm-update-wrap", "dm-add-machine", "dmm-account", "dmm-gpu-wrap", "dmm-remove"].filter((s) => vis(`[data-slot="${{s}}"]`)) }}; }})()"""
        )
        account = next(a for a in self.srv.fixtures[ENTRY_STATE]["accounts"] if a["email"] == m["account"])
        ids = sorted(i["entry_id"] for i in m["instances"])
        problems = []
        if state["title"] != m["label"] or not state["account"].startswith(account["email_masked"]):
            problems.append("the card names the machine and its account")
        figure = self.fit_current["body"]["machines"][0]
        hardware = (m["gpu"], f"显存 {_fmt(figure['vram']['have'])} GB", f"磁盘可用 {_fmt(figure['disk']['have'])} GB")
        if not all(x in state["hardware"] for x in hardware):
            problems.append(f"the hardware line with the check's figure {hardware}")
        if len(state["current"]) != len(m["instances"]) or not all(i["name"] in c for i, c in zip(m["instances"], state["current"])):
            problems.append("the current models")
        if state["checked"] != ids or state["marked"] != ids:
            problems.append("the current models checked and marked 当前")
        idle = m["idle"]["minutes"]
        if state["name"] != m["preset_name"] or state["idle"] != idle or state["idleCurrent"] != [idle]:
            problems.append("the name and idle defaults")
        if state["controls"]:
            problems.append(f"no preset, update, add, account, GPU, or remove controls (shown: {state['controls']})")
        if problems:
            raise AssertionError(f"[switch] dialog: {problems}: {state}")
        self.shot("switch-dialog", width)

    def refused(self, width: int) -> None:
        """A choice that does not fit: the manager's reasons, no 更换影响, the submit disabled."""
        self.open_dialog(width)
        self.choose(self.fit_refused["models"])
        reasons = [r["message"] for r in self.fit_refused["body"]["reasons"]]
        state = self.fit_shown(FIT_NO, reasons, submit=None, what="the fit of a choice that does not fit")
        if state["impact"] is not None:
            raise AssertionError(f"[switch] 更换影响 shown for a refused choice: {state['impact']}")
        self.eval(f"{q(MODAL + ' [data-slot=\"dm-fit-box\"]')}.scrollIntoView({{ block: 'center' }})")
        self.shot("switch-refused", width)

    def impact(self, width: int) -> None:
        """A choice that fits: 更换影响 stops every current model and deploys every chosen one, names the preset the
        machine leaves and the failure rule; the submit names the interrupted jobs."""
        self.open_dialog(width)
        self.choose(self.fit_ok["models"])
        state = self.fit_shown(FIT_OK, [], submit=self.submit_text(), what="the fit of a choice that fits")
        rows = state["impact"] or []
        stops = [row["text"] for row in rows if row["key"] == "停止"]
        deploys = [row["text"] for row in rows if row["key"] == "部署"]
        keys = [row["key"] for row in rows]
        problems = []
        if len(stops) != len(self.machine["instances"]) or not all(i["name"] in t for i, t in zip(self.machine["instances"], stops)):
            problems.append("a 停止 line per current model")
        chosen = [cm for cm in self.catalog.values() if cm["id"] in self.fit_ok["models"]]
        if len(deploys) != len(chosen) or not all(cm["name"] in t for cm, t in zip(chosen, deploys)):
            problems.append("a 部署 line per chosen model, in catalog order")
        preset = next((row["text"] for row in rows if row["key"] == "预设"), None)
        if (preset is not None) != (self.machine["preset_id"] is not None) or (preset and self.machine["preset_name"] not in preset):
            problems.append("the preset line exactly for a machine of a preset")
        billing = next((row["text"] for row in rows if row["key"] == "计费"), "")
        if keys[-1] != "失败时" or not all(t in rows[-1]["text"] for t in ("机器保留，仍在计费", "低余额")) \
                or not all(t in billing for t in ("新模型全部就绪前不自动释放", "就绪后由机器上的代理按所选时间空闲释放")):
            problems.append("the billing and failure lines")
        if problems:
            raise AssertionError(f"[switch] 更换影响: {problems}: {rows}")
        self.eval(f"{q(MODAL + ' .modal-body')}.scrollTop = 1e6")
        self.shot("switch-impact", width)

    def jobs(self, width: int) -> None:
        """A machine with jobs running or queued: 更换影响 says they are lost and that its ComfyUI outputs go, and the
        submit names how many jobs the switch interrupts."""
        fit = self.answers.fixture("switch_fit_comfy")
        m = next(x for x in self.srv.fixtures[ENTRY_STATE]["machines"]
                 if sorted(i["entry_id"] for i in x["instances"]) == sorted(fit["models"]))
        if _jobs(m) == 0:
            raise AssertionError(f"[switch] {m['id']} (switch_fit_comfy) has no running or queued job to name")
        self.open_dialog(width, m)
        rows = self.fit_shown(FIT_OK, [], submit=self.submit_text(m), what="the check of a machine with jobs")["impact"] or []
        stops = " ".join(row["text"] for row in rows if row["key"] == "停止")
        lost = [f"执行中 {i['running'] or 0} 个、排队 {i['pending'] or 0} 个任务将中断并丢失"
                for i in m["instances"] if i["running"] or i["pending"]]
        # a ComfyUI model the new set serves again is back once ready; only one it no longer serves leaves 生成
        page = next((row["text"] for row in rows if row["key"] == "生成页"), "")
        served = {self.catalog[mid]["served_name"] for mid in fit["models"]}
        kept = [i["name"] for i in m["instances"] if i["comfy_ui"] is not None and i["served_name"] in served]
        if not all(text in stops for text in lost) or "输出" not in [row["key"] for row in rows] \
                or not kept or not all(f"{n} 在重新部署期间不可用" in page for n in kept) or "不再列出" in page:
            raise AssertionError(f"[switch] 更换影响 of {m['id']}: {rows}; expected {lost}, the ComfyUI outputs line, "
                                 f"and {kept} back once ready (not removed from 生成)")
        self.eval(f"{q(MODAL + ' .modal-body')}.scrollTop = 1e6")
        self.shot("switch-jobs", width)

    def submitted(self, width: int) -> None:
        """确定更换: the body the page sent; the drawer on the machine, 更换中 with what it replaces; a machine at the
        stopping step says so in its row."""
        self.open_dialog(width)
        self.choose(self.fit_ok["models"])
        self.fit_shown(FIT_OK, [], submit=self.submit_text(), what="the fit before the switch")
        before = len(self.answers.submits())
        self.eval(f"{q(MODAL + ' [data-slot=\"dm-submit\"]')}.click()")
        mid = self.machine["id"]
        switching = next(m for m in self.srv.fixtures[SWITCHING_STATE]["machines"] if m["id"] == mid)
        note = self.cdp.wait_until(
            f"""(() => {{ const d = {q(DRAWER)};
              if (!{q(MODAL)}.hidden || d.hidden || d.dataset.machineId !== {json.dumps(mid)}) return null;
              const n = d.querySelector('[data-slot="dr-switch-note"]');
              return n.hidden ? null : {{ note: n.textContent, tag: d.querySelector('[data-slot="dr-phase"]').textContent,
                                          row: {q(self.row + ' [data-slot="mr-phase-text"]')}.textContent }}; }})()""",
            desc="[switch] the drawer on the switching machine",
        )
        sent = self.answers.submits()[before:]
        body = {"name": self.machine["preset_name"], "idle_minutes": self.machine["idle"]["minutes"]}
        if len(sent) != 1 or sent[0]["machine"] != mid or {k: sent[0]["body"][k] for k in body} != body \
                or sorted(sent[0]["body"]["models"]) != sorted(self.fit_ok["models"]):
            raise AssertionError(f"[switch] submitted {sent}, expected one switch of {mid} with {body} and {self.fit_ok['models']}")
        sw = switching["switching"]
        names = [*sw["to_models"], *sw["from_models"], STEP_TEXTS[sw["step"]]]
        if note["tag"] != SWITCHING_TAG or note["row"] != SWITCHING_TAG or not all(n in note["note"] for n in names):
            raise AssertionError(f"[switch] switching machine: {note}, expected {SWITCHING_TAG} and {names}")
        stopping = next(m for m in self.srv.fixtures[SWITCHING_STATE]["machines"] if m["switching"] and m["switching"]["step"] == "stopping")
        sub = self.eval(f"{q('#m-' + stopping['id'] + ' [data-slot=mr-sub]')}.textContent")
        if sub != STEP_TEXTS["stopping"]:
            raise AssertionError(f"[switch] row of {stopping['id']} at the stopping step says {sub!r}")
        self.shot("switch-switching", width)
        self.idle_during_switch(width, mid)

        # the switch done: the machine runs again, the drawer drops the switch and offers 更换模型 again
        self.srv.current_name = ENTRY_STATE
        self.cdp.wait_until(
            f"""(() => {{ const d = {q(DRAWER)};
              return d.querySelector('[data-slot="dr-switch-note"]').hidden && d.dataset.machineId === {json.dumps(mid)}
                && !d.querySelector('[data-slot="dr-switch-btn"]').disabled && {q(self.row + ' [data-slot="mr-phase-text"]')}.textContent === "运行中"; }})()""",
            timeout=10.0,
            desc="[switch] the machine running again",
        )
        self.shot("switch-done", width)

    def idle_during_switch(self, width: int, mid: str) -> None:
        """While a switch runs, the idle choice (row and drawer) cannot change and names what the switch applies once
        the new models are ready (SwitchView.idle_minutes). Leaves the drawer open on `mid`."""
        def label(sw: dict[str, Any]) -> str:
            return "就绪后不自动释放" if sw["idle_minutes"] == 0 else f"就绪后为 {sw['idle_minutes']} 分钟"

        machines = {m["id"]: m for m in self.srv.fixtures[SWITCHING_STATE]["machines"] if m["switching"] and m["idle"] is not None}
        want = {**{f"row {i}": {"disabled": True, "text": label(m["switching"])} for i, m in machines.items()},
                "drawer": {"disabled": True, "text": label(machines[mid]["switching"])}}
        got_js = f"""Object.fromEntries([...document.querySelectorAll('.machine-row [data-slot="mr-idle-sel"]:not([hidden]), {DRAWER} [data-slot="dr-idle-sel"]:not([hidden])')]
          .map((s) => [s.closest('.machine-row') ? 'row ' + s.closest('.machine-row').dataset.machineId : 'drawer', {{ disabled: s.disabled, text: s.selectedOptions[0].textContent }}]))"""
        got = self.eval(got_js)
        if got != want:
            raise AssertionError(f"[switch] idle choices during the switch: {got}, expected {want}")
        self.eval(f"{q(DRAWER + ' [data-action=close-drawer]')}.click()")
        self.cdp.wait_until(f"{q(DRAWER)}.hidden", desc="[switch] drawer closed")
        self.shot("switch-switching-rows", width)  # the row labels in full (the drawer hides them at this width)
        self.drawer_of(mid)

    def failed(self, width: int) -> None:
        """A failed switch: 更换失败 and the manager's message in the row and drawer, the machine kept and billing,
        重新选择模型 and 停止并释放 offered; 重新选择模型 reopens the dialog on the choice the failed switch was made with
        (MachineView.switch_defaults: models, name, idle)."""
        self.open(FAILED_STATE, width)
        m = next(x for x in self.srv.fixtures[FAILED_STATE]["machines"] if x["phase"] == "failed" and x["failure"]["kind"] == "switch")
        message = m["failure"]["message"]
        row = self.eval(
            f"""({{ tag: {q(f'#m-{m["id"]} [data-slot="mr-phase-text"]')}.textContent,
                   err: {q(f'#m-{m["id"]} [data-slot="mr-err"]')}.textContent }})"""
        )
        if row != {"tag": FAILED_TAG, "err": message}:
            raise AssertionError(f"[switch] failed row: {row}, expected {FAILED_TAG} and {message!r}")
        self.drawer_of(m["id"])
        drawer = self.eval(
            f"""(() => {{ const d = {q(DRAWER)}; const s = (n) => d.querySelector(`[data-slot="${{n}}"]`);
              return {{ tag: s("dr-phase").textContent, text: s("dr-failure-text").textContent, policy: !s("dr-failure-policy").hidden,
                       reselect: !s("dr-switch-fail-actions").hidden && !s("dr-reselect-btn").disabled,
                       stop: !s("dr-stop-btn").hidden ? s("dr-stop-btn").textContent : null, idle: s("dr-idle-note").textContent }}; }})()"""
        )
        want = {"tag": FAILED_TAG, "text": f"{FAILED_TAG}：{message}", "policy": False, "reselect": True,
                "stop": "停止并释放", "idle": KEPT_TEXT}
        if drawer != want:
            raise AssertionError(f"[switch] failed drawer: {drawer}, expected {want}")
        self.shot("switch-failed", width)
        self.eval(f"{q(DRAWER + ' [data-slot=\"dr-reselect-btn\"]')}.click()")
        opened = self.cdp.wait_until(
            f"""(() => {{ if ({q(MODAL)}.hidden || {q(MODAL + ' [data-slot="dmm-title"]')}.textContent !== {json.dumps(m["label"])}) return null;
              const idle = document.querySelector('{MODAL} input[name="dm-idle"]:checked');
              return {{ models: [...document.querySelectorAll('{MODAL} [data-slot="model-check"]')].filter((c) => c.checked).map((c) => c.value).sort(),
                       name: {q(MODAL + ' [data-slot="dm-name"]')}.value, idle: idle ? Number(idle.value) : null }}; }})()""",
            desc="[switch] 重新选择模型 opened the dialog",
        )
        last = m["switch_defaults"]
        want = {"models": sorted(last["models"]), "name": last["name"], "idle": last["idle_minutes"]}
        if opened != want:
            raise AssertionError(f"[switch] 重新选择模型 opened on {opened}, expected the failed switch's choice {want}")
        self.eval(f"{q(MODAL + ' [data-slot=\"dm-cancel\"]')}.click()")


def run(cdp: Any, srv: Any, base: str, shot: Shot, widths: tuple[int, ...]) -> None:
    """Every switch check at every width."""
    checks = SwitchChecks(cdp, srv, base, shot)
    for width in widths:
        for step in (checks.entry, checks.dialog, checks.refused, checks.impact, checks.jobs, checks.submitted, checks.failed):
            step(width)
