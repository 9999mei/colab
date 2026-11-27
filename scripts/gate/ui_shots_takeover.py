"""接管并部署 checks of the screenshot tool (take-over of a machine started from the Colab web page).

`run` checks, against the fixture server and once per width it gives, every state the page's take-over path can
be in: the unmanaged rows (one offered, one not with its reason); the row while its inspection runs; an
inspection answered with a refusal and with each error; the dialog opened on a passed inspection (take-over mode,
the fit for a choice that fits and one that does not); `inspection_required` closing it; a passed inspection
ending while another dialog is open; and the take-over submitted, the machine appearing with 网页接管 and its
measured memory. Expected values are read from the fixtures (tests/fixtures/{states,takeover}), not retyped here,
except the page's own fixed texts.
"""

from __future__ import annotations

import json
from typing import Any, Callable

Shot = Callable[[str, int], None]

INSPECT_WAIT_TEXT = "正在连接这台机器并检查硬件，通常约 40 秒，最长 3 分钟左右"
DIALOG_TITLE = "接管网页启动的机器"
NOTEBOOK_NOTICE = "接管后请不要在该网页笔记本中运行单元格，也不要重启它的运行时"
FIT_OK = "✓ 后端核算通过，可立即接管"
FIT_NO = "✗ 后端核算未通过，不能接管："
SUBMIT = "确定接管"
TAKEOVER_TAG = "网页接管"
ERRORS = ("error_unreachable", "error_forced_close", "error_releasing", "error_gone", "error_reauth", "error_upstream")
MODAL = "#deploy-modal"


def _q(selector: str) -> str:
    return f"document.querySelector({json.dumps(selector)})"


def _visible(selector: str) -> str:
    return f"(() => {{ const e = {_q(selector)}; return Boolean(e) && !e.hidden && e.offsetParent !== null; }})()"


class TakeoverChecks:
    def __init__(self, cdp: Any, srv: Any, base: str, shot: Shot) -> None:
        self.cdp, self.srv, self.base, self.shot = cdp, srv, base, shot
        self.answers = srv.api.takeover
        self.visits = 0
        unmanaged = srv.fixtures["unmanaged"]["unmanaged"]
        self.offered = next(u for u in unmanaged if u["takeover"]["allowed"])
        self.refused = next(u for u in unmanaged if not u["takeover"]["allowed"])
        self.row = f'.unmanaged-row[data-endpoint="{self.offered["endpoint"]}"]'

    # ---- helpers

    def open(self, width: int) -> None:
        self.srv.current_name = "unmanaged"
        self.answers.script({"inspect": None, "check": None, "take": None, "release": True})
        self.visits += 1  # a distinct URL: navigating to the current URL with its #fragment does not reload
        self.cdp.navigate_and_wait_ready(f"{self.base}/?fixture=unmanaged&takeover={self.visits}#tab=running", width)
        self.cdp.wait_until(_visible(f"{self.row} [data-slot=\"um-takeover\"]"), desc="[takeover] offered row")

    def press(self) -> None:
        self.cdp.eval_js(f"{_q(self.row + ' [data-slot=\"um-takeover\"]')}.click()")

    def row_error(self, expected: str, what: str) -> None:
        """The row shows `expected` as its error, its button offered again."""
        shown = self.cdp.wait_until(
            f"""(() => {{ const r = {_q(self.row)}; const e = r && r.querySelector('[data-slot="um-error"]');
              const b = r && r.querySelector('[data-slot="um-takeover"]');
              return e && !e.hidden && b && !b.disabled && b.textContent === "接管并部署" ? e.textContent : null; }})()""",
            desc=f"[takeover] {what} shown in the row",
        )
        if shown != expected:
            raise AssertionError(f"[takeover] {what}: the row shows {shown!r}, expected {expected!r}")

    def open_dialog(self, width: int) -> dict[str, Any]:
        self.open(width)
        self.answers.script({"inspect": "inspect_ok"})
        self.press()
        self.cdp.wait_until(
            f"!{_q(MODAL)}.hidden && {_q(MODAL + ' [data-slot=\"dm-title\"]')}.textContent === {json.dumps(DIALOG_TITLE)}",
            desc="[takeover] dialog opened in take-over mode",
        )
        return self.answers.fixture("inspect_ok")["body"]

    def fit_shown(self, verdict: str, reasons: list[str], *, submit_enabled: bool, what: str) -> None:
        state = self.cdp.wait_until(
            f"""(() => {{ const v = {_q(MODAL + ' [data-slot="dm-fit-verdict"]')};
              if (!v || !v.textContent.startsWith({json.dumps(verdict)})) return null;
              const s = {_q(MODAL + ' [data-slot="dm-submit"]')};
              return {{ reasons: {_q(MODAL + ' [data-slot="dm-fit-reasons"]')}.textContent, disabled: s.disabled, text: s.textContent }}; }})()""",
            desc=f"[takeover] {what}",
        )
        missing = [r for r in reasons if r not in state["reasons"]]
        if missing or state["disabled"] == submit_enabled or state["text"] != SUBMIT:
            raise AssertionError(f"[takeover] {what}: {state}; reasons missing {missing}")

    def toggle_model(self, model_id: str) -> None:
        self.cdp.eval_js(f"{_q(MODAL + f' [data-slot=\"model-check\"][value=\"{model_id}\"]')}.click()")

    # ---- the checks

    def rows(self, width: int) -> None:
        """One row offered (its button, no reason), one not (no button, the manager's reason)."""
        self.open(width)
        refused_row = f'.unmanaged-row[data-endpoint="{self.refused["endpoint"]}"]'
        state = self.cdp.eval_js(
            f"""(() => {{ const on = {_q(self.row)}, off = {_q(refused_row)};
              const vis = (r, s) => {{ const e = r.querySelector(s); return !e.hidden && e.offsetParent !== null; }};
              return {{ onButton: vis(on, '[data-slot="um-takeover"]'), onReason: vis(on, '[data-slot="um-takeover-reason"]'),
                       offButton: vis(off, '[data-slot="um-takeover"]'), offReason: off.querySelector('[data-slot="um-takeover-reason"]').textContent,
                       offReasonShown: vis(off, '[data-slot="um-takeover-reason"]'),
                       account: on.querySelector('[data-slot="um-account"]').textContent }}; }})()"""
        )
        expected = {"onButton": True, "onReason": False, "offButton": False, "offReason": self.refused["takeover"]["reason"],
                    "offReasonShown": True}
        if {k: state[k] for k in expected} != expected:
            raise AssertionError(f"[takeover] unmanaged rows: {state}, expected {expected}")
        todo = next(t for t in self.srv.fixtures["unmanaged"]["todo"] if t["kind"] == "unmanaged")
        if not todo["message"].startswith(state["account"]):
            raise AssertionError(f"[takeover] the row names {state['account']!r}, the to-do {todo['message']!r}")
        self.shot("takeover-rows", width)

    def inspecting(self, width: int) -> None:
        """While the inspection runs: the button says 检查中… and is disabled, 释放 too, and the wait text shows."""
        self.open(width)
        self.answers.script({"inspect": "inspect_refused", "hold": True})
        self.press()
        state = self.cdp.wait_until(
            f"""(() => {{ const r = {_q(self.row)}; const b = r.querySelector('[data-slot="um-takeover"]');
              if (b.textContent !== "检查中…") return null;
              const rel = r.querySelector('[data-action="release-unmanaged"]'), why = r.querySelector('[data-slot="um-takeover-reason"]');
              return {{ disabled: b.disabled, release: rel.disabled, text: why.textContent, shown: !why.hidden }}; }})()""",
            desc="[takeover] row while inspecting",
        )
        if state != {"disabled": True, "release": True, "text": INSPECT_WAIT_TEXT, "shown": True}:
            raise AssertionError(f"[takeover] row while inspecting: {state}")
        self.shot("takeover-inspecting", width)
        self.answers.script({"release": True})
        self.row_error(self.answers.fixture("inspect_refused")["body"]["refusal"], "the refusal")
        self.shot("takeover-refused", width)

    def errors(self, width: int) -> None:
        """Each error the inspection is answered with is shown in the row, as the manager states it."""
        self.open(width)
        for stem in ERRORS:
            self.answers.script({"inspect": stem})
            self.press()
            self.row_error(self.answers.fixture(stem)["body"]["error"]["message"], stem)
            if stem == ERRORS[0]:
                self.shot("takeover-error", width)

    def dialog(self, width: int) -> None:
        """Take-over mode: the account as text, the measured line instead of the GPU choice, both notices, no
        preset or machine controls; the fit for a choice that fits, and for one that does not."""
        insp = self.open_dialog(width)
        state = self.cdp.eval_js(
            f"""(() => {{ const m = {_q(MODAL)};
              const vis = (s) => {{ const e = m.querySelector(s); return Boolean(e) && !e.hidden && e.offsetParent !== null; }};
              return {{ accountText: vis('[data-slot="dmm-account-text"]') ? m.querySelector('[data-slot="dmm-account-text"]').textContent : null,
                       accountSelect: vis('[data-slot="dmm-account"]'), gpuChoice: vis('[data-slot="dmm-gpu-wrap"]'),
                       measured: vis('[data-slot="dmm-measured"]') ? m.querySelector('[data-slot="dmm-measured"]').textContent : null,
                       notices: [...m.querySelectorAll('[data-slot="dmm-measured-wrap"] .note, [data-slot="dm-idle-note-takeover"]')]
                         .filter((e) => !e.hidden && e.offsetParent !== null).map((e) => e.textContent),
                       idleNote: vis('[data-slot="dm-idle-note"]'), preset: vis('[data-slot="dm-preset-wrap"]'),
                       update: vis('[data-slot="dm-update-wrap"]'), add: vis('[data-slot="dm-add-machine"]'),
                       remove: vis('[data-slot="dmm-remove"]') }}; }})()"""
        )
        account = next(a for a in self.srv.fixtures["unmanaged"]["accounts"] if a["email"] == insp["account"])
        problems = []
        if state["accountText"] != account["email_masked"] or state["accountSelect"] or state["gpuChoice"]:
            problems.append("the account as text and no account or GPU choice")
        if not state["measured"] or not all(str(x) in state["measured"] for x in (insp["accelerator"], insp["gpu_name"])):
            problems.append("the measured hardware line")
        if len(state["notices"]) != 3 or NOTEBOOK_NOTICE not in state["notices"] or state["idleNote"]:
            problems.append("the notebook notice and the take-over idle note in place of the usual one")
        if state["preset"] or state["update"] or state["add"] or state["remove"]:
            problems.append("no preset, update, add, or remove controls")
        if problems:
            raise AssertionError(f"[takeover] dialog: {problems}: {state}")
        ok = self.answers.fixture("fit_ok")
        self.fit_shown(FIT_OK, [], submit_enabled=True, what="the fit of a choice that fits")
        self.shot("takeover-dialog", width)
        refused = self.answers.fixture("fit_refused")
        for model in refused["models"]:
            if model not in ok["models"]:
                self.toggle_model(model)
        reasons = [r["message"] for r in refused["body"]["reasons"]]
        self.fit_shown(FIT_NO, reasons, submit_enabled=False, what="the fit of a choice that does not fit")
        self.shot("takeover-dialog-refused", width)

    def inspection_required(self, width: int) -> None:
        """A check answered inspection_required closes the dialog and shows the manager's message in the row."""
        self.open_dialog(width)
        self.fit_shown(FIT_OK, [], submit_enabled=True, what="the fit before the inspection expired")
        self.answers.script({"check": "error_inspection_required"})
        self.toggle_model(self.answers.fixture("fit_refused")["models"][-1])
        self.cdp.wait_until(f"{_q(MODAL)}.hidden", desc="[takeover] dialog closed on inspection_required")
        self.row_error(self.answers.fixture("error_inspection_required")["body"]["error"]["message"], "inspection_required")
        self.shot("takeover-expired", width)

    def other_dialog(self, width: int) -> None:
        """A passed inspection that ends while another dialog is open does not replace it."""
        self.open(width)
        self.answers.script({"inspect": "inspect_ok", "hold": True})
        self.press()
        self.cdp.wait_until(f"{_q(self.row + ' [data-slot=\"um-takeover\"]')}.textContent === '检查中…'", desc="[takeover] inspecting")
        self.cdp.eval_js(f"{_q('[data-slot=\"btn-open-deploy\"]')}.click()")
        self.cdp.wait_until(f"!{_q(MODAL)}.hidden && {_q(MODAL + ' [data-slot=\"dm-title\"]')}.textContent === '部署设备'",
                            desc="[takeover] the deploy dialog open")
        self.answers.script({"release": True})
        self.cdp.wait_until(
            f"(() => {{ const b = {_q(self.row + ' [data-slot=\"um-takeover\"]')}; return !b.disabled && b.textContent === '接管并部署'; }})()",
            desc="[takeover] the inspection ended",
        )
        title = self.cdp.eval_js(f"{_q(MODAL)}.hidden ? null : {_q(MODAL + ' [data-slot=\"dm-title\"]')}.textContent")
        if title != "部署设备":
            raise AssertionError(f"[takeover] the open deploy dialog was replaced: title {title!r}")
        self.shot("takeover-other-dialog", width)
        self.cdp.eval_js(f"{_q(MODAL + ' [data-slot=\"dm-cancel\"]')}.click()")

    def submitted(self, width: int) -> None:
        """确定接管: the page shows the record the take-over made, with 网页接管 and the measured memory, in its row
        and its drawer."""
        self.open_dialog(width)
        self.fit_shown(FIT_OK, [], submit_enabled=True, what="the fit before the take-over")
        self.cdp.eval_js(f"{_q(MODAL + ' [data-slot=\"dm-submit\"]')}.click()")
        machine = next(m for m in self.srv.fixtures["takeover_running"]["machines"] if m["takeover"])
        mid = machine["id"]
        if self.answers.fixture("taken")["body"]["machine_ids"] != [mid]:
            raise AssertionError(f"[takeover] the take-over answer and the taken state name different machines")
        state = self.cdp.wait_until(
            f"""(() => {{ const r = document.getElementById("m-{mid}"), d = document.getElementById("log-drawer");
              if (!r || {_q(MODAL)}.hidden === false || d.hidden || d.dataset.machineId !== "{mid}") return null;
              const tag = r.querySelector('[data-slot="mr-takeover-tag"]');
              return {{ tag: !tag.hidden && tag.offsetParent !== null ? tag.textContent : null,
                       gpu: r.querySelector('[data-slot="mr-gpu"]').textContent,
                       drawer: d.querySelector('[data-slot="dr-title"]').textContent }}; }})()""",
            desc="[takeover] the taken-over machine in its row and drawer",
        )
        vram = round(float(machine["takeover"]["vram_gib"]), 1)  # as the page's fmtNum shows a figure
        vram_text = str(int(vram)) if vram.is_integer() else str(vram)
        expected = {"tag": TAKEOVER_TAG, "gpu": f"{machine['gpu']} · {vram_text}G",
                    "drawer": f"{machine['preset_name']} · {machine['gpu']} {vram_text}G"}
        if state != expected:
            raise AssertionError(f"[takeover] taken-over machine: {state}, expected {expected}")
        self.shot("takeover-running", width)


def run(cdp: Any, srv: Any, base: str, shot: Shot, widths: tuple[int, ...]) -> None:
    """Every take-over check at every width."""
    checks = TakeoverChecks(cdp, srv, base, shot)
    for width in widths:
        for step in (checks.rows, checks.inspecting, checks.errors, checks.dialog, checks.inspection_required,
                     checks.other_dialog, checks.submitted):
            step(width)
