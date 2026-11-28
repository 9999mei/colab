"""Several machines of one model, the account's own machine cap, and the high-memory shape, in the screenshot tool.

`run` checks, against the fixture server's `multi` state and once per width it gives: the second machine of the image
model in its row (its numbered served name and the 高内存 tag; the first machine without the tag); the 账号 page's
同时运行台数上限 (the cap one account has, 不限 for the other); and the deploy dialog opened on the preset for a third
machine: the 高内存 choice shown and checked for its A100, hidden on GPUs the catalog does not offer it for and
offered again, unchecked, on one it does; and the name the check gives the model (将以 … 提供 · /image/…).

`run_live` checks the same against the real manager of the live check (scripts/gate/ui_shots.py): a second machine of
a model another machine serves, deployed from the dialog in the high-memory shape, gets the numbered name in its
record, its plan and its row; and the cap is set and cleared from the 账号 page. Expected values are read from the
fixtures and the manager, not retyped here, except the page's own fixed texts.
"""

from __future__ import annotations

import json
from typing import Any, Callable

from scripts.gate.ui_js import q, visible

Shot = Callable[[str, int], None]

STATE = "multi"
MODAL = "#deploy-modal"
HIGH_MEM = "高内存"
NO_CAP = "不限"
CAP_LABEL = "同时运行台数上限"
IMAGE_ENTRY = "qwen-image-2.1-uc"


def _served_line(model: dict[str, Any], name: str) -> str:
    """The dialog's line for a model served under a numbered name (the route as switch_parts.routeNodes shows it)."""
    route = f"{model['route_prefix']} 模型名 {name}" if model["kind"] == "llm" else f"{model['route_prefix']}/{name}"
    return f"{model['name']} 将以 {name} 提供 · {route} （{model['served_name']} 已由其他机器提供）"


_CARD_STATE = f"""(() => {{
  const card = {q(MODAL + " .machine-edit")};
  if (!card) return null;
  const wrap = card.querySelector('[data-slot="dmm-highmem-wrap"]'), box = card.querySelector('[data-slot="dmm-highmem"]');
  const served = card.querySelector('[data-slot="dmm-served"]');
  return {{ gpu: (card.querySelector('[data-slot="gpu-radio"]:checked') || {{}}).value || null,
           highMem: !wrap.hidden && wrap.offsetParent !== null ? box.checked : null,
           served: served.hidden ? [] : [...served.children].map((li) => li.textContent.replace(/\\s+/g, " ").trim()) }};
}})()"""


def _click(cdp: Any, selector: str) -> None:
    cdp.eval_js(f"{q(selector)}.click()")


def _pick_gpu(cdp: Any, gpu: str) -> None:
    _click(cdp, f'{MODAL} input[data-slot="gpu-radio"][value="{gpu}"]')


class MultiChecks:
    def __init__(self, cdp: Any, srv: Any, base: str, shot: Shot) -> None:
        self.cdp, self.srv, self.base, self.shot = cdp, srv, base, shot
        self.state = srv.fixtures[STATE]
        self.visits = 0
        self.image = next(m for m in self.state["catalog"]["models"] if m["id"] == IMAGE_ENTRY)
        self.preset = next(p for p in self.state["presets"] if p["fit"]["machines"][0]["served_names"])
        # the GPUs the preset's card can be switched to (its account's eligible ones), by the catalog's offer
        account = next(a for a in self.state["accounts"] if a["email"] == self.preset["machines"][0]["account"])
        eligible = {g["id"] for g in account["gpus"] if g["eligible"]}
        gpus = [g for g in self.state["catalog"]["gpus"] if g["id"] in eligible]
        self.offered = [g["id"] for g in gpus if g["high_mem_offered"]]
        self.not_offered = [g["id"] for g in gpus if not g["high_mem_offered"]]
        if not (self.offered and self.not_offered):
            raise AssertionError(f"[multi] the preset's account should be able to pick GPUs with and without 高内存: {gpus}")

    def open(self, width: int, tab: str) -> None:
        self.srv.current_name = STATE
        self.visits += 1  # a distinct URL: navigating to the current URL with its #fragment does not reload
        self.cdp.navigate_and_wait_ready(f"{self.base}/?fixture={STATE}&multi={self.visits}#tab={tab}", width)

    def rows(self, width: int) -> None:
        """Each machine of the image model in its row under the name it serves; the high-memory one tagged."""
        self.open(width, "running")
        image_machines = [m for m in self.state["machines"] if any(i["entry_id"] == IMAGE_ENTRY for i in m["instances"])]
        if len(image_machines) < 2 or not any(m["high_mem"] for m in image_machines):
            raise AssertionError(f"[multi] the state should run the image model twice, once in the high-memory shape")
        for m in image_machines:
            row = f"#m-{m['id']}"
            seen = self.cdp.wait_until(
                f"""(() => {{ const r = {q(row)}; if (!r) return null;
                  const tag = r.querySelector('[data-slot="mr-highmem-tag"]');
                  return {{ served: [...r.querySelectorAll('[data-slot="mrm-served"]')].map((e) => e.textContent),
                           tag: !tag.hidden && tag.offsetParent !== null ? tag.textContent : null,
                           tip: tag.title }}; }})()""",
                desc=f"[multi] row of {m['id']}",
            )
            expected = {"served": [i["served_name"] for i in m["instances"]], "tag": HIGH_MEM if m["high_mem"] else None}
            if {k: seen[k] for k in expected} != expected or "不是显存" not in seen["tip"]:
                raise AssertionError(f"[multi] row of {m['id']}: {seen}, expected {expected} and the tooltip")
        self.shot("multi-rows", width)

    def accounts(self, width: int) -> None:
        """同时运行台数上限: the account's cap as its number, 不限 (empty) for an account without one."""
        self.open(width, "accounts")
        for a in self.state["accounts"]:
            cap_input = f'tr.acct[data-account="{a["email"]}"] [data-slot="max-machines-input"]'
            cell = self.cdp.wait_until(
                f"""(() => {{ const i = {q(cap_input)}; if (!i) return null;
                  return {{ value: i.value, placeholder: i.placeholder, shown: i.offsetParent !== null,
                           label: i.closest("label").textContent.trim() }}; }})()""",
                desc=f"[multi] cap of {a['email_masked']}",
            )
            expected = {"value": "" if a["max_machines"] is None else str(a["max_machines"]), "placeholder": NO_CAP,
                        "shown": True, "label": CAP_LABEL}
            if cell != expected:
                raise AssertionError(f"[multi] cap of {a['email_masked']}: {cell}, expected {expected}")
        if all(a["max_machines"] is None for a in self.state["accounts"]):
            raise AssertionError("[multi] the state should have one account with a cap of its own")
        self.shot("multi-accounts", width)

    def dialog(self, width: int) -> None:
        """The preset of a third image machine: its A100 asked in the high-memory shape and the next numbered name;
        the choice is hidden on a GPU the catalog does not offer it for, and offered unchecked again on one it does."""
        self.open(width, "presets")
        deploy = f'tr.preset-row[data-preset-id="{self.preset["id"]}"] [data-action="deploy-preset"]'
        self.cdp.wait_until(visible(deploy), desc="[multi] preset row")
        _click(self.cdp, deploy)
        names = self.preset["fit"]["machines"][0]["served_names"]
        expected_line = _served_line(self.image, names[IMAGE_ENTRY])
        first = self.cdp.wait_until(
            f"(() => {{ const s = {_CARD_STATE}; return s && s.served.length ? s : null; }})()",
            desc="[multi] the dialog shows the name the check gave",
        )
        pm = self.preset["machines"][0]
        if first != {"gpu": pm["gpu"], "highMem": pm["high_mem"], "served": [expected_line]}:
            raise AssertionError(f"[multi] dialog on the preset: {first}, expected {pm['gpu']} 高内存 {pm['high_mem']} "
                                 f"and {expected_line!r}")
        self.shot("multi-dialog", width)
        for gpu in self.not_offered:
            _pick_gpu(self.cdp, gpu)
            if self.cdp.eval_js(_CARD_STATE)["highMem"] is not None:
                raise AssertionError(f"[multi] 高内存 is offered on {gpu}, which the catalog does not offer it for")
        for gpu in self.offered:
            _pick_gpu(self.cdp, gpu)
            if self.cdp.eval_js(_CARD_STATE)["highMem"] is not False:
                raise AssertionError(f"[multi] 高内存 on {gpu} after a GPU without it should be offered unchecked")
        _click(self.cdp, f'{MODAL} [data-slot="dm-cancel"]')


def run(cdp: Any, srv: Any, base: str, shot: Shot, widths: tuple[int, ...]) -> None:
    """Every check at every width."""
    checks = MultiChecks(cdp, srv, base, shot)
    for width in widths:
        for step in (checks.rows, checks.accounts, checks.dialog):
            step(width)


def run_live(cdp: Any, app: Any, *, account: str, other: str) -> None:
    """Against the real manager: on `other`, whose account runs the image model, a second machine of it is deployed
    from the dialog on an A100 in the high-memory shape (then stopped again); `account`'s cap is set and cleared."""
    served = next(r.served_name for r in app.state().gateway.routes if r.machine_id and r.kind == "image")
    model = next(m.model_dump(mode="json") for m in app.state().catalog.models if m.served_name == served)
    numbered = f"{served}-2"
    before = {r.id for r in app.deploy.list_records()}
    cdp.select_tab("running")
    _click(cdp, '[data-slot="btn-open-deploy"]')
    cdp.wait_until(f"!{q(MODAL)}.hidden", desc="[live multi] deploy dialog opened")
    cdp.eval_js(
        f"""(() => {{
          const psel = {q('[data-slot="dm-preset-sel"]')};
          psel.value = ""; psel.dispatchEvent(new Event("change", {{ bubbles: true }}));
          const asel = {q('[data-slot="dmm-account"]')};
          asel.value = {json.dumps(other)}; asel.dispatchEvent(new Event("change", {{ bubbles: true }}));
        }})()"""
    )
    _pick_gpu(cdp, "A100")
    cdp.eval_js(
        f"""(() => {{
          for (const cb of document.querySelectorAll('{MODAL} input[data-slot="model-check"]')) {{
            if (cb.checked !== (cb.value === {json.dumps(model["id"])})) cb.click();
          }}
          {q(MODAL + ' [data-slot="dmm-highmem"]')}.click();
        }})()"""
    )
    card = cdp.wait_until(
        f"""(() => {{ const s = {_CARD_STATE}; const ok = {q('[data-slot="dm-fit-box"]')}.classList.contains("is-ok");
          return ok && s.served.length && !{q('[data-slot="dm-submit"]')}.disabled ? s : null; }})()""",
        desc="[live multi] the check passed with the numbered name",
    )
    if card != {"gpu": "A100", "highMem": True, "served": [_served_line(model, numbered)]}:
        raise AssertionError(f"[live multi] dialog: {card}")
    _click(cdp, '[data-slot="dm-submit"]')
    cdp.wait_until(f"{q(MODAL)}.hidden", desc="[live multi] deployed")
    [mid] = [r.id for r in app.deploy.list_records() if r.id not in before]
    rec = app.deploy.get_record(mid)
    if (rec.high_mem, [i.served_name for i in rec.instances], [i["served_name"] for i in rec.plan["instances"]]) != (
        True, [numbered], [numbered]
    ):
        raise AssertionError(f"[live multi] record of {mid}: high_mem {rec.high_mem}, {rec.instances}, {rec.plan['instances']}")
    seen = cdp.wait_until(
        f"""(() => {{ const r = document.getElementById("m-{mid}"); if (!r) return null;
          const tag = r.querySelector('[data-slot="mr-highmem-tag"]');
          return {{ served: r.querySelector('[data-slot="mrm-served"]').textContent, tag: tag.hidden ? null : tag.textContent }}; }})()""",
        desc="[live multi] the new machine's row",
    )
    if seen != {"served": numbered, "tag": HIGH_MEM}:
        raise AssertionError(f"[live multi] row of {mid}: {seen}")
    app.stop_machine(mid)

    cdp.select_tab("accounts")
    cap_input = f'tr.acct[data-account="{account}"] [data-slot="max-machines-input"]'
    for typed, cap in (("1", 1), ("", None)):
        cdp.eval_js(f"""(() => {{ const i = {q(cap_input)}; i.value = {json.dumps(typed)};
          i.dispatchEvent(new Event("change", {{ bubbles: true }})); }})()""")
        cdp.wait_until(f"!{q(cap_input)}.disabled && {q(cap_input)}.value === {json.dumps(typed)}",
                       desc=f"[live multi] cap {cap} saved")
        if app.accounts.get_config(account).max_machines != cap:
            raise AssertionError(f"[live multi] the manager's cap of the account is {app.accounts.get_config(account).max_machines}, not {cap}")
