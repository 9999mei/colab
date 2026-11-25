"""模型目录 checks of the screenshot tool (A4, A5, A10).

`run` checks the catalog tab against the fixture server, once per width it gives: the seven columns and
usage, an in-use model's disabled edit with its reason, the detail view, edit → check → save, add with
the reasons list, the inline delete confirmation, and the catalog-error state. `run_live_round_trip`
deletes a model that presets reference through a real manager and repairs those presets in the preset
editor. Expected values are read from the fixtures or the manager, not retyped here.
"""

from __future__ import annotations

import json
from typing import Any, Callable

Shot = Callable[[str, int], None]

TABLE = '#catalog [data-slot="catalog-table-wrap"]'
ROWS = '#catalog [data-slot="catalog-models"] tr'
MODAL = '[data-slot="catalog-modal"]'
SAVE = '[data-slot="cm-foot"] .modal-foot-actions .btn-primary'

_ROW_OF = f"""const rowOf = (name) => [...document.querySelectorAll({json.dumps(ROWS)})]
  .find((tr) => tr.querySelector("td strong") && tr.querySelector("td strong").textContent === name);"""


def _click_in_row(name: str, label: str) -> str:
    return f"""(() => {{ {_ROW_OF}
      [...rowOf({json.dumps(name)}).querySelectorAll(".act-stack button")].find((b) => b.textContent === {json.dumps(label)}).click();
    }})()"""


class CatalogChecks:
    def __init__(self, cdp: Any, srv: Any, base: str, shot: Shot) -> None:
        self.cdp, self.srv, self.base, self.shot = cdp, srv, base, shot
        self.visits = 0

    def open(self, state: str, width: int) -> dict[str, Any]:
        self.srv.current_name = state
        self.visits += 1  # a distinct URL: navigating to the current URL with its #fragment does not reload
        self.cdp.navigate_and_wait_ready(f"{self.base}/?fixture={state}&visit={self.visits}#tab=catalog", width)
        self.cdp.wait_until(f"document.querySelectorAll({json.dumps(ROWS)}).length > 0", desc=f"[{state}] catalog rows")
        return self.srv.fixtures[state]["catalog"]

    def model(self, catalog: dict[str, Any], pred: Callable[[dict[str, Any]], bool], what: str) -> dict[str, Any]:
        found = next((m for m in catalog["models"] if pred(m)), None)
        if found is None:
            raise AssertionError(f"[catalog] the fixture has no model that {what}")
        return found

    def close_modal(self) -> None:
        self.cdp.eval_js(f"document.querySelector({json.dumps(MODAL + ' [data-slot=\"cm-close\"]')}).click()")
        self.cdp.wait_until(f"document.querySelector({json.dumps(MODAL)}).hidden", desc="catalog modal closed")

    def list_and_usage(self, width: int) -> None:
        catalog = self.open("run", width)
        used = self.model(catalog, lambda m: m["usage"]["machines"] and not m["edit"]["allowed"], "a machine uses")
        shown = self.cdp.eval_js(
            f"""(() => {{ {_ROW_OF}
              const row = rowOf({json.dumps(used["name"])});
              const edit = [...row.querySelectorAll(".act-stack button")].find((b) => b.textContent === "编辑");
              return {{
                heads: document.querySelectorAll({json.dumps(TABLE + ' thead th')}).length,
                cells: row.children.length,
                usage: row.querySelector(".usage-cell").textContent,
                editDisabled: edit.disabled, editTitle: edit.title,
                reason: (row.querySelector(".col-act .status-sub") || {{}}).textContent || "",
              }};
            }})()"""
        )
        presets = "、".join(p["name"] for p in used["usage"]["presets"])
        expected_usage = [*used["usage"]["machines"], f"预设：{presets}"]
        if shown["heads"] != 7 or shown["cells"] != 7:
            raise AssertionError(f"[catalog] seven columns expected: {shown}")
        if not all(text in shown["usage"] for text in expected_usage):
            raise AssertionError(f"[catalog] usage of {used['id']} should show {expected_usage}: {shown['usage']!r}")
        reason = used["edit"]["reason"]
        if not shown["editDisabled"] or shown["editTitle"] != reason or reason not in shown["reason"]:
            raise AssertionError(f"[catalog] edit of in-use {used['id']} should be disabled with {reason!r}: {shown}")
        self.shot("catalog-list", width)

    def detail(self, width: int) -> None:
        catalog = self.srv.fixtures["run"]["catalog"]
        model = self.model(catalog, lambda m: m["engine"] == "comfyui" and m["edit"]["allowed"], "is an editable ComfyUI model")
        entry = self.srv.api.fixture("catalog", f"model_{model['id']}")
        self.cdp.eval_js(_click_in_row(model["name"], "详情"))
        files = len(entry["draft"]["comfyui"]["files"])
        shown = self.cdp.wait_until(
            f"""(() => {{
              const m = document.querySelector({json.dumps(MODAL)});
              const rows = m.querySelectorAll('[data-slot="cm-body"] .modal-tbl tbody tr');
              if (m.hidden || rows.length !== {files}) return null;
              return {{ title: m.querySelector('[data-slot="cm-title"]').textContent, body: m.querySelector('[data-slot="cm-body"]').textContent,
                        buttons: [...m.querySelectorAll('[data-slot="cm-foot"] button')].map((b) => [b.textContent, b.disabled]) }};
            }})()""",
            desc=f"[catalog] detail of {model['id']} with {files} weight rows",
        )
        if shown["title"] != model["name"] or "ComfyUI 运行时" not in shown["body"] or ["编辑", False] not in shown["buttons"]:
            raise AssertionError(f"[catalog] detail of {model['id']} incomplete: {shown}")
        self.shot("catalog-detail", width)
        self.close_modal()

    def edit_and_save(self, width: int) -> None:
        catalog = self.srv.fixtures["run"]["catalog"]
        model = self.model(catalog, lambda m: m["edit"]["allowed"] and m["usage"]["presets"] and m["engine"] == "vllm", "presets reference and can be edited")
        self.cdp.eval_js(_click_in_row(model["name"], "编辑"))
        shown = self.cdp.wait_until(
            f"""(() => {{
              const m = document.querySelector({json.dumps(MODAL)});
              const ok = m.querySelector('[data-slot="cm-body"] .fit-verdict.is-ok');
              const save = m.querySelector({json.dumps(SAVE)});
              return ok && save && !save.disabled ? {{ title: m.querySelector('[data-slot="cm-title"]').textContent, body: m.querySelector('[data-slot="cm-body"]').textContent }} : null;
            }})()""",
            desc=f"[catalog] edit of {model['id']} checked, 保存 enabled",
        )
        if model["name"] not in shown["title"] or not all(p["name"] in shown["body"] for p in model["usage"]["presets"]):
            raise AssertionError(f"[catalog] edit modal should name {model['name']} and its presets: {shown}")
        self.shot("catalog-edit-checked", width)
        self.cdp.eval_js(f"document.querySelector({json.dumps(MODAL + ' ' + SAVE)}).click()")
        self.cdp.wait_until(f"document.querySelector({json.dumps(MODAL)}).hidden", desc="[catalog] modal closes on save")

    def add_with_reasons(self, width: int) -> None:
        reasons = self.srv.api.fixture("catalog", "check_reasons")["reasons"]
        self.cdp.eval_js('document.querySelector(\'#catalog [data-slot="catalog-new"]\').click()')
        self.cdp.wait_until(f"Boolean(document.querySelector({json.dumps(MODAL + ' [data-slot=\"cm-body\"] .cm-form')}))", desc="[catalog] add form")
        self.cdp.eval_js(f"document.querySelector({json.dumps(MODAL + ' .cm-form input[type=radio]')}).click()")  # any edit asks for a check
        shown = self.cdp.wait_until(
            f"""(() => {{
              const m = document.querySelector({json.dumps(MODAL)});
              const items = m.querySelectorAll('[data-slot="cm-body"] .fit-box.is-no .fit-reasons li');
              return items.length ? {{ items: [...items].map((li) => li.textContent), save: m.querySelector({json.dumps(SAVE)}).disabled }} : null;
            }})()""",
            desc="[catalog] add form lists the reasons",
        )
        missing = [r["message"] for r in reasons if not any(r["message"] in item for item in shown["items"])]
        if len(shown["items"]) != len(reasons) or missing or not shown["save"]:
            raise AssertionError(f"[catalog] add should list all {len(reasons)} reasons with 保存 disabled; missing {missing}: {shown}")
        self.shot("catalog-add-reasons", width)
        self.close_modal()

    def delete_confirm(self, width: int) -> None:
        catalog = self.srv.fixtures["run"]["catalog"]
        model = self.model(catalog, lambda m: m["delete"]["allowed"] and m["usage"]["presets"], "presets reference and can be deleted")
        self.cdp.eval_js(_click_in_row(model["name"], "删除"))
        text = self.cdp.wait_until(
            '(document.querySelector("#catalog .confirm-row") || {}).textContent', desc="[catalog] inline delete confirmation"
        )
        names = [p["name"] for p in model["usage"]["presets"]]
        if f"删除「{model['name']}」？" not in text or not all(n in text for n in names):
            raise AssertionError(f"[catalog] confirmation should name {model['name']} and presets {names}: {text!r}")
        self.shot("catalog-delete-confirm", width)
        self.cdp.eval_js('[...document.querySelectorAll("#catalog .confirm-row button")].find((b) => b.textContent === "仍然删除").click()')
        self.cdp.wait_until(
            '!document.querySelector("#catalog .confirm-row") && document.querySelector(\'#catalog [data-slot="catalog-action-error"]\').hidden',
            desc="[catalog] delete went through, confirmation gone",
        )

    def catalog_error(self, width: int) -> None:
        catalog = self.open("catalog", width)
        reasons = [r["message"] for r in catalog["error"]["reasons"]]
        shown = self.cdp.eval_js(
            """(() => {
              const box = document.querySelector('[data-slot="catalog-error-box"]');
              return { visible: !box.hidden, items: [...box.querySelectorAll('[data-slot="catalog-error-reasons"] li')].map((li) => li.textContent) };
            })()"""
        )
        if not shown["visible"] or len(shown["items"]) != len(reasons) or not all(any(r in i for i in shown["items"]) for r in reasons):
            raise AssertionError(f"[catalog] the error state should list every reason {reasons}: {shown}")
        self.shot("catalog-error", width)


def run(cdp: Any, srv: Any, base: str, shot: Shot, widths: tuple[int, ...]) -> None:
    """Every catalog check at every width (each step continues on the page the previous one left)."""
    checks = CatalogChecks(cdp, srv, base, shot)
    for width in widths:
        for step in (checks.list_and_usage, checks.detail, checks.edit_and_save, checks.add_with_reasons, checks.delete_confirm, checks.catalog_error):
            step(width)


# ---------------------------------------------------------------------- live


def run_live_round_trip(cdp: Any, url: str, app: Any, shot: Shot, widths: tuple[int, ...], *, account: str) -> None:
    """Two presets reference a model nobody runs; the model is deleted after the inline confirmation (real
    DELETE), then each preset is repaired in the preset editor, one per width (real PUT)."""
    from manager.contract import PresetDraft

    catalog = app.state().catalog
    keep = next(m.id for m in catalog.models if m.usage.machines)
    model = next(m for m in catalog.models if not m.usage.machines and m.delete.allowed and m.engine == "vllm")
    preset_ids = [
        app.presets.create(PresetDraft.model_validate(
            {"name": f"目录修复 {i + 1}", "idle_minutes": 30, "machines": [{"account": account, "gpu": "G4", "models": [model.id, keep]}]}
        ))
        for i in range(len(widths))
    ]

    cdp.navigate_and_wait_ready(f"{url}?round_trip=delete#tab=catalog", widths[0])
    cdp.eval_js(_click_in_row(model.name, "删除"))
    text = cdp.wait_until('(document.querySelector("#catalog .confirm-row") || {}).textContent', desc="[live] inline delete confirmation")
    if not all(f"目录修复 {i + 1}" in text for i in range(len(widths))):
        raise AssertionError(f"[live] confirmation should name both presets: {text!r}")
    cdp.eval_js('[...document.querySelectorAll("#catalog .confirm-row button")].find((b) => b.textContent === "仍然删除").click()')
    cdp.wait_until(f"(() => {{ {_ROW_OF} return !rowOf({json.dumps(model.name)}); }})()", desc="[live] deleted model left the table")
    if any(m.id == model.id for m in app.state().catalog.models):
        raise AssertionError(f"[live] {model.id} is still in the manager's catalog after delete")

    for preset_id, width in zip(preset_ids, widths):
        cdp.navigate_and_wait_ready(f"{url}?round_trip={preset_id}#tab=presets", width)
        cdp.eval_js(f'document.querySelector(\'tr.preset-row[data-preset-id="{preset_id}"] [data-action="edit-preset"]\').click()')
        row = cdp.wait_until(
            f"""(() => {{
              const box = document.querySelector('#deploy-modal [data-slot="dmm-models"]');
              const group = box && [...box.querySelectorAll('[data-slot="group-title"]')].find((t) => t.textContent === "不在目录中");
              const cb = box && box.querySelector('[data-slot="model-check"][value={json.dumps(model.id)}]');
              if (document.getElementById("deploy-modal").hidden || !group || !cb) return null;
              cb.scrollIntoView({{ block: "center" }});
              return {{ checked: cb.checked, note: cb.closest("label, div").textContent }};
            }})()""",
            desc=f"[live] preset editor lists {model.id} as not in the catalog",
        )
        if not row["checked"] or "已从模型目录删除" not in row["note"]:
            raise AssertionError(f"[live] the missing model should be a checked, removable row: {row}")
        shot(f"live-preset-missing-{width}", width)
        cdp.eval_js(f"document.querySelector('#deploy-modal [data-slot=\"model-check\"][value={json.dumps(model.id)}]').click()")
        cdp.wait_until('!document.querySelector(\'[data-slot="dm-submit"]\').disabled', desc="[live] 保存预设 enabled")
        cdp.eval_js('document.querySelector(\'[data-slot="dm-submit"]\').click()')
        cdp.wait_until('document.getElementById("deploy-modal").hidden', desc="[live] repaired preset saved")
        models = list(app.presets.get(preset_id).machines[0].models)
        if models != [keep]:
            raise AssertionError(f"[live] preset {preset_id} should now hold only {keep}, holds {models}")
