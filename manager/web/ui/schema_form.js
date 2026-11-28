/* Colab GPU Manager — 生成 composer, drawn from the entry node's schema (pure UI; classic script, namespace
 * window.ColabUI.schemaForm). UI standard: design/ui-v5-b-composer.html (创作栏).
 * Layout only: the first basic multiline string is the prompt box; every basic media parameter except a mask is an
 * attachment tray (ColabUI.genAttach); a mask parameter (media.kind "mask") is the 遮罩 tool; basic enums are tool
 * icons with a choice popover; basic bools are toggle icons; everything else (numbers, other strings, advanced
 * parameters) sits in the 高级 popover. Icons for a few known parameter names are the template's look; any other
 * parameter gets a generic icon. The DOM is built once per schema and only updated in place, so a value being edited
 * (or a file input) is never replaced by a redraw. The caller owns media items, uploads, availability (bool blocked
 * reasons, mask state), the summary and the submit state; this form owns the values of its inputs.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { icon, iconButton } = window.ColabUI.genIcons;
  const { createTray } = window.ColabUI.genAttach;

  // the template's icons for parameters it draws; a per-value map picks the icon from the current value
  const PARAM_ICON = { ref_mode: { edit: "pencil", reference: "images" }, aspect_ratio: "ratio", upscale_4k: "maximize", enhance: "wand" };
  const MODE_ICON = { t2i: "type", edit: "pencil", inpaint: "brush", reference: "images" };
  const RATIO = /^(\d+):(\d+)$/;
  let formSeq = 0;

  const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
  const optionOf = (p, value) => (p.options || []).find((o) => same(o.value, value)) || null;

  function iconFor(p, value) {
    const m = PARAM_ICON[p.name];
    if (typeof m === "string") return m;
    if (m && m[value]) return m[value];
    return p.type === "bool" ? "toggle" : "list";
  }

  function rangeText(p) {
    if (p.min != null && p.max != null) return `${p.min}–${p.max}`;
    if (p.min != null) return `≥ ${p.min}`;
    if (p.max != null) return `≤ ${p.max}`;
    return "";
  }

  /** Splits the schema into the composer's places (layout only). */
  function layout(params) {
    const text = params.find((p) => p.type === "string" && p.multiline && !p.advanced) || null;
    const mask = params.find((p) => p.type === "media" && p.media.kind === "mask") || null;
    const trays = params.filter((p) => p.type === "media" && p.media.kind !== "mask" && !p.advanced);
    const enums = params.filter((p) => p.type === "enum" && !p.advanced);
    const bools = params.filter((p) => p.type === "bool" && !p.advanced);
    const placed = new Set([text, mask, ...trays, ...enums, ...bools].filter(Boolean));
    const fields = params.filter((p) => !placed.has(p));
    // image 1's parameter: the one a mask is drawn on, else the first basic image tray (dropped / pasted files go here)
    const primary = mask ? params.find((p) => p.name === mask.media.base) || null : trays.find((p) => p.media.kind === "image") || null;
    return { text, mask, trays, enums, bools, fields, primary };
  }

  /**
   * container: the .g-composer box. init: {schema, pop (ColabUI.genFloat popover)}.
   * cb: {onChange(), onAddFiles(param, File[]), onRemoveMedia(param, key), onMoveMedia(param, key, to), onMaskStart(),
   *      onMaskClear(), onMaskBack() (the 遮罩 popover's 「回到图1」), onSubmit(), onSeedMode("keep" | "random"),
   *      onBasisClose(), onUsePrev(), onFlashClose(), onOpenSettings(), onShowMedia(param, key) (a click or Enter on a
   *      thumbnail of image 1's tray: show that item on the stage)}
   * A thumbnail's corner key inserts its tag at the prompt's caret here; the caller only hands the tags to setMedia.
   */
  function create(container, init, cb) {
    const fid = `gf-${++formSeq}`;
    const params = init.schema.params;
    const pop = init.pop;
    const L = layout(params);
    const values = new Map(params.filter((p) => p.type !== "media").map((p) => [p.name, p.default]));
    const blocked = new Map(); // bool name → {reason, settings}
    const inputs = new Map(); // name → input element of a field (number / string / select / switch)
    const trays = new Map(); // media name → tray
    const toolBtns = new Map(); // name → tool button
    let maskState = { available: false, reason: null, mask: null };
    let ignored = { names: new Set(), modeLabel: null }; // params the current mode does not use (the manager's preview)
    const fieldWraps = new Map(); // 高级 field name → its wrapper
    const ignoredNote = () => (ignored.modeLabel ? `当前模式「${ignored.modeLabel}」不使用这一项` : "当前模式不使用这一项");
    let submitBusy = false;

    /* ---------- summary, basis, prompt ---------- */
    const modePill = h("span", { class: "g-mode-pill", hidden: true });
    const sumText = h("span", { class: "g-sum-text" });
    const flash = h("span", { class: "g-flash", role: "status", hidden: true });
    const summary = h("div", { class: "g-cmp-summary" }, modePill, sumText, flash);
    const basis = h("div", { class: "g-cmp-basis", role: "status", hidden: true });

    const textInput = L.text
      ? h("textarea", { class: "g-cmp-input", id: `${fid}-text`, rows: "1", spellcheck: "false", placeholder: L.text.tooltip || L.text.label, value: String(L.text.default || "") })
      : null;
    const prev = h("div", { class: "g-cmp-prev", hidden: true });
    const errs = h("ul", { class: "g-att-errs g-cmp-errs", role: "alert", hidden: true });

    /* ---------- tools ---------- */
    const tools = h("div", { class: "g-cmp-tools", role: "toolbar", "aria-label": "生成参数" });
    const goNote = h("span", { class: "g-go-note", "aria-live": "polite" });
    const go = h("button", { type: "button", class: "g-go" }, icon("sparkles"), "生成");
    go.addEventListener("click", () => cb.onSubmit());

    function growText() {
      if (!textInput) return;
      textInput.style.height = "auto";
      textInput.style.height = `${Math.min(textInput.scrollHeight, parseFloat(getComputedStyle(textInput).maxHeight) || 168)}px`;
    }
    // where a tag goes: the caret (or selection) once the box has had the focus, else its end
    let caretKnown = false;
    /** Inserts `text` at the caret through the box's own editing, so its input event follows and Ctrl+Z undoes it;
     *  the focus comes back with the caret after the text. */
    function insertAtCaret(text) {
      if (!textInput) throw new Error(`no prompt box to insert ${text} into`);
      const end = textInput.value.length;
      const from = caretKnown ? textInput.selectionStart : end;
      const to = caretKnown ? textInput.selectionEnd : end;
      textInput.focus({ preventScroll: true });
      textInput.setSelectionRange(from, to);
      if (!document.execCommand("insertText", false, text)) throw new Error(`this browser cannot insert ${text} into the prompt box`);
    }
    if (textInput) {
      textInput.addEventListener("focus", () => {
        caretKnown = true;
      });
      textInput.addEventListener("input", () => {
        values.set(L.text.name, textInput.value);
        growText();
        drawPrev();
        cb.onChange();
      });
      textInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) {
          e.preventDefault();
          cb.onSubmit();
        }
      });
    }

    /* enum: choice popover */
    function enumContent(p) {
      const current = values.get(p.name);
      const off = ignored.names.has(p.name);
      const ratios = (p.options || []).every((o) => RATIO.test(String(o.value)) || o.value === "auto");
      const pick = (o) => {
        if (off) return;
        values.set(p.name, o.value);
        refreshTools();
        cb.onChange();
        if (!ratios) pop.close();
        else pop.refresh(enumContent(p));
      };
      let list;
      if (ratios) {
        list = h("div", { class: "g-asp-grid", role: "group", "aria-label": p.label }, (p.options || []).map((o) => {
          const m = RATIO.exec(String(o.value));
          const s = m ? 24 / Math.max(Number(m[1]), Number(m[2])) : 0;
          const shape = m ? h("span", { class: "g-asp-shape", style: `width:${Math.round(Number(m[1]) * s)}px;height:${Math.round(Number(m[2]) * s)}px` }) : icon("sparkles");
          const on = same(o.value, current);
          const b = h("button", { type: "button", class: on ? "g-asp is-on" : "g-asp", "aria-pressed": String(on), "aria-disabled": off ? "true" : null }, h("span", { class: "g-asp-box" }, shape), o.label);
          b.addEventListener("click", () => pick(o));
          return b;
        }));
      } else {
        list = h("div", { class: "g-opts", role: "radiogroup", "aria-label": p.label }, (p.options || []).map((o) => {
          const on = same(o.value, current);
          const b = h("button", { type: "button", class: on ? "g-opt is-on" : "g-opt", role: "radio", "aria-checked": String(on), "aria-disabled": off ? "true" : null },
            h("span", { class: "g-opt-ic" }, icon(iconFor(p, o.value))),
            h("span", { class: "g-opt-body" }, h("b", { text: o.label })),
            h("span", { class: "g-opt-check" }, icon("check"))
          );
          b.addEventListener("click", () => pick(o));
          return b;
        }));
      }
      return h("div", null, h("div", { class: "g-pop-head" }, h("b", { text: p.label }), off ? h("span", { class: "g-muted", text: ignoredNote() }) : null), list, p.tooltip ? h("p", { class: "g-pop-note", text: p.tooltip }) : null);
    }

    /* a param the current mode does not use: why its tool is grey */
    function ignoredContent(p) {
      return h("div", null, h("div", { class: "g-pop-head" }, h("b", { text: p.label })), h("p", { class: "g-pop-text", text: `${ignoredNote()}；${p.tooltip || "换一种模式后生效"}` }));
    }

    /* bool: toggle, or the reason it is unavailable */
    function blockedContent(p) {
      const b = blocked.get(p.name);
      const settings = b.settings ? h("button", { type: "button", class: "g-btn is-sm is-soft" }, icon("settings"), "打开本机设置") : null;
      if (settings) settings.addEventListener("click", () => {
        pop.close();
        cb.onOpenSettings();
      });
      return h("div", null, h("div", { class: "g-pop-head" }, icon("alert"), h("b", { text: `${p.label}暂不可用` })), h("p", { class: "g-pop-text", text: b.reason }), settings);
    }

    /* mask: the drawn mask, or why it cannot be drawn */
    function maskContent() {
      const p = L.mask;
      const head = h("div", { class: "g-pop-head" }, h("b", { text: p.label }), h("span", { class: "g-muted", text: "可选" }));
      const m = maskState.mask;
      const start = (text) => {
        const b = h("button", { type: "button", class: "g-btn is-sm is-soft" }, icon("brush"), text);
        b.addEventListener("click", () => {
          pop.close();
          cb.onMaskStart();
        });
        return b;
      };
      // the stage shows another image than image 1: the way back to it, next to the reason
      const back = () => {
        if (!maskState.back) return null;
        const b = h("button", { type: "button", class: "g-btn is-sm is-soft" }, icon("chevronLeft"), "回到图1");
        b.addEventListener("click", () => {
          pop.close();
          cb.onMaskBack();
        });
        return b;
      };
      if (m) {
        const edit = iconButton({ icon: "brush", tip: "修改遮罩", size: "sm", disabled: !maskState.available, onClick: () => { pop.close(); cb.onMaskStart(); } });
        const clear = iconButton({ icon: "trash", tip: "清除遮罩", size: "sm", tone: "danger", onClick: () => { pop.close(); cb.onMaskClear(); } });
        const state = m.state === "uploading" ? "上传中…" : m.state === "failed" ? m.error : null;
        return h("div", null, head,
          h("div", { class: "g-mask-card" },
            m.thumb ? h("img", { class: maskState.available ? "" : "is-stale", src: m.thumb, alt: "图1 与遮罩" }) : null,
            h("div", { class: "g-mask-info" },
              h("b", { text: m.cover != null ? `已绘制 · 覆盖约 ${Math.max(1, Math.round(m.cover * 100))}%` : "已有遮罩" }),
              h("span", { text: "白 = 重绘，黑 = 保留" }),
              state ? h("span", { class: "g-warn-text", text: state }) : null,
              maskState.available ? null : h("span", { class: "g-warn-text", text: maskState.reason }),
              h("div", { class: "g-mask-acts" }, edit, clear)
            )
          ),
          back(),
          h("p", { class: "g-pop-note", text: "换掉或移除图1 会清除遮罩。" })
        );
      }
      if (!maskState.available) return h("div", null, head, h("p", { class: "g-pop-text", text: maskState.reason }), back());
      return h("div", null, head, p.tooltip ? h("p", { class: "g-pop-text", text: p.tooltip }) : null, start("在图1 上绘制"));
    }

    /* 高级: every other field */
    function field(p) {
      const id = `${fid}-${p.name}`;
      const v = values.get(p.name);
      let input;
      if (p.type === "media") {
        const tray = createTray({ name: p.name, label: p.label, kind: p.media.kind, max: p.media.max }, mediaCb(p.name));
        trays.set(p.name, tray);
        tray.setItems([], { base: false, shown: null });
        return wrapField(p, h("div", { class: "g-fld is-wide" }, h("span", { class: "g-fld-label", text: p.label }), tray.el, p.tooltip ? h("span", { class: "g-fld-note", text: p.tooltip }) : null));
      }
      if (p.type === "bool") {
        input = h("input", { type: "checkbox", role: "switch", id, checked: Boolean(v) });
        input.addEventListener("change", () => {
          values.set(p.name, input.checked);
          cb.onChange();
        });
        inputs.set(p.name, input);
        return wrapField(p, h("div", { class: "g-fld is-switch" },
          h("span", { class: "g-fld-row" }, h("label", { class: "g-fld-label", for: id, text: p.label }), h("label", { class: "g-switch" }, input, h("span", { class: "g-switch-ui" }))),
          p.tooltip ? h("span", { class: "g-fld-note", text: p.tooltip }) : null
        ));
      }
      if (p.type === "enum") {
        input = h("select", { class: "g-select", id }, (p.options || []).map((o, i) => h("option", { value: String(i), text: o.label, selected: same(o.value, v) ? true : null })));
        input.addEventListener("change", () => {
          values.set(p.name, p.options[Number(input.value)].value);
          cb.onChange();
        });
      } else if (p.type === "int" || p.type === "float") {
        input = h("input", { class: "g-input g-num", type: "number", id, value: v == null ? "" : String(v), min: p.min, max: p.max, step: p.step != null ? p.step : p.type === "int" ? 1 : "any" });
        input.addEventListener("input", () => {
          values.set(p.name, input.value === "" ? null : Number(input.value));
          cb.onChange();
        });
      } else {
        input = p.multiline ? h("textarea", { class: "g-input g-textarea", id, rows: "3", value: v == null ? "" : String(v) }) : h("input", { class: "g-input", type: "text", id, value: v == null ? "" : String(v) });
        input.addEventListener("input", () => {
          values.set(p.name, input.value);
          cb.onChange();
        });
      }
      inputs.set(p.name, input);
      const range = rangeText(p);
      return wrapField(p, h("div", { class: p.multiline ? "g-fld is-wide" : "g-fld" },
        h("label", { class: "g-fld-label", for: id }, p.label, range ? " " : null, range ? h("span", { class: "g-muted", text: range }) : null),
        p.type === "enum" ? h("span", { class: "g-select-wrap" }, input, icon("chevron")) : input,
        p.tooltip ? h("span", { class: "g-fld-note", text: p.tooltip }) : null
      ));
    }
    function wrapField(p, el) {
      fieldWraps.set(p.name, el);
      return el;
    }
    const advBox = L.fields.length ? h("div", null, h("div", { class: "g-pop-head" }, h("b", { text: "高级参数" })), h("div", { class: "g-adv-grid" }, L.fields.map(field))) : null;

    function openPop(kind, anchor, content) {
      if (pop.kind === kind) {
        pop.close();
        return;
      }
      pop.open(kind, anchor, content);
    }

    function toolButton(p, kind) {
      const b = iconButton({ icon: "list", tip: p.label, attrs: { "aria-haspopup": "dialog", "aria-expanded": "false" } });
      b.addEventListener("click", () => {
        if (kind === "enum") openPop(`p:${p.name}`, b, enumContent(p));
        else if (kind === "bool") {
          if (ignored.names.has(p.name)) openPop(`p:${p.name}`, b, ignoredContent(p));
          else if (blocked.get(p.name)) openPop(`p:${p.name}`, b, blockedContent(p));
          else {
            values.set(p.name, !values.get(p.name));
            refreshTools();
            cb.onChange();
          }
        } else if (kind === "mask") openPop("mask", b, maskContent());
        else if (kind === "adv") openPop("advanced", b, advBox);
      });
      toolBtns.set(kind === "adv" ? "__adv" : p.name, b);
      return b;
    }

    /** Updates a tool button in place (icon, value text, tooltip, state) so an open popover keeps its anchor. */
    function setButton(b, o) {
      const label = o.tip.split(" · ")[0];
      b.dataset.tip = o.tip;
      b.setAttribute("aria-label", label);
      if (o.disabled) b.setAttribute("aria-disabled", "true");
      else b.removeAttribute("aria-disabled");
      b.classList.toggle("is-blocked", Boolean(o.blocked));
      if ("pressed" in o) b.setAttribute("aria-pressed", String(Boolean(o.pressed)));
      else b.removeAttribute("aria-pressed");
      b.replaceChildren(...[icon(o.icon), o.text != null ? h("span", { class: "g-val", text: o.text }) : null, o.dot ? h("i", { class: o.dot === "warn" ? "g-ib-dot is-warn" : "g-ib-dot", "aria-hidden": "true" }) : null].filter(Boolean));
    }

    function refreshTools() {
      for (const p of L.enums) {
        const v = values.get(p.name);
        const o = optionOf(p, v);
        const perValue = PARAM_ICON[p.name] && typeof PARAM_ICON[p.name] === "object";
        const off = ignored.names.has(p.name);
        const tip = off ? `${p.label} · ${ignoredNote()}` : `${p.label} · ${o ? o.label : "未选"}${p.tooltip ? `；${p.tooltip}` : ""}`;
        setButton(toolBtns.get(p.name), { icon: iconFor(p, v), text: perValue ? null : o ? o.label : "—", tip, disabled: off });
      }
      if (L.mask) {
        const m = maskState.mask;
        const cover = m && m.cover != null ? `已绘制，覆盖约 ${Math.max(1, Math.round(m.cover * 100))}%` : "已有遮罩";
        const tip = m ? `${L.mask.label} · ${cover}${maskState.available ? "" : `；${maskState.reason}`}` : maskState.available ? `${L.mask.label} · 可选，只重绘涂到的部分` : `${L.mask.label} · ${maskState.reason}`;
        const bad = m && (m.state === "failed" || !maskState.available);
        setButton(toolBtns.get(L.mask.name), { icon: "brush", tip, disabled: !m && !maskState.available, dot: m ? (bad ? "warn" : "on") : null });
      }
      for (const p of L.bools) {
        const b = blocked.get(p.name);
        const on = Boolean(values.get(p.name)) && !b;
        if (ignored.names.has(p.name)) setButton(toolBtns.get(p.name), { icon: iconFor(p), tip: `${p.label} · ${ignoredNote()}`, disabled: true });
        else if (b) setButton(toolBtns.get(p.name), { icon: iconFor(p), tip: `${p.label} · 不可用：${b.reason}`, disabled: true, blocked: true, dot: "warn" });
        else setButton(toolBtns.get(p.name), { icon: iconFor(p), tip: `${p.label} · ${on ? "已开" : "关"}${p.tooltip ? `；${p.tooltip}` : ""}`, pressed: on });
      }
      if (advBox) {
        const set = L.fields.filter((p) => p.type !== "media" && !same(values.get(p.name), p.default)).map((p) => p.label);
        setButton(toolBtns.get("__adv"), { icon: "sliders", tip: `高级 · ${set.length ? `已改 ${set.join("、")}` : "全部为默认值"}`, dot: set.length ? "on" : null });
      }
      if (pop.kind === "mask" && L.mask) pop.refresh(maskContent());
      const open = pop.kind && pop.kind.startsWith("p:") ? params.find((p) => `p:${p.name}` === pop.kind) : null;
      if (open && open.type === "bool" && !blocked.get(open.name) && !ignored.names.has(open.name)) pop.close();
      if (open && open.type === "enum") pop.refresh(enumContent(open));
    }

    const sep = () => h("span", { class: "g-tsep", "aria-hidden": "true" });
    const group1 = [...L.enums.map((p) => toolButton(p, "enum")), L.mask ? toolButton(L.mask, "mask") : null].filter(Boolean);
    const group2 = L.bools.map((p) => toolButton(p, "bool"));
    const group3 = advBox ? [toolButton({ label: "高级" }, "adv")] : [];
    const groups = [group1, group2, group3].filter((g) => g.length);
    tools.replaceChildren(...groups.flatMap((g, i) => (i ? [sep(), ...g] : g)));

    /* ---------- media trays ---------- */
    function mediaCb(name) {
      return {
        onAddFiles: (files) => cb.onAddFiles(name, files),
        onRemove: (key) => cb.onRemoveMedia(name, key),
        onMove: (key, to) => cb.onMoveMedia(name, key, to),
        onInsert: insertAtCaret,
        // only image 1's tray switches the stage (the stage shows that tray's items)
        onShow: L.primary && name === L.primary.name ? (key) => cb.onShowMedia(name, key) : null,
      };
    }
    const trayEls = L.trays.map((p) => {
      const tray = createTray({ name: p.name, label: p.label, kind: p.media.kind, max: p.media.max, hint: `${p.label}（可选）${p.tooltip ? ` · ${p.tooltip}` : ""}`, paste: p === L.primary }, mediaCb(p.name));
      trays.set(p.name, tray);
      tray.setItems([], { base: false, shown: null });
      return tray.el;
    });

    const card = h("div", { class: "g-cmp-card", dataset: { drop: "composer" } },
      trayEls,
      textInput ? h("label", { class: "g-sr-only", for: `${fid}-text`, text: L.text.label }) : null,
      textInput,
      prev,
      errs,
      h("div", { class: "g-cmp-bar" }, tools, h("div", { class: "g-cmp-go" }, goNote, go))
    );
    const root = h("div", { class: "g-cmp" }, h("div", { class: "g-cmp-top" }, summary), basis, card);
    container.replaceChildren(root);
    refreshTools();
    growText();

    function drawPrev() {
      const text = prev.dataset.text || "";
      const show = Boolean(text) && Boolean(textInput) && !textInput.value;
      prev.hidden = !show;
    }

    return {
      layout: L,
      /** Values of every non-media parameter, as edited (bools as set, even when blocked; the caller decides). */
      getValues: () => Object.fromEntries(values),
      /** Puts values back into the form (复用参数 / 以此图继续编辑); unknown names are ignored by the caller. */
      setValues(next) {
        for (const [name, v] of Object.entries(next)) {
          if (!values.has(name)) continue;
          values.set(name, v);
          const input = inputs.get(name);
          if (L.text && name === L.text.name) textInput.value = v == null ? "" : String(v);
          else if (input && input.type === "checkbox") input.checked = Boolean(v);
          else if (input && input.tagName === "SELECT") {
            const p = params.find((x) => x.name === name);
            input.value = String(p.options.findIndex((o) => same(o.value, v)));
          } else if (input) input.value = v == null ? "" : String(v);
        }
        growText();
        drawPrev();
        refreshTools();
      },
      /** items for one media parameter's tray, and mark {base, shown} (see ColabUI.genAttach). */
      setMedia(name, items, mark) {
        trays.get(name).setItems(items, mark);
      },
      openPicker(name) {
        trays.get(name).openPicker();
      },
      /** state: {available, reason, back (the stage shows another image: offer 「回到图1」), mask: {thumb, cover, state, error} | null} */
      setMask(state) {
        maskState = state;
        refreshTools();
      },
      /** reasons: {boolName: {reason, settings: bool} | null} — the toggle shows off and explains why. */
      /** d: {names: [param], modeLabel} — params the current mode does not use: their tools and fields go grey. */
      setIgnored(d) {
        ignored = { names: new Set(d.names), modeLabel: d.modeLabel };
        for (const [name, wrap] of fieldWraps) wrap.classList.toggle("is-ignored", ignored.names.has(name));
        refreshTools();
      },
      setBlocked(reasons) {
        blocked.clear();
        for (const [name, b] of Object.entries(reasons)) if (b) blocked.set(name, b);
        refreshTools();
      },
      /** s: {modeKey, modeLabel, text, warn} — the mode line above the card (from the manager's preview). */
      setSummary(s) {
        modePill.hidden = !s.modeLabel;
        modePill.replaceChildren(icon(MODE_ICON[s.modeKey] || "sparkles"), s.modeLabel || "");
        sumText.replaceChildren(s.warn ? h("span", { class: "g-sum-warn" }, icon("alert"), s.warn) : s.text || "");
        sumText.dataset.tip = s.modeLabel && s.text ? `将执行 · ${s.modeLabel} · ${s.text}` : "";
        if (!sumText.dataset.tip) delete sumText.dataset.tip;
      },
      /** text: a one-off note (e.g. 遮罩已清除) next to the summary, or null. */
      setFlash(text) {
        flash.hidden = !text;
        if (!text) return;
        flash.replaceChildren(icon("info"), text, iconButton({ icon: "x", tip: "知道了", size: "xs", onClick: () => cb.onFlashClose() }));
      },
      /** b: null | {kind: "reuse", no (the record's shown number), seed, seedMode, lost: [label]} | {kind: "continue", no, dropped} */
      setBasis(b) {
        basis.hidden = !b;
        if (!b) {
          basis.replaceChildren();
          return;
        }
        const close = iconButton({ icon: "x", tip: "收起", size: "xs", onClick: () => cb.onBasisClose() });
        if (b.kind === "continue") {
          basis.replaceChildren(
            h("div", { class: "g-basis-row" }, h("span", { class: "g-basis-ic" }, icon("squarePen")), h("span", { class: "g-basis-title" }, "以 ", h("b", { class: "g-num", text: b.no }), " 的结果继续编辑"), close),
            h("p", { class: "g-basis-note", text: `结果已设为图1，选项和种子回到默认，遮罩和提示词已清空${b.dropped ? `；原来的 ${b.dropped} 张参考图已移出（需要的话在历史里点「加入参考图」）` : ""}。在图1 上画遮罩可以只改一部分。` })
          );
          return;
        }
        const seg = h("span", { class: "g-seedseg", role: "radiogroup", "aria-label": "种子" });
        if (b.seed != null) {
          const keep = h("button", { type: "button", role: "radio", "aria-checked": String(b.seedMode === "keep") }, "沿用种子 ", h("span", { class: "g-num", text: String(b.seed) }));
          const random = h("button", { type: "button", role: "radio", "aria-checked": String(b.seedMode === "random") }, icon("dices"), "随机种子");
          keep.addEventListener("click", () => cb.onSeedMode("keep"));
          random.addEventListener("click", () => cb.onSeedMode("random"));
          seg.append(keep, random);
        }
        basis.replaceChildren(
          h("div", { class: "g-basis-row" }, h("span", { class: "g-basis-ic" }, icon("copy")), h("span", { class: "g-basis-title" }, "已复用 ", h("b", { class: "g-num", text: b.no }), " 的参数"), b.seed != null ? seg : null, close),
          h("p", { class: "g-basis-note" }, "参考图和遮罩用那台 ComfyUI 上已有的文件，不用重新上传。", b.lost.length ? h("span", { class: "g-basis-warn", text: `这条记录开了${b.lost.join("、")}，当前连接不能开，这次按关提交。` }) : null)
        );
      },
      /** text: the previous prompt offered after 以此图继续编辑 (placeholder + one-click fill), or null. */
      setPrev(text) {
        prev.dataset.text = text || "";
        if (textInput) textInput.placeholder = text ? `上一次：${text}` : L.text.tooltip || L.text.label;
        const fillBtn = iconButton({ icon: "fill", tip: "填入上次的提示词", size: "xs", onClick: () => cb.onUsePrev() });
        prev.replaceChildren(icon("history"), h("span", { text: `上一次：${text || ""}` }), fillBtn);
        drawPrev();
      },
      /** s: {disabled, note, tone ("info" | "warn" | "danger" | ""), busy} */
      setSubmit(s) {
        submitBusy = Boolean(s.busy);
        go.disabled = Boolean(s.disabled) || submitBusy;
        go.replaceChildren(icon("sparkles"), submitBusy ? "提交中…" : "生成");
        goNote.textContent = s.note || "";
        goNote.className = `g-go-note${s.tone ? ` is-${s.tone}` : ""}`;
      },
      /** lines: a rejected submit's message and reasons, or [] */
      setErrors(lines) {
        errs.replaceChildren(...lines.map((t) => h("li", null, icon("alert"), t)));
        errs.hidden = !lines.length;
      },
      setDim(value) {
        container.classList.toggle("is-dim", Boolean(value));
      },
      focusText() {
        if (textInput) textInput.focus();
      },
      cardEl: card,
    };
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.schemaForm = Object.freeze({ create, layout, MODE_ICON });
})();
