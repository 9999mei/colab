/* Colab GPU Manager — 生成 parameter form (pure UI; classic script, namespace window.ColabUI.schemaForm).
 * UI standard: design/ui-v3-b-workbench.html (参数 panel). The form is drawn only from the schema's ParamView list
 * (mapping §4.0): no parameter is known here by name, no default or limit is written here. Values start from each
 * ParamView.default; getValues() returns every parameter. Media uploads are done by the caller (onAddFiles), which
 * reports each file back through addMedia / updateMedia; a media value is the list of uploaded `name`s in order.
 * Label tables come from the caller: labels.mediaKind ({image, video, audio} → noun).
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;

  const ACCEPT = { image: "image/*", video: "video/*", audio: "audio/*" };
  const CHOICE_MAX = 5; // enum with up to this many options renders as choice buttons, more as a dropdown
  let formSeq = 0;

  function rangeText(p) {
    const parts = [];
    if (p.min != null && p.max != null) parts.push(`${p.min}–${p.max}`);
    else if (p.min != null) parts.push(`≥ ${p.min}`);
    else if (p.max != null) parts.push(`≤ ${p.max}`);
    if (p.step != null) parts.push(`步长 ${p.step}`);
    return parts.length ? `（${parts.join("，")}）` : "";
  }

  /**
   * Builds the 参数 panel inside `container` and returns its controller.
   * init: {schema: {workflow, entry_class, params: [ParamView]}, disabledReason: str | null, labels: {mediaKind}}
   * cb:   {onAddFiles(paramName, File[]), onRemoveMedia(paramName, key), onSubmit(), onChange()}
   */
  function create(container, init, cb) {
    const fid = `sf-${++formSeq}`;
    const params = init.schema.params;
    const media = new Map(params.filter((p) => p.type === "media").map((p) => [p.name, []]));
    const fieldEls = new Map(); // name → {p, read(), setDisabled(bool), mediaBox?}
    let disabledReason = init.disabledReason || null;
    let busy = false;
    let blocked = null; // text: 生成 disabled while the form itself stays editable (e.g. uploads not finished)

    function wrap(p, wide, ...kids) {
      return h("div", { class: wide ? "gen-field is-wide" : "gen-field" }, ...kids, p.type !== "bool" && p.tooltip ? h("p", { class: "note", text: p.tooltip }) : null);
    }

    function stringField(p) {
      const id = `${fid}-${p.name}`;
      const input = p.multiline
        ? h("textarea", { class: "textarea-prose", id, rows: "3", value: p.default == null ? "" : String(p.default) })
        : h("input", { class: "input", id, type: "text", value: p.default == null ? "" : String(p.default) });
      fieldEls.set(p.name, { p, read: () => input.value, setDisabled: (d) => { input.disabled = d; } });
      return wrap(p, p.multiline, h("label", { class: "flabel", for: id, text: p.label }), input);
    }

    function numberField(p) {
      const id = `${fid}-${p.name}`;
      const input = h("input", { class: "input num", id, type: "number", value: p.default == null ? "" : String(p.default), min: p.min, max: p.max, step: p.step != null ? p.step : p.type === "int" ? 1 : "any" });
      fieldEls.set(p.name, { p, read: () => (input.value === "" ? null : Number(input.value)), setDisabled: (d) => { input.disabled = d; } });
      const range = rangeText(p);
      return wrap(p, false, h("label", { class: "flabel", for: id }, p.label, range ? " " : null, range ? h("span", { class: "muted", text: range }) : null), input);
    }

    function boolField(p) {
      const input = h("input", { type: "checkbox", checked: Boolean(p.default) });
      const label = h("label", { class: "check-inline" }, input, ` ${p.label}`);
      fieldEls.set(p.name, { p, read: () => input.checked, setDisabled: (d) => { input.disabled = d; label.classList.toggle("is-disabled", d); } });
      return wrap(p, false, label, p.tooltip ? h("span", { class: "check-sub", text: p.tooltip }) : null);
    }

    function enumField(p) {
      const opts = p.options || [];
      const defaultIdx = opts.findIndex((o) => JSON.stringify(o.value) === JSON.stringify(p.default));
      if (opts.length <= CHOICE_MAX) {
        const name = `${fid}-${p.name}`;
        const labels = opts.map((o, i) => h("label", { class: "choice" }, h("input", { type: "radio", name, value: String(i), checked: i === defaultIdx }), ` ${o.label}`));
        fieldEls.set(p.name, {
          p,
          read: () => {
            const r = labels.map((l) => l.querySelector("input")).find((i) => i.checked);
            return r ? opts[Number(r.value)].value : null;
          },
          setDisabled: (d) => labels.forEach((l) => { l.querySelector("input").disabled = d; l.classList.toggle("is-disabled", d); }),
        });
        return wrap(p, true, h("div", { class: "flabel", text: p.label }), h("div", { class: "choices" }, labels));
      }
      const id = `${fid}-${p.name}`;
      const select = h("select", { class: "select", id }, defaultIdx < 0 ? h("option", { value: "", text: "—" }) : null, opts.map((o, i) => h("option", { value: String(i), text: o.label, selected: i === defaultIdx ? true : null })));
      fieldEls.set(p.name, { p, read: () => (select.value === "" ? null : opts[Number(select.value)].value), setDisabled: (d) => { select.disabled = d; } });
      return wrap(p, false, h("label", { class: "flabel", for: id, text: p.label }), select);
    }

    function mediaField(p) {
      const box = h("div", { class: "media-slots" });
      const head = h("div", { class: "flabel" });
      const overflowNote = h("p", { class: "hint", hidden: true });
      fieldEls.set(p.name, { p, read: () => media.get(p.name).filter((it) => it.state === "done").map((it) => it.name), setDisabled: () => drawMedia(p), mediaBox: box });
      const el = wrap(p, true, head, box, overflowNote);
      el.dataset.media = p.name;
      drawMedia(p);
      return el;
    }

    function drawMedia(p) {
      const entry = fieldEls.get(p.name);
      const box = entry.mediaBox;
      const head = box.previousSibling;
      const items = media.get(p.name);
      const disabled = Boolean(disabledReason) || busy;
      head.replaceChildren(p.label, " ", h("span", { class: "muted num", text: `${items.length} / ${p.media.max}` }));
      const noun = init.labels.mediaKind[p.media.kind] || p.media.kind;
      const removeBtn = (it, cls) => h("button", { type: "button", class: cls, dataset: { remove: it.key }, "aria-label": `移除 ${it.fileName}`, disabled, text: "×" });
      const tiles = items.map((it) => {
        if (it.state === "failed") return h("span", { class: "media-chip" }, h("span", { class: "status-err", text: `${it.fileName}：${it.error}` }), removeBtn(it, "btn btn-ghost btn-sm"));
        if (p.media.kind === "image" && it.previewUrl) {
          return h("div", { class: "media-thumb" }, h("img", { src: it.previewUrl, alt: it.fileName }), removeBtn(it, "thumb-x"), h("span", { class: "media-name", text: it.state === "uploading" ? "上传中…" : it.fileName }));
        }
        return h("span", { class: "media-chip" }, it.fileName, it.state === "uploading" ? h("span", { class: "muted", text: "上传中…" }) : null, removeBtn(it, "btn btn-ghost btn-sm"));
      });
      const add =
        items.length < p.media.max
          ? h(
              "label",
              { class: `media-add${p.media.kind === "image" ? "" : " is-chip"}${disabled ? " is-disabled" : ""}` },
              h("input", { type: "file", accept: ACCEPT[p.media.kind] || null, multiple: p.media.max > 1 ? true : null, hidden: true, disabled, dataset: { add: p.name } }),
              `+ 添加${noun}`
            )
          : null;
      box.replaceChildren(...tiles, ...(add ? [add] : []));
    }

    const sections = params.filter((p) => !p.advanced);
    const advanced = params.filter((p) => p.advanced);
    const build = (p) => (p.type === "string" ? stringField(p) : p.type === "int" || p.type === "float" ? numberField(p) : p.type === "bool" ? boolField(p) : p.type === "enum" ? enumField(p) : p.type === "media" ? mediaField(p) : null);
    const basicGrid = h("div", { class: "gen-grid" }, sections.map(build));
    const advBox = advanced.length ? h("details", { class: "add gen-adv" }, h("summary", { text: `高级参数（${advanced.length} 项）` }), h("div", { class: "gen-grid" }, advanced.map(build))) : null;

    const reasonsBox = h("div", { class: "notice-stack", hidden: true });
    const submitBtn = h("button", { type: "button", class: "btn btn-primary", text: "生成" });
    const submitNote = h("span", { class: "note" });
    const submitRow = h("div", { class: "gen-submit" }, submitBtn, submitNote);
    let idleNote = "结果显示在右侧";

    const panel = h(
      "div",
      { class: "panel" },
      h("div", { class: "panel-head" }, h("h2", { text: "参数" }), h("span", { class: "muted" }, h("code", { text: init.schema.workflow }), " · 入口 ", h("code", { text: init.schema.entry_class }))),
      h("div", { class: "panel-pad" }, basicGrid, advBox, reasonsBox, submitRow)
    );
    container.replaceChildren(panel);

    function applyState() {
      const off = Boolean(disabledReason) || busy;
      for (const entry of fieldEls.values()) entry.setDisabled(off);
      submitBtn.disabled = off || Boolean(blocked);
      submitBtn.textContent = busy ? "提交中…" : "生成";
      submitNote.textContent = disabledReason || (busy ? "" : blocked || idleNote);
    }
    applyState();

    panel.addEventListener("change", (ev) => {
      const t = ev.target;
      if (t.dataset && t.dataset.add) {
        const p = fieldEls.get(t.dataset.add).p;
        const room = p.media.max - media.get(p.name).length;
        const files = Array.from(t.files || []);
        const note = t.closest("[data-media]").querySelector(".hint");
        note.hidden = files.length <= room;
        note.textContent = files.length > room ? `最多 ${p.media.max} 个，多选的 ${files.length - room} 个没有添加` : "";
        t.value = "";
        if (files.length && room > 0) cb.onAddFiles(p.name, files.slice(0, room));
        return;
      }
      cb.onChange();
    });
    panel.addEventListener("input", (ev) => {
      if (!(ev.target.dataset && ev.target.dataset.add)) cb.onChange();
    });
    panel.addEventListener("click", (ev) => {
      const rm = ev.target.closest("[data-remove]");
      if (rm) {
        const field = rm.closest("[data-media]").dataset.media;
        const key = rm.dataset.remove;
        media.set(field, media.get(field).filter((it) => it.key !== key));
        drawMedia(fieldEls.get(field).p);
        cb.onRemoveMedia(field, key);
        cb.onChange();
        return;
      }
      if (ev.target === submitBtn) cb.onSubmit();
    });

    return {
      /** Every parameter by name, as the entry node expects it (media = uploaded names in order). */
      getValues() {
        const out = {};
        for (const [name, entry] of fieldEls) out[name] = entry.read();
        return out;
      },
      /** item: {key, fileName, previewUrl | null, state: "uploading" | "done" | "failed", name | null, error | null} */
      addMedia(paramName, item) {
        media.get(paramName).push({ ...item });
        drawMedia(fieldEls.get(paramName).p);
      },
      updateMedia(paramName, key, patch) {
        const it = media.get(paramName).find((x) => x.key === key);
        if (!it) return;
        Object.assign(it, patch);
        drawMedia(fieldEls.get(paramName).p);
      },
      /** reason: str (form disabled, shown next to 生成) or null */
      setDisabled(reason) {
        disabledReason = reason || null;
        applyState();
      },
      setBusy(value) {
        busy = Boolean(value);
        applyState();
      },
      /** text: 生成 stays disabled with this note (inputs remain editable); null lifts it. */
      setSubmitBlocked(text) {
        blocked = text || null;
        applyState();
      },
      /** Note next to 生成 while the form is usable. */
      setIdleNote(text) {
        idleNote = text;
        applyState();
      },
      /** reasons: [str] from a rejected submit (details.reasons), or [] to clear. */
      setReasons(reasons) {
        reasonsBox.replaceChildren(...(reasons || []).map((r) => h("p", { class: "fail-line", text: r })));
        reasonsBox.hidden = !(reasons && reasons.length);
      },
    };
  }

  /** A 参数 panel holding only a message: schema loading, schema refused (not offered), or an error. */
  function renderMessage(container, text, isError) {
    container.replaceChildren(
      h("div", { class: "panel" }, h("div", { class: "panel-head" }, h("h2", { text: "参数" })), h("div", { class: "panel-pad" }, h("p", { class: isError ? "fail-line" : "note", text })))
    );
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.schemaForm = Object.freeze({ create, renderMessage });
})();
