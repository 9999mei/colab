/* Colab GPU Manager — 生成 本机 ComfyUI settings sheet (pure UI; classic script, namespace
 * window.ColabUI.genSettings). UI standard: design/ui-v5-b-composer.html (本机设置, right floating sheet).
 * Connection (enable switch with the caller's note on what it does, address, 测试连接 with its result line, the
 * project's local runtime with 启动 / 关闭 / 释放显存, the GPU's 显存 with a meter) and the weight mapping per model: required rows
 * first, optional rows dashed and marked 可选 with what leaving them empty switches off. The address input is built
 * once so typing is never interrupted; the weight list is redrawn from the caller's draft.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { icon, iconButton, tag, spinner } = window.ColabUI.genIcons;
  const { showLayer, hideLayer } = window.ColabUI.genNotify;

  /**
   * layer: an empty .g-layer box. cb: {onEnabled(bool), onUrl(text), onTest(), onModel(id), onWeight(role, file | null),
   * onStart(), onStop(), onFree(), onSave(), onClose()}. Returns {open(), close(), render(d), isOpen()}.
   */
  function createSettings(layer, cb) {
    const close = iconButton({ icon: "x", tip: "关闭", pos: "left", onClick: () => cb.onClose() });
    const enabled = h("input", { type: "checkbox", role: "switch", "aria-label": "启用本机 ComfyUI" });
    enabled.addEventListener("change", () => cb.onEnabled(enabled.checked));
    const switchNote = h("span", { class: "g-sw-note" });
    const url = h("input", { class: "g-input g-mono", id: "g-st-url", spellcheck: "false", autocomplete: "off" });
    url.addEventListener("input", () => cb.onUrl(url.value));
    const TEST_TIP = "测试连接 · 读取本机 ComfyUI 的 GPU 和显存；不保存";
    const test = iconButton({ icon: "plugZap", tip: TEST_TIP, cls: "is-field", onClick: () => cb.onTest() });
    /** Runs draw() only when `data` differs from what `el` last showed. */
    const once = (el, data, draw) => {
      const key = JSON.stringify(data);
      if (el._key === key) return;
      el._key = key;
      draw();
    };
    const testLine = h("div", { class: "g-test-line", "aria-live": "polite" });
    const runState = h("span", { class: "g-run-state" });
    const runActs = h("div", { class: "g-run-acts" });
    const runNote = h("span", { class: "g-wt-hint", hidden: true });
    const runBtn = (ic, text, onClick, cls) => {
      const b = h("button", { type: "button", class: `g-btn is-sm ${cls || "is-soft"}` }, icon(ic), text);
      b.addEventListener("click", onClick);
      return b;
    };
    const vramNote = h("span");
    const vramValue = h("span", { class: "g-vram-val g-num" });
    const vramFill = h("span", { class: "g-meter-fill" });
    const vramMeter = h("div", { class: "g-meter", role: "meter", "aria-label": "显存占用", "aria-valuemin": "0" }, vramFill);
    const vramRow = h("div", { class: "g-row is-col g-vram-row", hidden: true },
      h("div", { class: "g-run-line" }, h("div", { class: "g-row-main" }, h("b", { text: "显存" }), vramNote), vramValue),
      vramMeter);
    /** The 显存 row with `v` ({value, note, used, total, share, high}), or hidden (null); its nodes stay across polls. */
    const paintVram = (v) => {
      vramRow.hidden = !v;
      if (!v) return;
      vramNote.textContent = v.note || "";
      vramValue.textContent = v.value;
      vramMeter.setAttribute("aria-valuemax", String(v.total));
      vramMeter.setAttribute("aria-valuenow", String(v.used));
      vramMeter.classList.toggle("is-high", v.high);
      vramFill.style.width = `${v.share * 100}%`;
    };
    const weights = h("section", { class: "g-st-sec" });
    const error = h("p", { class: "g-err", role: "alert", hidden: true });
    const save = h("button", { type: "button", class: "g-btn is-primary", text: "保存" });
    const cancel = h("button", { type: "button", class: "g-btn", text: "取消" });
    save.addEventListener("click", () => cb.onSave());
    cancel.addEventListener("click", () => cb.onClose());
    const scrim = h("div", { class: "g-scrim" });
    scrim.addEventListener("click", () => cb.onClose());

    layer.replaceChildren(
      scrim,
      h("aside", { class: "g-sheet", role: "dialog", "aria-modal": "true", "aria-labelledby": "g-st-title" },
        h("header", { class: "g-sheet-head" },
          h("div", null, h("h2", { id: "g-st-title", text: "本机 ComfyUI 设置" }), h("p", { text: "这台电脑上运行的 ComfyUI；保存后重新连接，并按权重对应检查本机能提供哪些模型" })),
          close
        ),
        h("div", { class: "g-sheet-body" },
          h("section", { class: "g-st-sec" },
            h("div", { class: "g-st-title" }, h("h3", { text: "连接" })),
            h("div", { class: "g-group" },
              h("div", { class: "g-row" }, h("div", { class: "g-row-main" }, h("b", { text: "启用本机 ComfyUI" }), h("span", { text: "管理器在这台电脑上直接连，不经过网关" }), switchNote), h("label", { class: "g-switch" }, enabled, h("span", { class: "g-switch-ui" }))),
              h("div", { class: "g-row is-col" }, h("label", { class: "g-fld-label", for: "g-st-url", text: "地址" }), h("div", { class: "g-addr-line" }, url, test), testLine),
              h("div", { class: "g-row is-col" },
                h("div", { class: "g-run-line" }, h("div", { class: "g-row-main" }, h("b", { text: "本机运行时" }), runState), runActs),
                runNote),
              vramRow
            )
          ),
          weights,
          error
        ),
        h("footer", { class: "g-sheet-foot" }, h("span", { class: "g-muted", text: "只保存在这台管理器上；云 GPU 实例不受影响" }), h("div", null, cancel, save))
      )
    );
    layer.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !layer.hidden) {
        e.stopPropagation();
        cb.onClose();
      }
    });

    function weightRow(r) {
      const sel = h("select", { class: ["g-select", r.missing ? "is-missing" : r.changed ? "is-changed" : ""].filter(Boolean).join(" "), "aria-label": `${r.label}用本机哪个文件`, dataset: { role: r.role } },
        h("option", { value: "", text: r.optional ? "— 不选 —" : "— 未选择（缺失）—", selected: r.value ? null : true }),
        r.options.map((f) => h("option", { value: f, text: f === r.expected ? `${f}（同名）` : f, selected: f === r.value ? true : null }))
      );
      sel.addEventListener("change", () => cb.onWeight(r.role, sel.value || null));
      return h("div", { class: ["g-wt", r.missing ? "is-missing" : "", r.optional ? "is-optional" : ""].filter(Boolean).join(" ") },
        h("div", { class: "g-wt-head" }, h("b", { text: r.label }), r.optional ? tag("可选", "", { sm: true, noDot: true }) : null, h("span", { class: "g-wt-status" }, tag(r.status.text, r.status.tone, { sm: true }))),
        h("div", { class: "g-wt-need" }, h("span", { text: "工作流需要" }), h("code", { text: r.expected }), h("span", { text: `· ${r.folder}/` })),
        h("div", { class: "g-select-wrap" }, sel, icon("chevron")),
        r.hint ? h("span", { class: "g-wt-hint", text: r.hint }) : null
      );
    }

    function drawWeights(d) {
      const focused = document.activeElement && weights.contains(document.activeElement) ? document.activeElement.dataset.role : null;
      if (!d.models.length) {
        weights.replaceChildren(h("div", { class: "g-st-title" }, h("h3", { text: "权重对应" })), h("p", { class: "g-st-desc", text: d.modelsEmpty }));
        return;
      }
      const m = d.model;
      const seg = h("div", { class: "g-seg is-full", role: "tablist", "aria-label": "模型" }, d.models.map((x) => {
        const b = h("button", { type: "button", class: x.active ? "g-seg-btn is-active" : "g-seg-btn", role: "tab", "aria-selected": String(x.active) }, x.name, h("span", { class: `g-seg-count g-num ${x.missing ? "is-bad" : "is-good"}`, text: x.missing ? `缺 ${x.missing}` : "必需齐" }));
        b.addEventListener("click", () => cb.onModel(x.id));
        return b;
      }));
      weights.replaceChildren(...[
        h("div", { class: "g-st-title" }, h("h3", { text: "权重对应" }), m.missing ? tag(`必需缺 ${m.missing} 项`, "danger", { sm: true }) : tag("必需都已对应", "ok", { sm: true })),
        h("p", { class: "g-st-desc", text: "每个角色：工作流需要的文件 → 在本机 ComfyUI 里用哪个文件。必需的缺了模型不可用；可选的缺了只关掉对应开关。" }),
        seg,
        m.note ? h("p", { class: "g-note-box" }, icon("info"), h("span", { text: m.note })) : null,
        m.required.length ? [h("div", { class: "g-wt-group", text: "必需" }), h("div", { class: "g-wt-list" }, m.required.map(weightRow))] : null,
        m.optional.length ? [h("div", { class: "g-wt-group" }, "可选 ", h("span", { class: "g-muted", text: m.optionalNote })), h("div", { class: "g-wt-list" }, m.optional.map(weightRow))] : null,
        h("p", { class: "g-st-desc", text: "下拉里是本机 ComfyUI 对应目录下实际有的文件。改选只替换发给本机的工作流里的文件名，不复制、不下载；精度不同（如 int8 代替 BF16）效果可能略有差别。" }),
      ].flat().filter(Boolean));
      if (focused) weights.querySelector(`select[data-role="${CSS.escape(focused)}"]`)?.focus();
    }

    return {
      open() {
        showLayer(layer);
        setTimeout(() => url.focus(), 30);
      },
      close: () => hideLayer(layer),
      isOpen: () => !layer.hidden,
      /**
       * d: {enabled, switchNote (what the switch does), url, test: {tone, text, word, busy} | null, current: {text, tone, live}, runtime: {state: {text, tone},
       * note (why the page cannot start / stop it), start, stop, free (which buttons), busy ("starting" | "stopping" | null)},
       * vram: {value, note, used, total, share, high} | null (no row),
       * models: [{id, name,
       * missing, active}], modelsEmpty, model: {missing, note, required: [row], optional: [row], optionalNote},
       * saving, error}. row: {role, label, optional, status: {text, tone}, expected, folder, value, options, hint,
       * missing, changed}
       */
      render(d) {
        enabled.checked = d.enabled;
        switchNote.textContent = d.switchNote;
        if (document.activeElement !== url) url.value = d.url;
        url.disabled = !d.enabled;
        const busy = Boolean(d.test && d.test.busy);
        // redrawn only when what they show changed: a poll must not close an open list or move the focus
        once(test, { busy, enabled: d.enabled }, () => {
          test.replaceChildren(busy ? spinner() : icon("plugZap"));
          if (!d.enabled || busy) test.setAttribute("aria-disabled", "true");
          else test.removeAttribute("aria-disabled");
          test.dataset.tip = !d.enabled ? "测试连接 · 先打开「启用本机 ComfyUI」" : busy ? "测试连接 · 正在测试，等它结束" : TEST_TIP;
        });
        once(testLine, { test: d.test, current: d.current }, () => testLine.replaceChildren(
          ...(d.test
            ? [tag(d.test.word, d.test.tone, { sm: true, live: busy }), h("span", { class: "g-test-text", text: d.test.text })]
            : [h("span", { class: "g-muted", text: "当前" }), tag(d.current.text, d.current.tone, { sm: true, live: d.current.live })])
        ));
        once(runActs, d.runtime, () => {
          const r = d.runtime;
          runState.replaceChildren(tag(r.state.text, r.state.tone, { sm: true, live: Boolean(r.busy) }));
          runActs.replaceChildren(
            ...[
              r.start ? runBtn("power", r.busy === "starting" ? "启动中…" : "启动", () => cb.onStart(), "is-primary") : null,
              r.stop ? runBtn("power", r.busy === "stopping" ? "关闭中…" : "关闭", () => cb.onStop()) : null,
              r.free ? runBtn("chip", "释放显存", () => cb.onFree()) : null,
            ].filter(Boolean)
          );
          runActs.querySelectorAll("button").forEach((b) => (b.disabled = Boolean(r.busy)));
          runNote.textContent = r.note || "";
          runNote.hidden = !r.note;
        });
        paintVram(d.vram);
        once(weights, { models: d.models, model: d.model, modelsEmpty: d.modelsEmpty }, () => drawWeights(d));
        error.hidden = !d.error;
        error.textContent = d.error || "";
        save.disabled = Boolean(d.saving);
        save.textContent = d.saving ? "保存中…" : "保存";
      },
    };
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genSettings = Object.freeze({ createSettings });
})();
