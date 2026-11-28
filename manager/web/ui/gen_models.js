/* Colab GPU Manager — 生成 top bar: connection pill and model menu (pure UI; classic script, namespace
 * window.ColabUI.genModels). UI standard: design/ui-v5-b-composer.html (顶部连接胶囊, 模型下拉).
 * The pill holds the 本机 | 云 GPU switch, the connection status (with its reason on hover, 重试 when the local
 * ComfyUI is unreachable, the power switch of the project's local runtime, and the GPU's 显存 chip), and the model button; on the right, 打开 ComfyUI (disabled with its reason when it
 * cannot be opened) and 本机设置. Every text and state comes from the caller.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { icon, iconButton, tag, spinner } = window.ColabUI.genIcons;

  const CONNS = [
    ["local", "monitor", "本机", "本机 ComfyUI · 这台电脑上运行的 ComfyUI"],
    ["cloud", "cloud", "云 GPU", "云 GPU · 已部署的 Colab 实例"],
  ];

  /**
   * Draws the top bar into `container` (skipped when nothing changed, so focus and the popover anchor survive polls).
   * data: {conn, status: {text, tone, live, tip, addr, mono (an address, not a name), queue, retry, power: {on (it runs: the
   *        switch stops it), busy, tip} | null}, vram: {chip, tip, high} | null (no chip), model: {name, served, tag: {text,
   *        tone}} | null, loading (model tag still unknown), comfy: {href} | {reason}}
   * cb: {onConn(conn), onModelMenu(anchorEl), onRetry(), onPower(), onSettings()}
   * Returns the model button (the model menu's anchor) or null.
   */
  function renderTop(container, data, cb) {
    const { vram, ...drawn } = data; // the 显存 figures change with most polls: painted in place, never a redraw
    const key = JSON.stringify(drawn);
    if (container._key !== key) {
      container._key = key;
      draw(container, drawn, cb);
    }
    paintVram(container.querySelector(".g-vram"), vram);
    return container.querySelector(".g-model-btn");
  }

  /** Shows the 显存 chip with `v`, or hides it (null). */
  function paintVram(chip, v) {
    chip.hidden = !v;
    if (!v) return;
    if (chip.textContent !== v.chip) chip.textContent = v.chip;
    chip.dataset.tip = v.tip;
    chip.classList.toggle("is-high", v.high);
  }

  function draw(container, data, cb) {
    const seg = h("div", { class: "g-seg", role: "tablist", "aria-label": "连接方式" }, CONNS.map(([k, ic, label, tip]) => {
      const b = h("button", { type: "button", class: data.conn === k ? "g-seg-btn is-active" : "g-seg-btn", role: "tab", "aria-selected": String(data.conn === k), "data-tip": tip, "data-tip-pos": "bottom" }, icon(ic), label);
      b.addEventListener("click", () => cb.onConn(k));
      return b;
    }));
    const st = data.status;
    const statusTag = tag(st.text, st.tone, { live: st.live, attrs: st.tip ? { tabindex: "0", "data-tip": st.tip, "data-tip-pos": "bottom" } : {} });
    const retry = st.retry ? iconButton({ icon: "rotate", tip: "重试连接 · 立即测试本机 ComfyUI 的地址", size: "sm", pos: "bottom", onClick: () => cb.onRetry() }) : null;
    const pw = st.power;
    const power = pw
      ? iconButton({ icon: pw.busy ? spinner() : icon("power"), tip: pw.tip, size: "sm", pos: "bottom", cls: pw.on ? "g-power is-on" : "g-power", disabled: pw.busy, attrs: { "data-power": pw.on ? "on" : "off" }, onClick: () => cb.onPower() })
      : null;
    const vramChip = h("span", { class: "g-vram g-num", tabindex: "0", "data-tip-pos": "bottom", hidden: true });
    const status = h("span", { class: "g-conn-status" }, statusTag, power, st.addr ? h(st.mono ? "code" : "span", { class: "g-addr", text: st.addr }) : null, st.queue ? h("span", { class: "g-queue g-num", text: st.queue }) : null, vramChip, retry);

    let modelBtn = null;
    if (data.model) {
      const m = data.model;
      // the tooltip names the model in full: the pill may cut its name short
      const mtag = data.loading ? h("span", { class: "g-skel g-skel-tag", "aria-label": "正在读取" }) : tag(m.tag.text, m.tag.tone, { sm: true });
      modelBtn = h("button", { type: "button", class: "g-model-btn", "aria-haspopup": "listbox", "aria-expanded": "false", "aria-label": `模型：${m.name}`, "data-tip": `切换模型 · ${m.name}（${m.served}）`, "data-tip-pos": "bottom" },
        h("span", { class: "g-model-name", text: m.name }), mtag, icon("chevron"));
      modelBtn.addEventListener("click", () => cb.onModelMenu(modelBtn));
    }
    const pill = h("div", { class: "g-conn-pill" }, seg, status, modelBtn ? h("span", { class: "g-vsep", "aria-hidden": "true" }) : null, modelBtn);

    const comfy = data.comfy.href
      ? iconButton({ icon: "ext", tip: `打开 ComfyUI · ${data.comfy.href}`, pos: "bottom", href: data.comfy.href, attrs: { "data-comfy": "" } })
      : iconButton({ icon: "ext", tip: `打开 ComfyUI · ${data.comfy.reason}`, pos: "bottom", disabled: true, attrs: { "data-comfy": "" } });
    const settings = iconButton({ icon: "settings", tip: "本机 ComfyUI 设置", pos: "bottom", onClick: () => cb.onSettings() });

    container.replaceChildren(
      h("div", { class: "g-top-l" }, h("h1", { text: "生成" })),
      h("div", { class: "g-top-c" }, pill),
      h("div", { class: "g-top-r" }, comfy, settings)
    );
  }

  /**
   * The model menu (popover content).
   * data: {head, headNote, rows: [{key, name, served, sub, tag: {text, tone, live}, queue, why, selected, offered}], note}
   * cb: {onPick(key)}
   */
  function modelMenu(data, cb) {
    const rows = data.rows.map((r) => {
      const b = h("button", { type: "button", class: ["g-mrow", r.selected ? "is-sel" : "", r.offered ? "" : "is-off"].filter(Boolean).join(" "), role: "option", "aria-selected": String(r.selected), dataset: { model: r.key } },
        h("span", null, h("b", { text: r.name }), h("code", { text: r.served }), r.sub ? h("span", { class: "g-mrow-sub", text: r.sub }) : null, r.why ? h("span", { class: "g-mrow-why", text: r.why }) : null),
        h("span", { class: "g-mrow-side" }, tag(r.tag.text, r.tag.tone, { sm: true, live: r.tag.live }), r.queue ? h("span", { class: "g-num", text: r.queue }) : null, r.selected ? icon("check") : null)
      );
      b.addEventListener("click", () => cb.onPick(r.key));
      return b;
    });
    return h("div", null,
      h("div", { class: "g-pop-head" }, h("b", { text: data.head }), data.headNote ? h("span", { class: "g-muted", text: data.headNote }) : null),
      rows.length ? h("div", { class: "g-mlist", role: "listbox", "aria-label": "模型" }, rows) : h("p", { class: "g-pop-text", text: data.empty }),
      data.note ? h("p", { class: "g-pop-note", text: data.note }) : null
    );
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genModels = Object.freeze({ renderTop, modelMenu });
})();
