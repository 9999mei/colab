/* Colab GPU Manager — 生成 stage pieces (pure UI; classic script, namespace window.ColabUI.genResult).
 * UI standard: design/ui-v5-b-composer.html (舞台：图1 · 遮罩 / 结果 / 对比 / 历史, 进度卡, 不可用卡片).
 * Builders that return nodes for the caller to place: the view tabs, a record's action bar (the same icons in the
 * result head, the history detail and the recent rail), the mask paint bar, the progress card (patched in place so
 * its spinner keeps turning), the failure card, the result media, the before / after slider, empty and unavailable
 * states, and the line under the stage. Every text, number and state comes from the caller.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { icon, iconButton, spinner } = window.ColabUI.genIcons;

  /**
   * View tabs. tabs: [{key, icon, label, tip, disabled, live, count}], current: key. cb: {onView(key)}
   */
  function viewTabs(tabs, current, cb) {
    return h("div", { class: "g-vtabs", role: "tablist", "aria-label": "画布" }, tabs.map((t) => {
      const on = t.key === current;
      const b = h("button", { type: "button", class: on ? "g-vtab is-active" : "g-vtab", role: "tab", "aria-selected": String(on), "aria-label": t.label, "data-tip": t.tip ? `${t.label} · ${t.tip}` : t.label, "data-tip-pos": "bottom", "aria-disabled": t.disabled ? "true" : null, dataset: { view: t.key } },
        icon(t.icon),
        h("span", { class: "g-vtab-label", text: t.label }),
        t.live ? h("i", { class: "g-vtab-live", "aria-hidden": "true" }) : null,
        t.count != null ? h("span", { class: "g-vtab-count g-num", text: String(t.count) }) : null
      );
      b.addEventListener("click", () => {
        if (!t.disabled) cb.onView(t.key);
      });
      return b;
    }));
  }

  /**
   * A record's 删除 button (the result head, the history detail, a history card and a recent item).
   * r: {id, no, delTip (what deleting removes)}. o: {pos, size, cls}. onDelete(id).
   */
  function deleteButton(r, o, onDelete) {
    return iconButton({ icon: "trash", tip: `删除记录 · ${r.delTip}`, label: `删除记录 ${r.no}`, tone: "danger", pos: o.pos, size: o.size, cls: o.cls, dataset: { act: "delete", id: r.id }, onClick: () => onDelete(r.id) });
  }

  /** A record's 放大查看 button (the full action bar, and a recent item's corner). r: {id, viewable (a finished picture
   *  or video)}. o: {pos, size, cls}. */
  function viewButton(r, o, onView) {
    return iconButton({ icon: "maximize", tip: r.viewable ? "放大查看 · 滚轮缩放、拖动平移，← → 切换记录" : "放大查看 · 没有可查看的结果", label: "放大查看", pos: o.pos, size: o.size, cls: o.cls, disabled: !r.viewable, dataset: { act: "view", id: r.id }, onClick: () => onView(r.id) });
  }

  /**
   * A record's actions. r: {id, no (the shown number), ready (the composer exists to take a record), active, queued, done, url (output), size ("W×H"), reuse: {allowed, reason} | null,
   * output: bool (an output usable as an image exists), viewable (放大查看 can show it), delTip (what 删除 removes)}. o: {pos, size ("xs" for the recent rail), compact (the rail's three)}.
   * cb: {onAction(act, id)} with act in rerun | continue | reuse | addref | view | cancel | delete.
   */
  function recordActions(r, o, cb) {
    const pos = o.pos || "bottom";
    const a = (act, ic, tip, extra = {}) => iconButton({ icon: ic, tip, pos, size: o.size, dataset: { act, id: r.id }, ...extra, onClick: () => cb.onAction(act, r.id) });
    if (r.active) {
      return h("div", { class: "g-actbar", role: "toolbar", "aria-label": `${r.no} 的操作` },
        a("cancel", "stop", r.queued ? "取消排队 · 从队列里移除，不留记录" : "取消任务 · 正在执行的会中断，留下一条「已取消」记录", { tone: "danger" }));
    }
    const notReady = r.ready ? null : "参数表读取完成后可用";
    const reuseOff = notReady || (r.reuse && !r.reuse.allowed ? r.reuse.reason : null);
    const outOff = notReady || (r.output ? null : r.done ? "这条记录没有可用的输出图" : "只有完成的记录可以");
    const rerun = a("rerun", "refresh", reuseOff ? `再来一次 · ${reuseOff}` : "再来一次 · 同样参数、新的随机种子，立刻提交", { disabled: Boolean(reuseOff) });
    const cont = a("continue", "squarePen", outOff ? `以此图继续编辑 · ${outOff}` : "以此图继续编辑 · 结果设为图1，可画遮罩局部重绘", { disabled: Boolean(outOff) });
    const reuse = a("reuse", "copy", reuseOff ? `复用参数 · ${reuseOff}` : "复用参数 · 填回创作栏，改好后再生成", { disabled: Boolean(reuseOff) });
    if (o.compact) return h("span", { class: "g-rc-acts", role: "group", "aria-label": `${r.no} 的操作` }, rerun, cont, reuse);
    const addref = a("addref", "imagePlus", outOff ? `加入参考图 · ${outOff}` : "加入参考图 · 加到参考图末尾", { disabled: Boolean(outOff) });
    const links = r.url
      ? [
          iconButton({ icon: "download", tip: `下载${r.size ? ` · 原图 ${r.size}` : ""}`, pos, href: r.url, attrs: { download: "" } }),
          iconButton({ icon: "ext", tip: "新标签打开", pos, href: r.url }),
        ]
      : [iconButton({ icon: "download", tip: "下载 · 没有结果", pos, disabled: true }), iconButton({ icon: "ext", tip: "新标签打开 · 没有结果", pos, disabled: true })];
    const sep = () => h("span", { class: "g-tsep", "aria-hidden": "true" });
    return h("div", { class: "g-actbar", role: "toolbar", "aria-label": `${r.no} 的操作` },
      rerun, cont, reuse, addref, sep(), viewButton(r, { pos, size: o.size }, (id) => cb.onAction("view", id)), links, sep(),
      deleteButton(r, { pos, size: o.size }, (id) => cb.onAction("delete", id)));
  }

  /**
   * The mask paint bar (built once per painting session; update() changes it in place so a dragged slider survives).
   * cb: {onTool(t), onSize(px), onUndo(), onClear(), onInvert(), onEye(), onCancel(), onOk()}
   */
  function paintBar(cb) {
    const brush = iconButton({ icon: "brush", tip: "画笔 · B", pos: "bottom", pressed: true, onClick: () => cb.onTool("brush") });
    const eraser = iconButton({ icon: "eraser", tip: "橡皮擦 · E", pos: "bottom", pressed: false, onClick: () => cb.onTool("eraser") });
    const dot = h("span", { class: "g-size-dot", "aria-hidden": "true" });
    const range = h("input", { type: "range", min: "8", step: "4", "aria-label": "笔刷大小" });
    const out = h("output", { class: "g-num" });
    range.addEventListener("input", () => cb.onSize(Number(range.value)));
    const undo = iconButton({ icon: "undo", tip: "撤销 · Ctrl+Z", pos: "bottom", onClick: () => cb.onUndo() });
    const eye = iconButton({ icon: "eye", tip: "隐藏遮罩叠加", pos: "bottom", pressed: false, onClick: () => cb.onEye() });
    const sep = () => h("span", { class: "g-tsep", "aria-hidden": "true" });
    const cancel = h("button", { type: "button", class: "g-btn is-sm" }, icon("x"), "取消");
    const ok = h("button", { type: "button", class: "g-btn is-sm is-primary" }, icon("check"), "确定");
    cancel.addEventListener("click", () => cb.onCancel());
    ok.addEventListener("click", () => cb.onOk());
    const el = h("div", { class: "g-paint-head" },
      h("div", { class: "g-paint-title" }, icon("brush"), "绘制遮罩", h("span", { class: "g-muted", text: "图1" })),
      h("div", { class: "g-paint-bar", role: "toolbar", "aria-label": "遮罩工具" },
        brush, eraser, sep(),
        h("label", { class: "g-size", "data-tip": "笔刷大小 · [ 缩小，] 放大", "data-tip-pos": "bottom" }, dot, range, out),
        sep(), undo,
        iconButton({ icon: "trash", tip: "清空遮罩", pos: "bottom", onClick: () => cb.onClear() }),
        iconButton({ icon: "contrast", tip: "反选", pos: "bottom", onClick: () => cb.onInvert() }),
        eye
      ),
      h("div", { class: "g-paint-done" }, cancel, ok)
    );
    return {
      el,
      /** s: {tool, size, max, dot (px), canUndo, maskShown} */
      update(s) {
        brush.setAttribute("aria-pressed", String(s.tool === "brush"));
        eraser.setAttribute("aria-pressed", String(s.tool === "eraser"));
        range.max = String(s.max);
        if (document.activeElement !== range) range.value = String(s.size);
        range.style.setProperty("--v", `${Math.round(((s.size - 8) / Math.max(1, s.max - 8)) * 100)}%`);
        out.textContent = `${s.size} px`;
        dot.style.setProperty("--d", `${s.dot}px`);
        if (s.canUndo) undo.removeAttribute("aria-disabled");
        else undo.setAttribute("aria-disabled", "true");
        eye.setAttribute("aria-pressed", String(!s.maskShown));
        eye.dataset.tip = s.maskShown ? "隐藏遮罩叠加" : "显示遮罩叠加";
        eye.replaceChildren(icon(s.maskShown ? "eye" : "eyeOff"));
      },
    };
  }

  /** An empty state. o: {icon, title, text, tone} */
  function emptyState(o) {
    return h("div", { class: o.tone ? `g-empty is-${o.tone}` : "g-empty" }, h("span", { class: "g-empty-ic" }, icon(o.icon)), h("strong", { text: o.title }), h("span", null, o.text));
  }

  /** The 图1 drop zone shown while there is no image 1. o: {title, onPick()} */
  function dropZone(o) {
    const pick = h("button", { type: "button", class: "g-link", text: "选择图片" });
    pick.addEventListener("click", () => o.onPick());
    return h("div", { class: "g-empty is-drop" },
      h("span", { class: "g-empty-ic" }, icon("imagePlus")),
      h("strong", { text: o.title }),
      h("span", null, "把图片拖到这里，或 ", pick, "，也可以 ", h("kbd", { text: "Ctrl" }), " + ", h("kbd", { text: "V" }), " 粘贴")
    );
  }

  /** Image 1 still uploading, patched in place as it goes (its picture is not loaded again). o: {thumb, w, h, pct};
   *  returns {el, patch(o)} (the thumb stays the one it was built with). */
  function uploading(o) {
    const box = h("div", { class: o.thumb ? "g-upl-box" : "g-upl-box g-skel" }, o.thumb ? h("img", { src: o.thumb, alt: "" }) : null);
    const pct = h("b", { class: "g-num" });
    const el = h("div", { class: "g-upl" }, box, h("div", { class: "g-upl-cap" }, pct, h("span", { text: "上传完成后在这里显示，可以直接在图上画遮罩" })));
    function patch(x) {
      box.style.aspectRatio = `${x.w || 4} / ${x.h || 3}`;
      pct.textContent = `图1 上传中 ${x.pct || 0}%`;
    }
    patch(o);
    return { el, patch };
  }

  function stepList(stages) {
    return h("ol", { class: "g-steps" }, stages.map((s) => h("li", { class: `g-st is-${s.state}` },
      h("span", { class: "g-st-dot", "aria-hidden": "true" }, s.state === "done" ? icon("check") : s.state === "failed" ? icon("x") : null),
      h("span", { class: "g-st-label" }, s.label, s.state === "done" ? h("span", { class: "g-sr-only", text: "（完成）" }) : null),
      h("span", { class: "g-st-prog g-num", text: s.prog || "", hidden: !s.prog })
    )));
  }

  /** Draws `stages` into `box`: the list is drawn again only when a stage's state changes; a step count is written
   *  into the drawn list, so the current stage's pulsing dot keeps its rhythm from step to step. */
  function drawSteps(box, stages) {
    const key = JSON.stringify(stages && stages.map((s) => [s.label, s.state]));
    if (box._key !== key) {
      box._key = key;
      box.replaceChildren(stages ? stepList(stages) : "");
    }
    if (!stages) return;
    box.querySelectorAll(".g-st-prog").forEach((el, i) => {
      el.textContent = stages[i].prog || "";
      el.hidden = !stages[i].prog;
    });
  }

  const CANCEL_TIP = { queued: "取消排队", running: "取消任务 · 正在执行的会中断，留下一条「已取消」记录" };

  /**
   * The progress card of a queued / running job: built once per job and patched in place (queued → running too),
   * so its spinner, bar and step dots keep moving instead of being drawn again.
   * d: {id, queued, title, sub, pct, meta, stages: [{label, state, prog}] | null, note}. cb: {onCancel(id)}
   */
  function progressCard(d, cb) {
    const cancel = iconButton({ icon: "stop", tip: CANCEL_TIP.running, tone: "danger", onClick: () => cb.onCancel(d.id) });
    const title = h("b");
    const sub = h("span", { class: "g-muted g-num" });
    const ic = h("span");
    const bar = h("i");
    const meta = h("span");
    const pct = h("b");
    const barRow = h("div", { class: "g-prog-bar" }, bar);
    const metaRow = h("div", { class: "g-prog-meta g-num" }, meta, pct);
    const steps = h("div");
    const note = h("p", { class: "g-prog-note" });
    const el = h("div", { class: "g-prog", role: "status", dataset: { id: d.id } },
      h("div", { class: "g-prog-head" }, ic, h("div", { class: "g-prog-title" }, title, sub), cancel), barRow, metaRow, steps, note);
    function patch(x) {
      const status = x.queued ? "queued" : "running";
      if (el.dataset.status !== status) {
        el.dataset.status = status;
        ic.className = x.queued ? "g-prog-ic is-wait" : "g-prog-ic";
        ic.replaceChildren(x.queued ? icon("clock") : spinner());
        cancel.dataset.tip = CANCEL_TIP[status];
        cancel.setAttribute("aria-label", CANCEL_TIP[status].split(" · ")[0]);
      }
      title.textContent = x.title;
      sub.textContent = x.sub;
      barRow.hidden = x.pct == null;
      metaRow.hidden = x.pct == null && !x.meta;
      bar.style.width = `${x.pct || 0}%`;
      meta.textContent = x.meta || "";
      pct.textContent = x.pct == null ? "" : `${x.pct}%`;
      drawSteps(steps, x.stages);
      note.textContent = x.note || "";
      note.hidden = !x.note;
    }
    patch(d);
    return { el, patch };
  }

  /** A failed / cancelled job. d: {title, sub, stages | null, error, note} */
  function failCard(d) {
    return h("div", { class: "g-prog", role: "alert" },
      h("div", { class: "g-prog-head" }, h("span", { class: "g-prog-ic is-danger" }, icon("alert")), h("div", { class: "g-prog-title" }, h("b", { text: d.title }), h("span", { class: "g-muted g-num", text: d.sub }))),
      d.stages ? stepList(d.stages) : null,
      d.error ? h("p", { class: "g-err", text: d.error }) : null,
      d.note ? h("p", { class: "g-prog-note", text: d.note }) : null
    );
  }

  /** The output of a finished job: image (a click calls onOpen, the viewer), video with controls, audio, or a link.
   *  m: {url, kind, alt, onOpen} */
  function media(m) {
    if (m.kind === "image") {
      const img = h("img", { class: "g-res-img is-zoomable", src: m.url, alt: m.alt, title: "点击放大查看" });
      img.addEventListener("click", () => m.onOpen());
      return img;
    }
    if (m.kind === "video") return h("video", { class: "g-res-img", src: m.url, controls: true, preload: "metadata", playsinline: true });
    if (m.kind === "audio") return h("audio", { src: m.url, controls: true, preload: "metadata" });
    return h("a", { class: "g-link", href: m.url, target: "_blank", rel: "noopener noreferrer" }, icon("download"), "下载输出文件");
  }

  /**
   * Before / after slider. d: {before, after, w, h}; returns {el, fit(hostEl)}. Drag the line, or ← / → when focused.
   */
  function compare(d) {
    let pos = 50;
    const el = h("div", { class: "g-vs", style: `--pos:${pos}%`, role: "slider", tabindex: "0", "aria-label": "对比原图和结果", "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(pos) },
      h("img", { src: d.before, alt: "原图（图1）" }),
      h("img", { class: "g-vs-after", src: d.after, alt: "结果" }),
      h("span", { class: "g-vs-line" }),
      h("span", { class: "g-vs-knob", "aria-hidden": "true" }, icon("lr")),
      h("span", { class: "g-vs-tag is-l", text: "原图 · 图1" }),
      h("span", { class: "g-vs-tag is-r", text: "结果" })
    );
    const set = (v) => {
      pos = Math.max(0, Math.min(100, v));
      el.style.setProperty("--pos", `${pos}%`);
      el.setAttribute("aria-valuenow", String(Math.round(pos)));
    };
    const fromEvent = (ev) => {
      const r = el.getBoundingClientRect();
      set(((ev.clientX - r.left) / r.width) * 100);
    };
    el.addEventListener("pointerdown", (ev) => {
      el.setPointerCapture(ev.pointerId);
      fromEvent(ev);
    });
    el.addEventListener("pointermove", (ev) => {
      if (el.hasPointerCapture(ev.pointerId)) fromEvent(ev);
    });
    el.addEventListener("keydown", (ev) => {
      if (ev.key !== "ArrowLeft" && ev.key !== "ArrowRight") return;
      ev.preventDefault();
      set(pos + (ev.key === "ArrowRight" ? 5 : -5));
    });
    return {
      el,
      fit(host) {
        const cs = getComputedStyle(host);
        const aw = host.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
        const ah = host.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
        const k = Math.min(aw / d.w, ah / d.h);
        el.style.width = `${Math.floor(d.w * k)}px`;
        el.style.height = `${Math.floor(d.h * k)}px`;
      },
    };
  }

  /**
   * The model is not offered here: a large card on the stage, or a bar in the composer's place.
   * d: {tone, title, text, acts: [{text, icon, soft, onClick}]}; bar: true for the composer bar.
   */
  function unavailable(d, bar) {
    const ic = h("span", { class: "g-na-ic" }, d.tone === "info" ? spinner() : icon(d.tone === "danger" ? "plug" : d.tone === "muted" ? "chip" : "alert"));
    const acts = d.acts.length
      ? h("div", { class: "g-na-acts" }, d.acts.map((a) => {
          const b = h("button", { type: "button", class: ["g-btn", a.soft ? "is-soft" : "", bar ? "is-sm" : ""].filter(Boolean).join(" ") }, icon(a.icon), a.text);
          b.addEventListener("click", a.onClick);
          return b;
        }))
      : null;
    if (bar) return h("div", { class: "g-cmp" }, h("div", { class: `g-na-bar is-${d.tone}`, role: "status" }, ic, h("div", { class: "g-na-text" }, h("b", { text: d.title }), h("span", { text: d.text })), acts));
    return h("div", { class: `g-na is-${d.tone}`, role: "status" }, ic, h("h2", { text: d.title }), h("p", { text: d.text }), acts);
  }

  /** The line under the stage. d: {left: [Node | str], right: [Node | str]} */
  function foot(d) {
    const l = d.left && d.left.length ? h("span", { class: "g-foot-l" }, d.left) : null;
    const r = d.right && d.right.length ? h("span", { class: "g-foot-r" }, d.right) : null;
    return [l, l && r ? h("i", { class: "g-foot-sep", "aria-hidden": "true" }) : null, r].filter(Boolean);
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genResult = Object.freeze({ viewTabs, recordActions, deleteButton, viewButton, paintBar, emptyState, dropZone, uploading, progressCard, failCard, media, compare, unavailable, foot });
})();
