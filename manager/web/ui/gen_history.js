/* Colab GPU Manager — 生成 history: filters + card grid, record detail, and the recent rail (pure UI; classic
 * script, namespace window.ColabUI.genHistory). UI standard: design/ui-v5-b-composer.html (历史, 记录详情, 最近).
 * Every card, chip, number and text comes from the caller; the record actions are ColabUI.genResult pieces.
 * The grid and the rail are drawn into a box the caller keeps: a card or rail item whose look did not change is
 * kept as it is (its picture is not loaded again, its entry animation does not play again, its spinner keeps
 * turning), and a running job's percentage is written into the drawn card (patchCards / patchDetail) instead of
 * drawing it again. Callbacks are read from the box at the time of the event, so a kept node calls the latest ones.
 */
(() => {
  "use strict";

  const { h, place, reuse } = window.ColabDom;
  const { icon, spinner, tag } = window.ColabUI.genIcons;
  const { emptyState, recordActions, deleteButton, viewButton } = window.ColabUI.genResult;

  /** A running job's live text (its percentage) in a node drawn with the base text `base`. */
  const liveText = (base) => h("span", { text: base, dataset: { live: "", base } });

  function chip(c, onClick) {
    const b = h("button", { type: "button", class: c.on ? "g-fchip is-on" : "g-fchip", "aria-pressed": String(c.on), dataset: { key: c.key } }, c.label, h("span", { class: "g-num", text: String(c.count) }));
    b.addEventListener("click", onClick);
    return b;
  }

  function badge(b) {
    if (!b) return null;
    if (b.kind === "failed") return h("span", { class: "g-hc-badge is-danger" }, icon("alert"), b.text);
    if (b.kind === "running") return h("span", { class: "g-hc-badge is-info" }, spinner(), liveText(b.text));
    if (b.kind === "queued") return h("span", { class: "g-hc-badge is-info" }, icon("clock"), b.text);
    return h("span", { class: "g-hc-badge", text: b.text });
  }

  /** A card's selection and pick state, written into a drawn card. */
  function cardState(el, c) {
    el.classList.toggle("is-sel", c.selected);
    el.classList.toggle("is-picked", c.picked);
    el.setAttribute("aria-pressed", String(c.selected));
    el.querySelector(".g-hc-check input").checked = c.picked;
  }

  function card(c, host) {
    const img = !c.thumb
      ? h("span", { class: "g-hc-blank" }, icon(c.blankIcon || "image"))
      : c.video
      ? h("video", { src: c.thumb, muted: true, preload: "metadata", playsinline: true })
      : h("img", { src: c.thumb, alt: "", class: c.dim ? "is-dim" : null, loading: "lazy" });
    const box = h("input", { type: "checkbox", disabled: !c.pickable, "aria-label": `选择 ${c.no}` });
    box.addEventListener("change", () => host._cb.onPick(c.id, box.checked));
    box.addEventListener("click", (e) => e.stopPropagation());
    const del = c.del ? deleteButton(c.del, { pos: "bottom", size: "xs", cls: "g-hc-del" }, (id) => host._cb.onDelete(id)) : null;
    const el = h("div", { class: "g-hc", tabindex: "0", role: "button", "aria-label": c.label, dataset: { id: c.id } },
      h("span", { class: "g-hc-img" }, img, badge(c.badge)),
      h("label", { class: "g-hc-check", "data-tip": c.pickTip }, box, h("span", { class: "g-cbox" }, icon("check"))),
      del,
      h("span", { class: "g-hc-cap" },
        h("b", { class: "g-num", text: c.no, title: c.id }),
        c.time ? h("span", { class: "g-num", text: c.time }) : null,
        c.from ? h("span", { class: "g-hc-from", "data-tip": `源自 ${c.fromNo}` }, icon("from")) : null,
        h("span", { class: "g-hc-mode", text: c.mode || "" })
      )
    );
    el.addEventListener("click", (e) => {
      if (!e.target.closest(".g-hc-check, .g-hc-del")) host._cb.onSelect(c.id);
    });
    el.addEventListener("keydown", (e) => {
      if ((e.key === "Enter" || e.key === " ") && e.target === el) {
        e.preventDefault();
        host._cb.onSelect(c.id);
      }
    });
    return el;
  }

  /**
   * The history view (stage), drawn into `container` (kept by the caller between draws).
   * d: {modes: [chip], statuses: [chip], cards: [card], picking, empty: {icon, title, text}, live: {id: text}}
   * chip: {key, label, count, on}; card: {id, no (the shown number), fromNo, label, thumb, video (thumb is a video), dim, blankIcon,
   * badge: {kind, text (for "running": the text while no live text is given)}, time, mode, from, selected, picked, pickable, pickTip,
   * del: {id, no, delTip} | null (offers 删除 on hover)}. live: a running card's text (its percentage), see patchCards.
   * cb: {onMode(key), onStatus(key), onSelect(id), onPick(id, checked), onDelete(id)}
   */
  function render(container, d, cb) {
    container._cb = cb;
    let root = container.firstElementChild;
    if (!root || !root.classList.contains("g-hist")) {
      root = h("div", { class: "g-hist" }, h("div", { class: "g-hist-filters", role: "toolbar", "aria-label": "筛选" }), h("div", { class: "g-hgrid" }));
      container.replaceChildren(root);
    }
    const [filters, grid] = root.children;
    const fkey = JSON.stringify([d.modes, d.statuses]);
    if (filters._key !== fkey) {
      filters._key = fkey;
      const focused = document.activeElement && filters.contains(document.activeElement) ? document.activeElement.dataset.key : null;
      filters.replaceChildren(
        ...d.modes.map((c) => chip(c, () => container._cb.onMode(c.key))),
        h("span", { class: "g-fsep", "aria-hidden": "true" }),
        ...d.statuses.map((c) => chip(c, () => container._cb.onStatus(c.key)))
      );
      if (focused) filters.querySelector(`[data-key="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
    }
    grid.classList.toggle("is-picking", d.picking);
    if (!d.cards.length) {
      const ekey = JSON.stringify(d.empty);
      if (grid._empty !== ekey) {
        grid._empty = ekey;
        grid.replaceChildren(h("div", { class: "g-hgrid-empty" }, emptyState(d.empty)));
      }
      return;
    }
    grid._empty = null;
    const active = document.activeElement && grid.contains(document.activeElement) ? document.activeElement : null;
    const focusCard = active && active.closest(".g-hc") ? active.closest(".g-hc").dataset.id : null;
    const focusBox = Boolean(active && active.matches("input"));
    const old = new Map([...grid.querySelectorAll(":scope > .g-hc")].map((n) => [n.dataset.id, n]));
    place(grid, d.cards.map((c) => {
      const el = reuse(old.get(c.id), JSON.stringify({ ...c, selected: null, picked: null }), () => card(c, container));
      cardState(el, c);
      return el;
    }));
    patchCards(container, d.live);
    const refocus = focusCard && !grid.contains(document.activeElement) ? grid.querySelector(`.g-hc[data-id="${CSS.escape(focusCard)}"]`) : null;
    if (refocus) (focusBox ? refocus.querySelector("input") : refocus).focus({ preventScroll: true });
  }

  /** Writes each running card's live text (live: {id: text}; a card without one shows its base text). */
  function patchCards(container, live) {
    for (const el of container.querySelectorAll(".g-hc [data-live]")) {
      const text = live[el.closest(".g-hc").dataset.id] || el.dataset.base;
      if (el.textContent !== text) el.textContent = text;
    }
  }

  /** A record's output as a small picture: the image itself, else a blank tile with the media kind's icon. */
  function thumb(m) {
    if (m && m.kind === "image") return h("img", { src: m.url, alt: "" });
    return h("span", { class: "g-hc-blank" }, icon(m && m.kind === "video" ? "film" : "image"));
  }

  const TOKEN = /(<[A-Za-z][\w ]{0,23}>)/;

  /** A prompt with its <image1> / <Picture 1> references highlighted. */
  function promptText(text) {
    return text.split(TOKEN).map((part, i) => (i % 2 ? h("span", { class: "g-tok", text: part }) : part));
  }

  function zoomable(img, onOpen) {
    img.addEventListener("click", () => onOpen());
    return img;
  }

  /**
   * The record detail (side panel). d: null (nothing selected) | {id, no (the shown number), status: {text, tone, live},
   * mode: {text, icon} | null, time, preview: {url | null, video, onOpen() (a click on the picture), dim: url | null, over: {text, tone, spin} | null (with
   * spin, `text` is the base text of a running job; its percentage is written in by patchDetail)},
   * actions: Node, error, prompt: {label, text} | null, kv: [[key, value]], media: [{label, items: [{url, label, tip,
   * first}]}], mask: {label, url} | null, note, loadError}
   */
  function detail(d) {
    if (!d) return h("div", { class: "g-dt-empty" }, icon("history"), h("b", { text: "选择一条记录" }), h("span", { text: "查看参数和操作" }));
    const kv = h("dl", { class: "g-dt-kv" }, d.kv.flatMap(([k, v]) => [h("dt", { text: k }), h("dd", null, v)]));
    const p = d.preview;
    const preview = h("div", { class: "g-dt-preview" },
      p.url && p.video ? h("video", { src: p.url, controls: true, preload: "metadata", playsinline: true }) : null,
      p.url && !p.video ? zoomable(h("img", { src: p.url, alt: `${d.no} 的结果`, class: "is-zoomable", title: "点击放大查看" }), p.onOpen) : null,
      !p.url && p.dim ? h("img", { class: "is-dim", src: p.dim, alt: "" }) : null,
      p.over ? h("span", { class: p.over.tone === "danger" ? "g-dt-over is-danger" : "g-dt-over" }, p.over.spin ? spinner() : icon(p.over.tone === "danger" ? "alert" : "image"), p.over.spin ? liveText(p.over.text) : p.over.text) : null
    );
    return h("div", { class: "g-dt" },
      h("div", { class: "g-dt-head" }, h("b", { class: "g-num", text: d.no, title: d.id }), tag(d.status.text, d.status.tone, { live: d.status.live }), d.mode ? tag(d.mode.text, "", { noDot: true, icon: d.mode.icon }) : null, h("span", { class: "g-dt-time g-num", text: d.time || "" })),
      preview,
      d.actions,
      d.error ? h("p", { class: "g-err", text: d.error }) : null,
      d.loadError ? h("p", { class: "g-err", text: d.loadError }) : null,
      d.loading ? h("p", { class: "g-dt-note" }, spinner(), h("span", { text: "正在读取这条记录的参数…" })) : null,
      d.prompt ? h("div", null, h("div", { class: "g-dt-label", text: d.prompt.label }), h("p", { class: "g-dt-prompt" }, d.prompt.text ? promptText(d.prompt.text) : h("span", { class: "g-muted", text: "（空）" }))) : null,
      d.kv.length ? kv : null,
      (d.media || []).map((m) => h("div", null,
        h("div", { class: "g-dt-label" }, m.label, " ", h("span", { class: "g-num", text: String(m.items.length) })),
        h("div", { class: "g-dt-thumbs" }, m.items.map((it) => h("span", { class: it.first ? "g-dt-thumb is-first" : "g-dt-thumb", "data-tip": it.tip, tabindex: "0" }, it.url ? h("img", { src: it.url, alt: it.label, loading: "lazy" }) : icon("file"), h("span", { class: "g-mini-no", text: it.label }))))
      )),
      d.mask ? h("div", null, h("div", { class: "g-dt-label", text: d.mask.label }), h("img", { class: "g-dt-mask", src: d.mask.url, alt: d.mask.label })) : null,
      d.note ? h("p", { class: "g-dt-note" }, icon("info"), h("span", { text: d.note })) : null
    );
  }

  /** Writes a running record's live text (its percentage) into the detail drawn in `container` (null: its base text). */
  function patchDetail(container, text) {
    for (const el of container.querySelectorAll(".g-dt-over [data-live]")) {
      const want = text || el.dataset.base;
      if (el.textContent !== want) el.textContent = want;
    }
  }

  function railItem(it, host) {
    const pic = it.video ? h("video", { src: it.thumb, muted: true, preload: "metadata", playsinline: true }) : h("img", { src: it.thumb, alt: "", loading: "lazy" });
    const view = h("button", { type: "button", class: "g-rc-view", "aria-label": it.label, "data-tip": it.tip, "data-tip-pos": "left" }, pic);
    view.addEventListener("click", () => host._cb.onOpen(it.id));
    const onAction = (act, id) => host._cb.onAction(act, id);
    return h("div", { class: "g-rc", dataset: { id: it.id } },
      h("div", { class: "g-rc-pic" }, view,
        viewButton(it.rec, { pos: "left", size: "xs", cls: "g-rc-zoom" }, (id) => onAction("view", id)),
        deleteButton(it.rec, { pos: "left", size: "xs", cls: "g-rc-del" }, (id) => onAction("delete", id))),
      h("span", { class: "g-rc-time g-num", text: it.time }),
      recordActions(it.rec, { pos: "left", size: "xs", compact: true }, { onAction })
    );
  }

  /** The 「N 个进行中」 tile: built once, its count written in (its spinner keeps turning). */
  function runTile(host, running) {
    let run = host._run;
    if (!run) {
      const count = h("span", { class: "g-num" });
      run = host._run = h("button", { type: "button", class: "g-rc-run", "data-tip-pos": "left" }, spinner(), count);
      run.addEventListener("click", () => host._cb.onRunning());
    }
    run.dataset.tip = `进行中 ${running} 个 · 查看进度`;
    run.setAttribute("aria-label", `进行中 ${running} 个，查看进度`);
    run.lastElementChild.textContent = `${running} 个进行中`;
    return run;
  }

  /**
   * The recent rail, drawn into `container` (kept by the caller between draws).
   * d: {items: [{id, thumb, video (thumb is a video), time, tip, label, selected, rec (ColabUI.genResult.recordActions' record:
   * the hover actions, 放大查看 and 删除)}], running, total, info, empty, error}. cb: {onOpen(id), onRunning(), onAll(), onAction(act, id)}
   */
  function recent(container, d, cb) {
    container._cb = cb;
    let root = container.firstElementChild;
    if (!root || !root.classList.contains("g-rr")) {
      const info = h("span", { class: "g-ibtn is-xs", tabindex: "0", "data-tip-pos": "left" }, icon("info"));
      const all = h("button", { type: "button", class: "g-rr-all", "data-tip-pos": "left" }, icon("grid"), "全部 ", h("b", { class: "g-num" }));
      all.addEventListener("click", () => container._cb.onAll());
      root = h("div", { class: "g-rr" }, h("div", { class: "g-rr-head" }, h("span", { text: "最近" }), info), h("div", { class: "g-rr-list" }), all);
      container.replaceChildren(root);
    }
    const [head, list, all] = root.children;
    const info = head.lastElementChild;
    info.setAttribute("aria-label", d.info);
    info.dataset.tip = d.info;
    all.setAttribute("aria-label", `全部历史（${d.total}）`);
    all.dataset.tip = `全部历史 · ${d.total} 条记录`;
    all.lastElementChild.textContent = String(d.total);

    const old = new Map([...list.querySelectorAll(":scope > .g-rc")].map((n) => [n.dataset.id, n]));
    const items = d.items.map((it) => {
      const el = reuse(old.get(it.id), JSON.stringify({ ...it, selected: null }), () => railItem(it, container));
      el.classList.toggle("is-sel", it.selected);
      return el;
    });
    const empty = items.length ? null : reuse(list.querySelector(":scope > .g-rr-empty"), d.empty, () => h("div", { class: "g-rr-empty" }, icon("image"), h("span", { text: d.empty })));
    const error = d.error ? reuse(list.querySelector(":scope > .g-err"), d.error, () => h("p", { class: "g-err", text: d.error })) : null;
    place(list, [d.running ? runTile(container, d.running) : null, ...items, empty, error].filter(Boolean));
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genHistory = Object.freeze({ render, patchCards, detail, patchDetail, recent, thumb });
})();
