/* Colab GPU Manager — 生成 floating layers: styled tooltips and the popover (pure UI; classic script, namespace
 * window.ColabUI.genFloat). UI standard: design/ui-v5-b-composer.html (提示气泡, 小浮层).
 * Tooltips: any element with data-tip ("标题 · 说明") gets one on hover (after a short delay) and on keyboard focus;
 * data-tip-pos picks the side (top by default). Disabled controls use aria-disabled, so they still show theirs.
 * Popover: one floating box; the caller hands it a content node (kept by the caller, so inputs inside keep their
 * state) and the anchor it belongs to. A click outside both closes it and reports onClose.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;

  /** Places `box` next to the rect `r`, flipping top/bottom when it would leave the viewport. */
  function place(box, r, pos, gap = 8) {
    const w = box.offsetWidth;
    const ht = box.offsetHeight;
    const vw = innerWidth;
    const vh = innerHeight;
    let p = pos;
    if (p === "top" && r.top - gap - ht < 8) p = "bottom";
    if (p === "bottom" && r.bottom + gap + ht > vh - 8) p = "top";
    if (p === "up-start" && r.top - gap - ht < 8) p = "down-start";
    let x;
    let y;
    if (p === "right") [x, y] = [r.right + gap, r.top + r.height / 2 - ht / 2];
    else if (p === "left") [x, y] = [r.left - gap - w, r.top + r.height / 2 - ht / 2];
    else if (p === "bottom") [x, y] = [r.left + r.width / 2 - w / 2, r.bottom + gap];
    else if (p === "up-start") [x, y] = [r.left - 6, r.top - gap - ht];
    else if (p === "down-start") [x, y] = [r.left - 6, r.bottom + gap];
    else [x, y] = [r.left + r.width / 2 - w / 2, r.top - gap - ht];
    box.style.left = `${Math.round(Math.max(8, Math.min(vw - w - 8, x)))}px`;
    box.style.top = `${Math.round(Math.max(8, Math.min(vh - ht - 8, y)))}px`;
    box.dataset.pos = p;
  }

  /** "标题 · 说明" → bold head + muted rest. */
  function tipContent(text) {
    const k = text.indexOf(" · ");
    if (k < 0) return [h("b", { text })];
    return [h("b", { text: text.slice(0, k) }), h("span", { class: "g-tip-sub", text: ` · ${text.slice(k + 3)}` })];
  }

  /** Wires tooltips for every [data-tip] element in the document; tipEl: the .g-tip box. */
  function mountTips(tipEl) {
    let tipFor = null;
    let timer = 0;
    let warm = 0;
    let muted = null; // the element just clicked: no tooltip until the pointer leaves it

    function show(el) {
      if (!el.isConnected || !el.dataset.tip || el.offsetParent === null) return;
      tipFor = el;
      tipEl.replaceChildren(...tipContent(el.dataset.tip));
      tipEl.hidden = false;
      tipEl.classList.remove("is-in");
      place(tipEl, el.getBoundingClientRect(), el.dataset.tipPos || "top");
      requestAnimationFrame(() => {
        if (tipFor === el) tipEl.classList.add("is-in");
      });
    }
    function hide() {
      clearTimeout(timer);
      if (tipFor) warm = Date.now() + 500;
      tipFor = null;
      tipEl.classList.remove("is-in");
      tipEl.hidden = true;
    }
    const tipTarget = (node) => (node && node.closest ? node.closest("[data-tip]") : null);

    document.addEventListener("mouseover", (e) => {
      const el = tipTarget(e.target);
      if (el === tipFor) return;
      if (muted && el !== muted) muted = null;
      if (tipFor) hide();
      else clearTimeout(timer);
      if (!el || el === muted) return;
      timer = setTimeout(() => show(el), Date.now() < warm ? 0 : 360);
    });
    document.addEventListener("mouseout", (e) => {
      if (!e.relatedTarget) hide();
    });
    document.addEventListener("focusin", (e) => {
      const el = tipTarget(e.target);
      if (el && e.target.matches(":focus-visible")) {
        hide();
        show(el);
      }
    });
    document.addEventListener("focusout", hide);
    document.addEventListener(
      "pointerdown",
      (e) => {
        muted = tipTarget(e.target);
        hide();
      },
      true
    );
    document.addEventListener("dragstart", hide);
    window.addEventListener("scroll", hide, true);
    window.addEventListener("resize", hide);
    return { hide };
  }

  /**
   * The popover. el: the .g-pop box. cb: {onClose()} (a click outside the box and its anchor, or Esc).
   * Returns {open(kind, anchor, content, {place, origin}), refresh(content?), close(), kind}.
   */
  function createPopover(el, cb) {
    let kind = null;
    let anchor = null;
    let where = "up-start";

    function position() {
      if (!anchor || !anchor.isConnected) return;
      place(el, anchor.getBoundingClientRect(), where, 10);
    }
    function setExpanded(value) {
      if (anchor) anchor.setAttribute("aria-expanded", String(value));
    }
    function close(report) {
      if (!kind) return;
      setExpanded(false);
      kind = null;
      anchor = null;
      el.classList.remove("is-in");
      el.hidden = true;
      if (report) cb.onClose();
    }
    function open(nextKind, nextAnchor, content, o = {}) {
      const fresh = el.hidden || kind !== nextKind;
      setExpanded(false);
      kind = nextKind;
      anchor = nextAnchor;
      where = o.place || "up-start";
      el.dataset.kind = nextKind;
      el.style.setProperty("--origin", o.origin || "bottom left");
      if (el.firstChild !== content || el.childNodes.length !== 1) el.replaceChildren(content);
      el.hidden = false;
      setExpanded(true);
      position();
      if (fresh) {
        el.classList.remove("is-in");
        requestAnimationFrame(() => el.classList.add("is-in"));
      }
    }

    document.addEventListener(
      "pointerdown",
      (e) => {
        if (!kind) return;
        if (el.contains(e.target) || (anchor && anchor.contains(e.target))) return;
        close(true);
      },
      true
    );
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && kind) {
        e.stopPropagation();
        close(true);
      }
    }, true);
    window.addEventListener("resize", position);

    return {
      open,
      /** Swaps the content of the open popover (e.g. after a poll) and keeps it in place. */
      refresh(content) {
        if (!kind) return;
        if (content && el.firstChild !== content) el.replaceChildren(content);
        position();
      },
      /** Re-attaches the open popover to a new anchor element (its old one was redrawn). */
      reanchor(nextAnchor) {
        if (!kind || !nextAnchor) return;
        anchor = nextAnchor;
        setExpanded(true);
        position();
      },
      close: () => close(false),
      get kind() {
        return kind;
      },
    };
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genFloat = Object.freeze({ place, mountTips, createPopover });
})();
