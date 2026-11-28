/* Colab GPU Manager — 生成 result viewer (pure UI; classic script, namespace window.ColabUI.genViewer).
 * UI standard: design/ui-v5-b-composer.html (icon buttons, styled tooltips, floating layers) — the viewer is the
 * full-window look at a record's output the user asked for ("生成的结果需要支持放大").
 * An image opens fitted to the window: the wheel (or a trackpad pinch) and a two-finger pinch zoom around the pointer,
 * a drag pans, and 适合 / 1:1 (one image pixel per screen pixel) / 放大 / 缩小 buttons and the keys + − 0 1 do the
 * same; the zoom and the image's real size are shown. ← / → (and the side arrows) step through the records the caller
 * gave; Esc closes. A video opens at full size with its own controls. Download and new tab are there too.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { icon, iconButton, spinner } = window.ColabUI.genIcons;
  const { showLayer, hideLayer } = window.ColabUI.genNotify;

  const STEP = 1.25; // one zoom step: a button, a key, or one wheel notch (deltaY 100)
  const MAX = 8; // at most 8 screen pixels per image pixel
  const PAD = 24; // room kept around a fitted image

  /**
   * layer: an empty .g-layer box. Returns {open({items, index}), close(), isOpen()}.
   * item: {id, url, kind ("image" | "video"), title (e.g. "#a7c2b1 · 文生图 · 18:10")}.
   */
  function createViewer(layer) {
    let items = [];
    let index = 0;
    let opener = null;
    // the image's natural size, the zoom (screen px per image px), its offset in the stage, and the fitted zoom
    const v = { w: 0, h: 0, s: 1, x: 0, y: 0, fit: 1, ready: false };
    const pointers = new Map();
    let gesture = null; // {kind: "pan", x, y, vx, vy} | {kind: "pinch", d, s, mx, my, vx, vy}

    const title = h("b", { class: "g-vw-title" });
    const count = h("span", { class: "g-vw-count g-num" });
    const zoomText = h("span", { class: "g-vw-zoom g-num", "aria-live": "polite" });
    const zoomOut = iconButton({ icon: "zoomOut", tip: "缩小 · −", pos: "bottom", onClick: () => zoomBy(1 / STEP) });
    const zoomIn = iconButton({ icon: "zoomIn", tip: "放大 · +", pos: "bottom", onClick: () => zoomBy(STEP) });
    const fitBtn = iconButton({ icon: "minimize", tip: "适合窗口 · 0", pos: "bottom", onClick: () => fit() });
    const realBtn = iconButton({ icon: h("span", { class: "g-vw-1x", text: "1:1" }), tip: "1:1 · 一个图像像素对一个屏幕像素 · 1", label: "1:1 原始像素", pos: "bottom", onClick: () => zoomTo(1) });
    const links = h("span", { class: "g-vw-links" });
    const close = iconButton({ icon: "x", tip: "关闭 · Esc", pos: "bottom", onClick: () => api.close() });
    const sep = () => h("span", { class: "g-tsep", "aria-hidden": "true" });
    const zoomTools = h("span", { class: "g-vw-tools", role: "toolbar", "aria-label": "缩放" }, zoomOut, zoomText, zoomIn, sep(), fitBtn, realBtn);
    const stage = h("div", { class: "g-vw-stage" });
    const prev = iconButton({ icon: "chevronLeft", tip: "上一条 · ←", pos: "right", cls: "g-vw-nav is-prev", onClick: () => step(-1) });
    const next = iconButton({ icon: "chevronRight", tip: "下一条 · →", pos: "left", cls: "g-vw-nav is-next", onClick: () => step(1) });
    const size = h("span", { class: "g-num" });
    const keys = h("span", { class: "g-vw-keys" }, "滚轮 / 双指缩放 · 拖动平移 · ", h("kbd", { text: "0" }), " 适合 ", h("kbd", { text: "1" }), " 1:1 ", h("kbd", { text: "←" }), h("kbd", { text: "→" }), " 切换 ", h("kbd", { text: "Esc" }), " 关闭");
    const box = h("div", { class: "g-vw", role: "dialog", "aria-modal": "true", "aria-label": "查看结果", tabindex: "-1" },
      h("div", { class: "g-vw-top" }, h("div", { class: "g-vw-head" }, title, count), zoomTools, h("span", { class: "g-vw-tools" }, links, sep(), close)),
      h("div", { class: "g-vw-body" }, stage, prev, next),
      h("div", { class: "g-vw-foot" }, size, keys)
    );
    layer.replaceChildren(box);

    const stageSize = () => [stage.clientWidth, stage.clientHeight];

    /** Keeps the image inside the stage: centred along an axis it is smaller than, else no gap at either edge. */
    function clamp() {
      const [W, H] = stageSize();
      const iw = v.w * v.s;
      const ih = v.h * v.s;
      v.x = iw <= W ? (W - iw) / 2 : Math.min(0, Math.max(W - iw, v.x));
      v.y = ih <= H ? (H - ih) / 2 : Math.min(0, Math.max(H - ih, v.y));
    }

    function apply() {
      const img = stage.querySelector(".g-vw-img");
      if (!img || !v.ready) return;
      clamp();
      img.style.transform = `translate(${v.x}px, ${v.y}px) scale(${v.s})`;
      zoomText.textContent = `${Math.round(v.s * 100)}%`;
      const atFit = Math.abs(v.s - v.fit) < 1e-3;
      fitBtn.setAttribute("aria-pressed", String(atFit));
      realBtn.setAttribute("aria-pressed", String(Math.abs(v.s - 1) < 1e-3));
      stage.classList.toggle("is-movable", v.w * v.s > stage.clientWidth + 0.5 || v.h * v.s > stage.clientHeight + 0.5);
    }

    const minScale = () => Math.min(v.fit, 1) / 2;

    /** Zooms to `s`, keeping the image point under (px, py) — stage coordinates, the stage's centre by default — in place. */
    function zoomTo(s, px, py) {
      if (!v.ready) return;
      const [W, H] = stageSize();
      const cx = px == null ? W / 2 : px;
      const cy = py == null ? H / 2 : py;
      const s2 = Math.min(Math.max(s, minScale()), Math.max(MAX, v.fit));
      v.x = cx - ((cx - v.x) * s2) / v.s;
      v.y = cy - ((cy - v.y) * s2) / v.s;
      v.s = s2;
      apply();
    }
    const zoomBy = (k, px, py) => zoomTo(v.s * k, px, py);

    function fit() {
      if (!v.ready) return;
      const [W, H] = stageSize();
      v.fit = Math.min((W - PAD * 2) / v.w, (H - PAD * 2) / v.h);
      v.s = v.fit;
      apply();
    }

    function show() {
      const it = items[index];
      v.ready = false;
      pointers.clear();
      gesture = null;
      title.textContent = it.title;
      count.textContent = items.length > 1 ? `${index + 1} / ${items.length}` : "";
      prev.hidden = index <= 0;
      next.hidden = index >= items.length - 1;
      links.replaceChildren(
        iconButton({ icon: "download", tip: "下载原图", pos: "bottom", href: it.url, attrs: { download: "" } }),
        iconButton({ icon: "ext", tip: "新标签打开", pos: "bottom", href: it.url })
      );
      const image = it.kind === "image";
      for (const b of [zoomOut, zoomIn, fitBtn, realBtn]) {
        if (image) b.removeAttribute("aria-disabled");
        else b.setAttribute("aria-disabled", "true");
      }
      zoomText.textContent = image ? "" : "—";
      size.textContent = "";
      stage.classList.remove("is-movable");
      if (!image) {
        stage.replaceChildren(h("video", { class: "g-vw-video", src: it.url, controls: true, preload: "metadata", playsinline: true }));
        return;
      }
      const loading = h("span", { class: "g-vw-wait" }, spinner(), "正在载入原图…");
      const img = h("img", { class: "g-vw-img", alt: it.title, draggable: "false" });
      img.addEventListener("load", () => {
        if (items[index] !== it) return;
        loading.remove();
        v.w = img.naturalWidth;
        v.h = img.naturalHeight;
        v.ready = true;
        size.textContent = `原图 ${v.w}×${v.h}`;
        fit();
      });
      img.addEventListener("error", () => {
        if (items[index] !== it) return;
        loading.replaceChildren(icon("alert"), "读取原图失败：记录或它的输出文件可能已删除");
      });
      img.src = it.url;
      stage.replaceChildren(img, loading);
    }

    function step(d) {
      const i = index + d;
      if (i < 0 || i >= items.length) return;
      index = i;
      show();
    }

    const local = (e) => {
      const r = stage.getBoundingClientRect();
      return [e.clientX - r.left, e.clientY - r.top];
    };

    stage.addEventListener("wheel", (e) => {
      e.preventDefault();
      const [px, py] = local(e);
      zoomBy(Math.pow(STEP, -e.deltaY / 100), px, py);
    }, { passive: false });

    stage.addEventListener("pointerdown", (e) => {
      if (!v.ready) return;
      stage.setPointerCapture(e.pointerId);
      pointers.set(e.pointerId, local(e));
      const pts = [...pointers.values()];
      if (pts.length === 1) gesture = { kind: "pan", x: pts[0][0], y: pts[0][1], vx: v.x, vy: v.y };
      else if (pts.length === 2) {
        const [a, b] = pts;
        gesture = { kind: "pinch", d: Math.hypot(a[0] - b[0], a[1] - b[1]) || 1, s: v.s, mx: (a[0] + b[0]) / 2, my: (a[1] + b[1]) / 2, vx: v.x, vy: v.y };
      }
      stage.classList.toggle("is-panning", gesture && gesture.kind === "pan");
    });
    stage.addEventListener("pointermove", (e) => {
      if (!pointers.has(e.pointerId) || !gesture) return;
      pointers.set(e.pointerId, local(e));
      const pts = [...pointers.values()];
      if (gesture.kind === "pan") {
        v.x = gesture.vx + pts[0][0] - gesture.x;
        v.y = gesture.vy + pts[0][1] - gesture.y;
        apply();
      } else if (pts.length === 2) {
        const [a, b] = pts;
        const k = Math.hypot(a[0] - b[0], a[1] - b[1]) / gesture.d;
        v.x = gesture.vx;
        v.y = gesture.vy;
        v.s = gesture.s;
        zoomTo(gesture.s * k, gesture.mx, gesture.my);
      }
    });
    const lift = (e) => {
      pointers.delete(e.pointerId);
      gesture = null;
      stage.classList.remove("is-panning");
    };
    stage.addEventListener("pointerup", lift);
    stage.addEventListener("pointercancel", lift);

    box.addEventListener("keydown", (e) => {
      const k = e.key;
      if (k === "Escape") api.close();
      else if (k === "ArrowLeft" || k === "ArrowRight") step(k === "ArrowLeft" ? -1 : 1);
      else if (k === "+" || k === "=") zoomBy(STEP);
      else if (k === "-" || k === "_") zoomBy(1 / STEP);
      else if (k === "0") fit();
      else if (k === "1") zoomTo(1);
      else return;
      e.preventDefault();
      e.stopPropagation();
    });

    // a fitted image follows the window; a zoomed one keeps its zoom and stays inside
    new ResizeObserver(() => {
      if (!v.ready || layer.hidden) return;
      if (Math.abs(v.s - v.fit) < 1e-3) fit();
      else {
        const [W, H] = stageSize();
        v.fit = Math.min((W - PAD * 2) / v.w, (H - PAD * 2) / v.h);
        apply();
      }
    }).observe(stage);

    const api = {
      open(d) {
        items = d.items;
        index = d.index;
        opener = document.activeElement;
        showLayer(layer);
        show();
        box.focus({ preventScroll: true });
      },
      close() {
        if (layer.hidden) return;
        hideLayer(layer);
        stage.replaceChildren(); // a video stops playing
        v.ready = false;
        if (opener && opener.isConnected) opener.focus({ preventScroll: true });
      },
      isOpen: () => !layer.hidden,
    };
    return api;
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genViewer = Object.freeze({ createViewer });
})();
