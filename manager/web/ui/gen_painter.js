/* Colab GPU Manager — 生成 mask painter engine (pure UI; classic script, namespace window.ColabUI.genPainter).
 * UI standard: design/ui-v5-b-composer.html (遮罩画笔, the same engine as v4). Image 1 is drawn at its own size
 * and centred in the host; the mask is an alpha canvas of that same size tinted with the accent colour. Strokes are
 * kept as an operation list (undo = replay); pointer events take mouse / touch / pen (pen pressure scales the
 * brush); a ring cursor shows the brush at its on-screen size. A mask already stored with a record can be the
 * starting layer (white = repaint). The export is the mask file format itself: black, white where painted.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;

  function mkCanvas(w, ht) {
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(w));
    c.height = Math.max(1, Math.round(ht));
    return c;
  }

  function seg(ctx, a, b, tool, tint) {
    ctx.globalCompositeOperation = tool === "eraser" ? "destination-out" : "source-over";
    ctx.strokeStyle = tint;
    ctx.fillStyle = tint;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    if (a === b) {
      ctx.beginPath();
      ctx.arc(a[0], a[1], a[2] / 2, 0, Math.PI * 2);
      ctx.fill();
      return;
    }
    ctx.lineWidth = b[2];
    ctx.beginPath();
    ctx.moveTo(a[0], a[1]);
    ctx.lineTo(b[0], b[1]);
    ctx.stroke();
  }

  function invert(ctx, tint) {
    const { width: W, height: H } = ctx.canvas;
    const tmp = mkCanvas(W, H);
    const t = tmp.getContext("2d");
    t.fillStyle = tint;
    t.fillRect(0, 0, W, H);
    t.globalCompositeOperation = "destination-out";
    t.drawImage(ctx.canvas, 0, 0);
    ctx.globalCompositeOperation = "source-over";
    ctx.clearRect(0, 0, W, H);
    ctx.drawImage(tmp, 0, 0);
  }

  function drawOp(ctx, op, tint) {
    if (op.t === "clear") {
      ctx.globalCompositeOperation = "source-over";
      ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
      return;
    }
    if (op.t === "invert") {
      invert(ctx, tint);
      return;
    }
    const p = op.pts;
    seg(ctx, p[0], p[0], op.tool, tint);
    for (let i = 1; i < p.length; i++) seg(ctx, p[i - 1], p[i], op.tool, tint);
    ctx.globalCompositeOperation = "source-over";
  }

  /** A stored mask image (white = repaint) as a tinted alpha layer of size w × h. */
  function layerFromMask(img, w, ht, tint) {
    const c = mkCanvas(w, ht);
    const x = c.getContext("2d");
    x.drawImage(img, 0, 0, c.width, c.height);
    const data = x.getImageData(0, 0, c.width, c.height);
    const probe = mkCanvas(1, 1).getContext("2d");
    probe.fillStyle = tint;
    probe.fillRect(0, 0, 1, 1);
    const [r, g, b] = probe.getImageData(0, 0, 1, 1).data;
    const d = data.data;
    for (let i = 0; i < d.length; i += 4) {
      const lum = 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      const a = d[i + 3] < 255 ? d[i + 3] : lum;
      d[i] = r;
      d[i + 1] = g;
      d[i + 2] = b;
      d[i + 3] = a;
    }
    x.putImageData(data, 0, 0);
    return c;
  }

  /** Share of the mask that is painted (0–1), measured on a small copy. */
  function coverage(maskCanvas) {
    const k = Math.min(1, 320 / Math.max(maskCanvas.width, maskCanvas.height));
    const c = mkCanvas(maskCanvas.width * k, maskCanvas.height * k);
    const x = c.getContext("2d");
    x.drawImage(maskCanvas, 0, 0, c.width, c.height);
    const d = x.getImageData(0, 0, c.width, c.height).data;
    let n = 0;
    for (let i = 3; i < d.length; i += 4) if (d[i] > 127) n++;
    return n / (c.width * c.height);
  }

  /** The mask file: same size as image 1, white = repaint, black = keep (the file format, not interface colours). */
  function exportMask(maskCanvas) {
    const { width: W, height: H } = maskCanvas;
    const white = mkCanvas(W, H);
    const w = white.getContext("2d");
    w.drawImage(maskCanvas, 0, 0);
    w.globalCompositeOperation = "source-in";
    w.fillStyle = "#fff";
    w.fillRect(0, 0, W, H);
    const out = mkCanvas(W, H);
    const o = out.getContext("2d");
    o.fillStyle = "#000";
    o.fillRect(0, 0, W, H);
    o.drawImage(white, 0, 0);
    return out;
  }

  function scaledURL(src, max, type = "image/png") {
    const sw = src.naturalWidth || src.width;
    const sh = src.naturalHeight || src.height;
    const k = Math.min(1, max / Math.max(sw, sh));
    const c = mkCanvas(sw * k, sh * k);
    c.getContext("2d").drawImage(src, 0, 0, c.width, c.height);
    return c.toDataURL(type, 0.88);
  }

  /** Image 1 with the tinted mask over it, as a small preview URL. */
  function overlayURL(source, maskCanvas, maxW, alpha) {
    const k = Math.min(1, maxW / maskCanvas.width);
    const c = mkCanvas(maskCanvas.width * k, maskCanvas.height * k);
    const x = c.getContext("2d");
    x.drawImage(source, 0, 0, c.width, c.height);
    x.globalAlpha = alpha;
    x.drawImage(maskCanvas, 0, 0, c.width, c.height);
    return c.toDataURL("image/png");
  }

  const BADGE_TONES = new Set(["accent", "neutral"]);
  const defaultBrush = (w, ht) => Math.max(8, Math.round((Math.max(w, ht) * 0.05) / 4) * 4);
  const maxBrush = (w, ht) => Math.round(Math.max(w, ht) * 0.25);

  /** The accent tint and overlay alpha of the page theme (read from the host's computed style). */
  function theme(host) {
    const cs = getComputedStyle(host);
    return { tint: cs.getPropertyValue("--c-accent").trim(), alpha: Number(cs.getPropertyValue("--mask-alpha")) || 0.5 };
  }

  /**
   * host: the .g-stage-paint box (its padding is the margin around the image).
   * opt: {source (loaded image), w, h, base (stored mask image or null), ops, size, enabled, badge: {text, tone} | null,
   *       onChange()}. badge tone: "accent" (image 1) | "neutral" (any other image); setBadge(b) changes it in place.
   */
  function createPainter(host, opt) {
    const W = opt.w;
    const H = opt.h;
    const { tint } = theme(host);
    const baseCanvas = mkCanvas(W, H);
    baseCanvas.getContext("2d").drawImage(opt.source, 0, 0, W, H);
    const mask = mkCanvas(W, H);
    mask.className = "g-mp-mask";
    const mctx = mask.getContext("2d");
    const ring = h("div", { class: "g-mp-ring", hidden: true });
    const badge = h("span", { class: "g-img-badge" });
    const wrap = h("div", { class: "g-mp-wrap" }, baseCanvas, mask, ring, badge);
    host.replaceChildren(wrap);
    const start = opt.base ? layerFromMask(opt.base, W, H, tint) : null;
    let ops = (opt.ops || []).slice();
    let tool = "brush";
    let size = opt.size || defaultBrush(W, H);
    let enabled = opt.enabled !== false;
    let stroke = null;
    let scale = 1;
    const changed = () => opt.onChange && opt.onChange();

    function setBadge(b) {
      badge.hidden = !b;
      if (!b) return;
      if (!BADGE_TONES.has(b.tone)) throw new Error(`painter badge tone ${b.tone}: expected ${[...BADGE_TONES].join(" | ")}`);
      badge.textContent = b.text;
      badge.classList.toggle("is-neutral", b.tone === "neutral");
    }
    setBadge(opt.badge || null);

    function ringSize() {
      const d = Math.max(4, size * scale);
      ring.style.width = `${d}px`;
      ring.style.height = `${d}px`;
      ring.classList.toggle("is-eraser", tool === "eraser");
    }
    function fit() {
      const cs = getComputedStyle(host);
      const aw = host.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
      const ah = host.clientHeight - parseFloat(cs.paddingTop) - parseFloat(cs.paddingBottom);
      if (aw < 10 || ah < 10) return;
      scale = Math.min(aw / W, ah / H);
      wrap.style.width = `${Math.floor(W * scale)}px`;
      wrap.style.height = `${Math.floor(H * scale)}px`;
      ringSize();
    }
    function replay() {
      mctx.globalCompositeOperation = "source-over";
      mctx.clearRect(0, 0, W, H);
      if (start) mctx.drawImage(start, 0, 0);
      ops.forEach((op) => drawOp(mctx, op, tint));
    }
    function pt(e) {
      const r = mask.getBoundingClientRect();
      const pr = e.pointerType === "pen" && e.pressure > 0 ? Math.max(0.25, e.pressure) : 1;
      return [(e.clientX - r.left) * (W / r.width), (e.clientY - r.top) * (H / r.height), size * pr];
    }
    function moveRing(e) {
      if (!enabled || e.pointerType === "touch") {
        ring.hidden = true;
        return;
      }
      const r = wrap.getBoundingClientRect();
      ring.hidden = false;
      ring.style.left = `${e.clientX - r.left}px`;
      ring.style.top = `${e.clientY - r.top}px`;
    }

    const ro = new ResizeObserver(fit);
    ro.observe(host);
    replay();
    fit();
    wrap.classList.toggle("is-painting", enabled);

    mask.addEventListener("pointerdown", (e) => {
      if (!enabled || (e.pointerType === "mouse" && e.button !== 0)) return;
      e.preventDefault();
      mask.setPointerCapture(e.pointerId);
      const p = pt(e);
      stroke = { t: "stroke", tool, pts: [p] };
      seg(mctx, p, p, tool, tint);
      mctx.globalCompositeOperation = "source-over";
      moveRing(e);
    });
    mask.addEventListener("pointermove", (e) => {
      moveRing(e);
      if (!stroke) return;
      const evs = e.getCoalescedEvents ? e.getCoalescedEvents() : [];
      for (const ce of evs.length ? evs : [e]) {
        const p = pt(ce);
        const last = stroke.pts[stroke.pts.length - 1];
        if (Math.hypot(p[0] - last[0], p[1] - last[1]) < 1) continue;
        stroke.pts.push(p);
        seg(mctx, last, p, tool, tint);
      }
      mctx.globalCompositeOperation = "source-over";
    });
    const end = () => {
      if (!stroke) return;
      ops.push(stroke);
      stroke = null;
      changed();
    };
    mask.addEventListener("pointerup", end);
    mask.addEventListener("pointercancel", end);
    mask.addEventListener("pointerleave", () => {
      if (!stroke) ring.hidden = true;
    });
    mask.addEventListener("pointerenter", moveRing);

    return {
      maskCanvas: mask,
      source: baseCanvas,
      get tool() {
        return tool;
      },
      get size() {
        return size;
      },
      get scale() {
        return scale;
      },
      maxSize: maxBrush(W, H),
      setTool(t) {
        tool = t;
        ringSize();
      },
      setSize(px) {
        size = Math.max(8, Math.min(maxBrush(W, H), px));
        ringSize();
      },
      setEnabled(v) {
        enabled = v;
        wrap.classList.toggle("is-painting", v);
        if (!v) ring.hidden = true;
      },
      setBadge,
      setMaskVisible(v) {
        wrap.classList.toggle("is-hide-mask", !v);
      },
      undo() {
        if (!ops.length) return;
        ops.pop();
        replay();
        changed();
      },
      clear() {
        if (!ops.length && !start) return;
        ops.push({ t: "clear" });
        replay();
        changed();
      },
      invert() {
        ops.push({ t: "invert" });
        invert(mctx, tint);
        changed();
      },
      canUndo: () => ops.length > 0,
      getOps: () => ops.slice(),
      setOps(next) {
        ops = next.slice();
        replay();
        changed();
      },
      refit: fit,
      destroy() {
        ro.disconnect();
        host.replaceChildren();
      },
    };
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genPainter = Object.freeze({ createPainter, exportMask, coverage, overlayURL, scaledURL, defaultBrush, maxBrush, theme });
})();
