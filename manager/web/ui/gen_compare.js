/* Colab GPU Manager — 生成 viewer's compare: a record's result against one of its input images (pure UI; classic
 * script, namespace window.ColabUI.genCompare). UI standard: design/ui-v7-c-chip-key.html (全屏查看器 · 对比).
 * The viewer moves and scales one frame that holds the result; compare puts the input under it in the same frame (so
 * both zoom and pan together) and cuts the result at a divider: the input on the left, the result on the right. An
 * input of another shape is fitted whole into the result's frame, a checker where it does not reach, and the foot says
 * so. The divider stays at its place in the visible picture (drag it or the knob, or Shift + ← / →); with 2+ inputs the
 * left label is a menu ([ / ] too). Whether a record can be compared, and why not, comes from the caller with each
 * record; the toggle (C) stays on across records and compares again where it can.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { icon, iconButton, spinner } = window.ColabUI.genIcons;
  const { place } = window.ColabUI.genFloat;

  const NEAR = 12; // px either side of the divider where a press drags the divider instead of panning
  const KNOB_R = 19; // the knob's radius: a press on it drags the divider too
  const CUT_STEP = 0.05; // Shift + ← / →: 5 % of the visible picture's width
  const SAME_SHAPE = 0.02; // aspect ratios within 2 % are the same shape
  const CHECK_PX = 16; // the checker's cell on screen, whatever the zoom
  const TIP_OFF = "对比 · 用分界线对比输入图和结果 · C";
  const TIP_ON = "对比 · 再按一次退出 · C";

  /** What a record allows, in the viewer's words (the action bar's 对比 says the same). item: {id, inputs: null (being
   *  read) | [{label, url, name}], inputsError, why}. Returns {ok, why, spin (being read)}. */
  function stateOf(it) {
    if (it.why) return { ok: false, why: it.why };
    if (it.inputsError) return { ok: false, why: it.inputsError };
    if (!it.inputs) return { ok: false, why: "正在读取这条记录的输入图", spin: true };
    if (!it.inputs.length) throw new Error(`compare: record ${it.id} has no inputs and no reason why`);
    return { ok: true };
  }

  const kbd = (t) => h("kbd", { text: t });

  /**
   * o: {stage (the viewer's stage: the divider, knob and labels go here), frame (the box the viewer moves; the result
   * image is its .g-vw-img), box (the viewer: the input menu goes here), onChange() (lay out and redraw the foot)}.
   */
  function createCompare(o) {
    let item = null;
    let want = false;
    let sized = false; // the result's own size is known (the viewer has loaded it)
    let input = 0;
    let p = 0.5; // the divider within the visible picture, 0 – 1
    let vis = [0, 0, 0, 0]; // the visible picture in stage px: left, right, top, bottom
    let cutX = 0;
    const img = { url: null, ready: false, error: false, w: 0, h: 0 };

    const toggle = iconButton({ icon: "columns", tip: TIP_OFF, pos: "bottom", pressed: false, onClick: () => setWant(!want) });
    const layer = h("div", { class: "g-vw-in", hidden: true });
    o.frame.prepend(layer);
    const line = h("span", { class: "g-vs-line", hidden: true });
    const knob = h("span", { class: "g-vs-knob", hidden: true, "aria-hidden": "true" }, icon("lr"));
    const left = h("span", { class: "g-vs-tag", hidden: true });
    const right = h("span", { class: "g-vs-tag", hidden: true, text: "结果" });
    const pickLabel = h("span");
    const pick = h("button", { type: "button", class: "g-vw-tagbtn", hidden: true, "data-no-pan": "", "aria-haspopup": "listbox", "aria-expanded": "false", "data-tip": "换一张输入图 · [ ] 切换", "data-tip-pos": "bottom" }, pickLabel, icon("chevron"));
    const menu = h("div", { class: "g-vw-menu", role: "listbox", "aria-label": "对比的输入图", hidden: true });
    const note = h("div", { class: "g-vw-note", role: "status", hidden: true });
    o.stage.append(line, knob, left, right, pick, note);
    o.box.append(menu);

    const state = () => (item ? stateOf(item) : { ok: false, why: "" });
    const active = () => want && sized && state().ok;
    const many = () => active() && item.inputs.length > 1;

    function openMenu(yes) {
      menu.hidden = !yes;
      pick.setAttribute("aria-expanded", String(yes));
      if (!yes) return;
      place(menu, pick.getBoundingClientRect(), "down-start", 6);
      menu.querySelector('[aria-selected="true"]').focus({ preventScroll: true });
    }
    pick.addEventListener("click", () => openMenu(menu.hidden));
    document.addEventListener("pointerdown", (e) => {
      if (!menu.hidden && !menu.contains(e.target) && !pick.contains(e.target)) openMenu(false);
    }, true);

    let menuLook = ""; // what the menu was built from: built again only when the inputs read differently
    function drawMenu() {
      const look = JSON.stringify(item.inputs.map((inp) => [inp.url, inp.label, inp.name]));
      if (menuLook !== look) {
        menuLook = look;
        menu.replaceChildren(...rows());
      }
      [...menu.children].forEach((row, n) => row.setAttribute("aria-selected", String(n === input)));
    }
    function rows() {
      return item.inputs.map((inp, n) => {
        const thumb = h("img", { src: inp.url, alt: "", draggable: "false" });
        thumb.addEventListener("error", () => thumb.replaceWith(h("span", { class: "g-vw-mi-bad" }, icon("alert"))));
        const row = h("button", { type: "button", class: "g-vw-mi", role: "option" },
          thumb, h("span", { class: "g-vw-mi-text" }, h("b", { text: inp.label }), h("span", { text: inp.name })), icon("check"));
        row.addEventListener("click", () => {
          openMenu(false);
          pick.focus({ preventScroll: true });
          choose(n);
        });
        return row;
      });
    }

    function load(inp) {
      Object.assign(img, { url: inp.url, ready: false, error: false, w: 0, h: 0 });
      const el = h("img", { alt: inp.label, draggable: "false" });
      el.addEventListener("load", () => {
        if (img.url !== inp.url) return;
        Object.assign(img, { ready: true, w: el.naturalWidth, h: el.naturalHeight });
        draw();
      });
      el.addEventListener("error", () => {
        if (img.url !== inp.url) return;
        img.error = true;
        el.remove();
        draw();
      });
      el.src = inp.url;
      layer.replaceChildren(el);
    }

    /** Everything compare shows, from the current state; the viewer then lays it out (onChange). */
    function draw() {
      const st = state();
      const on = active();
      toggle.setAttribute("aria-pressed", String(want && st.ok));
      if (st.ok) toggle.removeAttribute("aria-disabled");
      else toggle.setAttribute("aria-disabled", "true");
      const tip = st.ok ? (want ? TIP_ON : TIP_OFF) : `对比 · ${st.why}`;
      toggle.dataset.tip = tip;
      const inp = on ? item.inputs[input] : null;
      if (on && img.url !== inp.url) load(inp);
      layer.hidden = !on;
      o.frame.classList.toggle("is-cmp", on);
      for (const n of [line, knob, right]) n.hidden = !on;
      const label = inp ? (img.error ? `${inp.label} · 读取失败` : inp.label) : "";
      left.hidden = !on || many();
      left.textContent = label;
      left.classList.toggle("is-danger", Boolean(inp && img.error));
      pick.hidden = !many();
      pickLabel.textContent = label;
      pick.classList.toggle("is-danger", Boolean(inp && img.error));
      if (many()) drawMenu();
      else openMenu(false);
      let msg = null;
      if (want && sized && !st.ok) msg = st.spin ? ["spin", `${st.why}…`] : ["info", `${st.why}，只显示结果`];
      else if (inp && img.error) msg = ["danger", `${inp.label} 读取失败：这张输入图可能已从 ComfyUI 删除`];
      note.hidden = !msg;
      if (msg) {
        note.classList.toggle("is-danger", msg[0] === "danger");
        note.replaceChildren(msg[0] === "spin" ? spinner() : icon(msg[0] === "danger" ? "alert" : "info"), msg[1]);
      }
      o.onChange();
    }

    function setWant(v) {
      want = v;
      draw();
    }
    function choose(n) {
      if (!many() || n < 0 || n >= item.inputs.length || n === input) return;
      input = n;
      draw();
    }
    function near(px, py) {
      if (!active()) return false;
      const [, , T, B] = vis;
      const onKnob = Math.abs(py - (T + B) / 2) <= KNOB_R;
      return py >= T && py <= B && Math.abs(px - cutX) <= (onKnob ? KNOB_R : NEAR);
    }
    function setCut(px) {
      const [L, R] = vis;
      p = Math.min(1, Math.max(0, (px - L) / Math.max(1, R - L)));
      o.onChange();
    }

    return {
      toggle,
      /** The record shown. fresh: another record (back to its 图1); else the same record's state was refreshed. */
      setItem(it, fresh) {
        item = it;
        if (fresh) {
          input = 0;
          sized = false;
          img.url = null;
          layer.replaceChildren();
        } else if (it.inputs && input >= it.inputs.length) input = 0;
        draw();
      },
      /** The result is loaded: compare can start. */
      setSized() {
        sized = true;
        draw();
      },
      setWant,
      active,
      /** After every move or zoom. g: {x, y, s, w, h, W, H} — the frame's offset and scale, the result's size, the stage's. */
      layout(g) {
        if (!active()) return;
        const L = Math.max(0, g.x);
        const R = Math.min(g.W, g.x + g.w * g.s);
        const T = Math.max(0, g.y);
        const B = Math.min(g.H, g.y + g.h * g.s);
        vis = [L, R, T, B];
        cutX = L + p * (R - L);
        o.frame.style.setProperty("--cut", `${(cutX - g.x) / g.s}px`);
        o.frame.style.setProperty("--vw-check", `${CHECK_PX / g.s}px`);
        Object.assign(line.style, { left: `${cutX}px`, top: `${T}px`, height: `${B - T}px` });
        Object.assign(knob.style, { left: `${cutX}px`, top: `${(T + B) / 2}px` });
        Object.assign(left.style, { left: `${L + 12}px`, top: `${T + 12}px` });
        Object.assign(pick.style, { left: `${L + 12}px`, top: `${T + 12}px` });
        Object.assign(right.style, { left: "auto", right: `${g.W - R + 12}px`, top: `${T + 12}px` });
        if (!menu.hidden) place(menu, pick.getBoundingClientRect(), "down-start", 6);
      },
      /** A press at stage (px, py): true when it takes the divider. */
      grab(px, py) {
        if (!near(px, py)) return false;
        setCut(px);
        return true;
      },
      drag: (px) => setCut(px),
      /** Whether (px, py) would take the divider (the cursor shows it). */
      near,
      /** The viewer's keys come here first: true when compare took the key. */
      key(e) {
        const k = e.key;
        if (!menu.hidden) {
          if (k === "Escape") {
            openMenu(false);
            pick.focus({ preventScroll: true });
            return true;
          }
          if (k === "ArrowDown" || k === "ArrowUp") {
            const rows = [...menu.children];
            const at = rows.indexOf(document.activeElement);
            rows[Math.max(0, Math.min(rows.length - 1, at + (k === "ArrowDown" ? 1 : -1)))].focus({ preventScroll: true });
            return true;
          }
          if (k === "Enter" || k === " ") return false; // the focused row's own click
        }
        if (e.ctrlKey || e.metaKey || e.altKey) return false; // Ctrl+C and the like stay the browser's
        if (k === "c" || k === "C") {
          setWant(!want);
          return true;
        }
        if ((k === "ArrowLeft" || k === "ArrowRight") && e.shiftKey) {
          if (active()) {
            p = Math.min(1, Math.max(0, p + (k === "ArrowRight" ? CUT_STEP : -CUT_STEP)));
            o.onChange();
          }
          return true;
        }
        if (k === "[" || k === "]") {
          choose(input + (k === "]" ? 1 : -1));
          return true;
        }
        return false;
      },
      /** The foot's size line while comparing (null: the viewer's own). w, h: the result's size. */
      size(w, hh) {
        if (!active()) return null;
        const inp = item.inputs[input];
        if (img.error) return `结果 ${w}×${hh} · ${inp.label} 读取失败`;
        if (!img.ready) return `结果 ${w}×${hh} · ${inp.label} 读取中…`;
        const ra = w / hh;
        const how = Math.abs(img.w / img.h - ra) > SAME_SHAPE * ra ? "画幅与结果不同：完整放进结果画面，格纹处没有图" : img.w !== w ? "按结果尺寸缩放对齐" : "";
        return `结果 ${w}×${hh} · ${inp.label} ${img.w}×${img.h}${how ? ` · ${how}` : ""}`;
      },
      /** The foot's key line while comparing (null: the viewer's own). */
      keys() {
        if (!active()) return null;
        return ["拖动分界线对比 · 其它处拖动平移 · ", kbd("Shift"), "+", kbd("←"), kbd("→"), " 移动分界线 ",
          ...(many() ? [kbd("["), kbd("]"), " 换输入图 "] : []), kbd("C"), " 退出对比 ", kbd("←"), kbd("→"), " 切换 ", kbd("Esc"), " 关闭"];
      },
      close() {
        openMenu(false);
      },
    };
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genCompare = Object.freeze({ createCompare, stateOf });
})();
