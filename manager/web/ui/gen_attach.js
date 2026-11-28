/* Colab GPU Manager — 生成 attachment tray for one media parameter (pure UI; classic script, namespace
 * window.ColabUI.genAttach). UI standard: design/ui-v7-c-chip-key.html (参考图缩略图), on design/ui-v5-b-composer.html.
 * Numbered thumbnails in order, an upload ring while uploading, a red frame plus a reason line when an upload failed,
 * drag (or Alt + ← / →) to reorder, × to remove, and a "+" that opens the file picker. The "+" and its file input are
 * built once and kept, so a redraw never loses a pick; its change handler sits on the input itself. Uploads are the
 * caller's job. What the caller decides, the tray only shows: 「底图」 on item 1 (the caller says it is the base), the
 * item the stage shows (a short bar under it), and each item's tag (a corner key that inserts it into the prompt, and
 * the usage line under the row). A click or Enter on a thumbnail asks the caller to show it, when the caller takes that.
 */
(() => {
  "use strict";

  const { h, place, reuse } = window.ColabDom;
  const { icon } = window.ColabUI.genIcons;

  const ACCEPT = { image: "image/*", video: "video/*", audio: "audio/*" };
  const NUMBER = { image: "图", video: "视频", audio: "音频" };
  const BLANK_ICON = { image: "image", video: "film", audio: "music" };
  const ADD_ICON = { image: "imagePlus", video: "film", audio: "music" };
  // the drag carries only this page's own type: dropped into the prompt box it writes nothing
  const DRAG_TYPE = "application/x-colab-attachment";
  const RING_R = 10;

  const RING_C = 2 * Math.PI * RING_R;

  function uploadRing() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 26 26");
    svg.setAttribute("aria-hidden", "true");
    svg.innerHTML = `<circle class="g-bg" cx="13" cy="13" r="${RING_R}"/><circle class="g-fg" cx="13" cy="13" r="${RING_R}" stroke-dasharray="${RING_C.toFixed(2)}"/>`;
    return h("span", { class: "g-att-prog" }, svg);
  }

  const tok = (text) => h("span", { class: "g-tok", text });

  /** The line under the row while items carry tags: how to write them, and the base clause when item 1 is the base. */
  function usageLine(tags, base) {
    return [
      icon("info"),
      h("span", null,
        "用 ", tok(tags[0]), " ", tags[1] ? tok(tags[1]) : null, "… 指代各图、写明作用，悬停缩略图点 ",
        h("span", { class: "g-att-ins-mini", "aria-hidden": "true" }, icon("code")), " 插入；排序或移除后不改号。",
        base ? [tok(tags[0]), " 是底图，拖动缩略图可换底图。"] : null),
    ];
  }

  /**
   * o:  {name (the media param), label, kind, max, hint (shown while empty), paste (files can also be dropped / pasted)}
   * cb: {onAddFiles(File[]), onRemove(key), onMove(key, toIndex), onInsert(text) (a corner key: the item's tag),
   *      onShow(key) | null (given: a click or Enter on a thumbnail asks to show that item; null: thumbnails do not)}
   * Returns {el, setItems(items, mark), noun, openPicker()}. item: {key, fileName, thumb, state: "uploading" | "done" |
   * "failed", pct, error, w, h, stored (already on the ComfyUI, not uploaded again), note (where it came from), tag (the
   * text that names this item in the prompt, e.g. "<image2>"; absent = no corner key)}. mark: {base (item 1 is the
   * base), shown (the key of the item the stage shows, or null)}.
   */
  function createTray(o, cb) {
    const noun = NUMBER[o.kind] || "";
    let items = [];
    let base = false;
    let shown = null;
    let dragKey = null;

    const input = h("input", { type: "file", accept: ACCEPT[o.kind] || null, multiple: o.max > 1 ? true : null, hidden: true });
    input.addEventListener("change", () => {
      const files = Array.from(input.files || []);
      input.value = "";
      if (files.length) cb.onAddFiles(files);
    });
    const addTip = `添加${o.label} · 点击选择${o.paste ? "、拖入或 Ctrl+V 粘贴" : ""}；拖动附件排序`;
    const add = h("label", { class: "g-att-add", tabindex: "0", "aria-label": `添加${o.label}`, "data-tip": addTip }, icon(ADD_ICON[o.kind] || "file"), input);
    add.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        input.click();
      }
    });
    const hint = h("span", { class: "g-att-hint", text: o.hint || "" });
    const count = h("span", { class: "g-att-count g-num", "data-tip-pos": "left" });
    const chips = h("span", { class: "g-att-chips" });
    const row = h("div", { class: "g-att-row" }, chips, add, hint, count);
    const errs = h("ul", { class: "g-att-errs", hidden: true });
    const usage = h("div", { class: "g-att-tip", hidden: true });
    const el = h("div", { class: "g-att-tray", dataset: { media: o.name } }, row, errs, usage);

    const isBase = (i) => i === 0 && base;
    const tipOf = (it, i) => [
      `${noun}${i + 1}`,
      isBase(i) ? "底图" : null,
      it.note || it.fileName,
      it.w ? `${it.w}×${it.h}` : null,
      it.state === "uploading" ? `上传中 ${it.pct || 0}%` : null,
      it.state === "failed" ? it.error : null,
      it.stored ? "已在 ComfyUI 上，不用重新上传" : null,
      cb.onShow ? (it.key === shown ? "舞台正在显示" : "点击在舞台上查看") : null,
    ].filter(Boolean).join(" · ");

    /** A chip's look apart from its upload progress and the shown mark: a chip whose look is unchanged is kept (its
     *  picture is not loaded again while the upload goes on); those two are written in by patch(). */
    const lookOf = (it, i) => JSON.stringify([i, isBase(i), it.fileName, it.note, it.thumb, it.state, it.error, it.w, it.h, it.stored, it.tag || null]);

    function patch(c, it, i) {
      const tip = tipOf(it, i);
      c.dataset.tip = tip;
      c.setAttribute("aria-label", tip);
      const on = it.key === shown;
      c.classList.toggle("is-shown", on);
      if (on) c.setAttribute("aria-current", "true");
      else c.removeAttribute("aria-current");
      const fg = c.querySelector(".g-att-prog .g-fg");
      if (fg) fg.setAttribute("stroke-dashoffset", (RING_C * (1 - (it.pct || 0) / 100)).toFixed(2));
    }

    /** The corner key that inserts the item's tag. A press on it pauses the chip's drag until the pointer is up, so
     *  moving while pressing it never drags the thumbnail away. */
    function insertKey(c, it) {
      const b = h("button", { type: "button", class: "g-att-ins", "aria-label": `插入 ${it.tag}`, "data-tip": `插入 ${it.tag} · 插到提示词光标处`, "data-tip-pos": "bottom" }, icon("code"));
      b.addEventListener("click", (e) => {
        e.stopPropagation();
        cb.onInsert(it.tag);
      });
      b.addEventListener("pointerdown", () => {
        c.draggable = false;
        const back = () => {
          c.draggable = true;
          removeEventListener("pointerup", back, true);
          removeEventListener("pointercancel", back, true);
        };
        addEventListener("pointerup", back, true);
        addEventListener("pointercancel", back, true);
      });
      return b;
    }

    function chip(it, i) {
      const failed = it.state === "failed";
      const up = it.state === "uploading";
      const cls = ["g-att", isBase(i) ? "is-first" : "", failed ? "is-failed" : "", up ? "is-uploading" : ""].filter(Boolean).join(" ");
      const remove = h("button", { type: "button", class: "g-att-x", "aria-label": `移除${noun}${i + 1} ${it.fileName}`, "data-tip": `移除${noun}${i + 1}` }, icon("x"));
      remove.addEventListener("click", (e) => {
        e.stopPropagation();
        cb.onRemove(it.key);
      });
      const thumb = it.thumb && o.kind === "image"
        ? h("img", { src: it.thumb, alt: "", draggable: "false" })
        : h("span", { class: up && !it.thumb ? "g-att-blank g-skel" : "g-att-blank" }, o.kind === "image" ? null : icon(BLANK_ICON[o.kind] || "file"));
      const c = h("div", { class: cls, draggable: "true", tabindex: "0", dataset: { key: it.key } },
        thumb,
        isBase(i) ? h("span", { class: "g-att-base", text: "底图" }) : null,
        h("span", { class: "g-att-no", text: `${noun}${i + 1}` }),
        up ? uploadRing() : null,
        failed ? h("span", { class: "g-att-fail" }, icon("alert")) : null,
        remove
      );
      if (it.tag) c.append(insertKey(c, it));
      c.addEventListener("dragstart", (e) => {
        dragKey = it.key;
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData(DRAG_TYPE, it.key);
        c.classList.add("is-dragging");
      });
      c.addEventListener("dragend", () => {
        dragKey = null;
        chips.querySelectorAll(".g-att").forEach((x) => x.classList.remove("is-dragging", "is-drop-target"));
      });
      c.addEventListener("dragover", (e) => {
        if (!dragKey) return;
        e.preventDefault();
        e.stopPropagation();
        e.dataTransfer.dropEffect = "move";
        chips.querySelectorAll(".g-att").forEach((x) => x.classList.toggle("is-drop-target", x === c && it.key !== dragKey));
      });
      c.addEventListener("drop", (e) => {
        if (!dragKey) return;
        e.preventDefault();
        e.stopPropagation();
        const from = dragKey;
        dragKey = null;
        if (from !== it.key) cb.onMove(from, items.findIndex((x) => x.key === it.key));
      });
      c.addEventListener("keydown", (e) => {
        if (cb.onShow && e.key === "Enter" && e.target === c) {
          e.preventDefault();
          cb.onShow(it.key);
          return;
        }
        if (!e.altKey || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
        e.preventDefault();
        const to = i + (e.key === "ArrowRight" ? 1 : -1);
        if (to >= 0 && to < items.length) cb.onMove(it.key, to);
      });
      // a press released without moving; a drag never ends in a click, and × and the corner key stop theirs
      if (cb.onShow) c.addEventListener("click", () => cb.onShow(it.key));
      return c;
    }

    function draw() {
      const focusedKey = document.activeElement && chips.contains(document.activeElement) ? document.activeElement.closest(".g-att")?.dataset.key : null;
      const old = new Map([...chips.children].map((c) => [c.dataset.key, c]));
      place(chips, items.map((it, i) => {
        const c = reuse(old.get(it.key), lookOf(it, i), () => chip(it, i));
        patch(c, it, i);
        return c;
      }));
      if (focusedKey && !chips.contains(document.activeElement)) chips.querySelector(`[data-key="${CSS.escape(focusedKey)}"]`)?.focus();
      add.hidden = items.length >= o.max;
      hint.hidden = items.length > 0 || !o.hint;
      count.textContent = `${items.length}/${o.max}`;
      count.dataset.tip = `${o.label} ${items.length} / ${o.max}`;
      const failed = items.map((it, i) => [it, i]).filter(([it]) => it.state === "failed");
      errs.replaceChildren(...failed.map(([it, i]) => h("li", null, icon("alert"), `${noun}${i + 1} ${it.fileName}：${it.error}`)));
      errs.hidden = !failed.length;
      const tags = items.map((it) => it.tag).filter(Boolean);
      usage.hidden = !tags.length;
      usage.replaceChildren(...(tags.length ? usageLine(tags, base) : []));
    }

    return {
      el,
      noun,
      setItems(next, mark) {
        items = next.slice();
        base = Boolean(mark.base);
        shown = mark.shown || null;
        draw();
      },
      openPicker: () => input.click(),
    };
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genAttach = Object.freeze({ createTray });
})();
