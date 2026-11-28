/* Colab GPU Manager — 生成 attachment tray for one media parameter (pure UI; classic script, namespace
 * window.ColabUI.genAttach). UI standard: design/ui-v5-b-composer.html (参考图附件).
 * Numbered thumbnails in order (图1 marked when the caller says item 1 is special, e.g. the image a mask is drawn
 * on), an upload ring while uploading, a red frame plus a reason line when an upload failed, drag (or Alt + ← / →)
 * to reorder, × to remove, and a "+" that opens the file picker. The "+" and its file input are built once and kept,
 * so a redraw never loses a pick; its change handler sits on the input itself. Uploads are the caller's job.
 */
(() => {
  "use strict";

  const { h, place, reuse } = window.ColabDom;
  const { icon } = window.ColabUI.genIcons;

  const ACCEPT = { image: "image/*", video: "video/*", audio: "audio/*" };
  const NUMBER = { image: "图", video: "视频", audio: "音频" };
  const BLANK_ICON = { image: "image", video: "film", audio: "music" };
  const ADD_ICON = { image: "imagePlus", video: "film", audio: "music" };
  const RING_R = 10;

  const RING_C = 2 * Math.PI * RING_R;

  function uploadRing() {
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("viewBox", "0 0 26 26");
    svg.setAttribute("aria-hidden", "true");
    svg.innerHTML = `<circle class="g-bg" cx="13" cy="13" r="${RING_R}"/><circle class="g-fg" cx="13" cy="13" r="${RING_R}" stroke-dasharray="${RING_C.toFixed(2)}"/>`;
    return h("span", { class: "g-att-prog" }, svg);
  }

  /**
   * o:  {name (the media param), label, kind, max, hint (shown while empty), firstMark (bool), paste (files can also be dropped / pasted)}
   * cb: {onAddFiles(File[]), onRemove(key), onMove(key, toIndex)}
   * Returns {el, setItems(items, firstMark), noun}. item: {key, fileName, thumb, state: "uploading" | "done" | "failed",
   * pct, error, w, h, stored (already on the ComfyUI, not uploaded again), note (where it came from)}.
   */
  function createTray(o, cb) {
    const noun = NUMBER[o.kind] || "";
    let items = [];
    let firstMark = Boolean(o.firstMark);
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
    const el = h("div", { class: "g-att-tray", dataset: { media: o.name } }, row, errs);

    const tipOf = (it, i) => [
      `${noun}${i + 1}`,
      it.note || it.fileName,
      it.w ? `${it.w}×${it.h}` : null,
      it.state === "uploading" ? `上传中 ${it.pct || 0}%` : null,
      it.state === "failed" ? it.error : null,
      it.stored ? "已在 ComfyUI 上，不用重新上传" : null,
    ].filter(Boolean).join(" · ");

    /** A chip's look apart from its upload progress: a chip whose look is unchanged is kept (its picture is not
     *  loaded again while the upload goes on); the progress is written in by progress(). */
    const lookOf = (it, i) => JSON.stringify([i, i === 0 && firstMark, it.fileName, it.note, it.thumb, it.state, it.error, it.w, it.h, it.stored]);

    function progress(c, it, i) {
      const tip = tipOf(it, i);
      c.dataset.tip = tip;
      c.setAttribute("aria-label", tip);
      const fg = c.querySelector(".g-att-prog .g-fg");
      if (fg) fg.setAttribute("stroke-dashoffset", (RING_C * (1 - (it.pct || 0) / 100)).toFixed(2));
    }

    function chip(it, i) {
      const failed = it.state === "failed";
      const up = it.state === "uploading";
      const first = i === 0 && firstMark;
      const cls = ["g-att", first ? "is-first" : "", failed ? "is-failed" : "", up ? "is-uploading" : ""].filter(Boolean).join(" ");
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
        h("span", { class: "g-att-no", text: `${noun}${i + 1}` }),
        up ? uploadRing() : null,
        failed ? h("span", { class: "g-att-fail" }, icon("alert")) : null,
        remove
      );
      c.addEventListener("dragstart", (e) => {
        dragKey = it.key;
        e.dataTransfer.effectAllowed = "move";
        e.dataTransfer.setData("text/plain", `${noun}${i + 1}`);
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
        if (!e.altKey || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
        e.preventDefault();
        const to = i + (e.key === "ArrowRight" ? 1 : -1);
        if (to >= 0 && to < items.length) cb.onMove(it.key, to);
      });
      return c;
    }

    function draw() {
      const focusedKey = document.activeElement && chips.contains(document.activeElement) ? document.activeElement.closest(".g-att")?.dataset.key : null;
      const old = new Map([...chips.children].map((c) => [c.dataset.key, c]));
      place(chips, items.map((it, i) => {
        const c = reuse(old.get(it.key), lookOf(it, i), () => chip(it, i));
        progress(c, it, i);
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
    }

    return {
      el,
      noun,
      setItems(next, mark) {
        items = next.slice();
        if (mark != null) firstMark = mark;
        draw();
      },
      openPicker: () => input.click(),
    };
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genAttach = Object.freeze({ createTray });
})();
