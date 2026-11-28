/* Colab GPU Manager — 生成 toasts and the delete confirmation (pure UI; classic script, namespace
 * window.ColabUI.genNotify). UI standard: design/ui-v5-b-composer.html (轻提示, 删除确认).
 * Toasts: short results of an action at the top centre, at most three, each for a few seconds.
 * Confirm: one alert dialog shared by 删除 / 删除所选 / 清空历史 / 关闭本机 ComfyUI; Esc and the backdrop cancel.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { icon } = window.ColabUI.genIcons;

  const TOAST_ICON = { ok: "ok", warn: "alert", info: "info" };
  const TOAST_MS = 3200;
  const LEAVE_MS = 230;

  /** host: the .g-toasts box. Returns toast(text, kind = "ok" | "warn" | "info", action = {text, onClick} | null):
   *  an action is a button in the toast (the next step the result suggests); a click runs it and closes the toast. */
  function createToasts(host) {
    return function toast(text, kind = "ok", action = null) {
      const btn = action ? h("button", { type: "button", class: "g-toast-act", text: action.text }) : null;
      const el = h("div", { class: `g-toast is-${kind}`, role: "status" }, icon(TOAST_ICON[kind]), h("span", { text }), btn);
      if (btn) {
        btn.addEventListener("click", () => {
          el.remove();
          action.onClick();
        });
      }
      host.append(el);
      while (host.children.length > 3) host.firstElementChild.remove();
      requestAnimationFrame(() => el.classList.add("is-in"));
      setTimeout(() => {
        el.classList.remove("is-in");
        setTimeout(() => el.remove(), LEAVE_MS);
      }, action ? TOAST_MS * 2 : TOAST_MS); // time to reach its button
    };
  }

  /** Shows a .g-layer (it fades in); hide() fades it out and sets hidden once the transition ended. A hide that
   *  comes before the fade-in frame wins (the layer's wanted state is kept on it, not read back from its class). */
  function showLayer(layer) {
    layer._open = true;
    layer.hidden = false;
    requestAnimationFrame(() => {
      if (layer._open) layer.classList.add("is-in");
    });
  }
  function hideLayer(layer) {
    layer._open = false;
    layer.classList.remove("is-in");
    setTimeout(() => {
      if (!layer._open) layer.hidden = true;
    }, LEAVE_MS);
  }

  /** layer: an empty .g-layer.g-modal-layer box. Returns {ask({title, body: [Node], okText, onOk, icon (default
   *  "trash")}), isOpen()}. */
  function createConfirm(layer) {
    const title = h("h2", { id: "g-cf-title" });
    const body = h("div", { class: "g-modal-body", id: "g-cf-body" });
    const cancel = h("button", { type: "button", class: "g-btn", text: "取消" });
    const ok = h("button", { type: "button", class: "g-btn is-danger" });
    const scrim = h("div", { class: "g-scrim" });
    const mark = h("span", { class: "g-modal-ic" });
    layer.replaceChildren(
      scrim,
      h("div", { class: "g-modal", role: "alertdialog", "aria-modal": "true", "aria-labelledby": "g-cf-title", "aria-describedby": "g-cf-body" },
        mark,
        title,
        body,
        h("div", { class: "g-modal-foot" }, cancel, ok)
      )
    );
    let onOk = null;
    const close = (run) => {
      if (layer.hidden) return;
      hideLayer(layer);
      const fn = onOk;
      onOk = null;
      if (run && fn) fn();
    };
    scrim.addEventListener("click", () => close(false));
    cancel.addEventListener("click", () => close(false));
    ok.addEventListener("click", () => close(true));
    layer.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        e.stopPropagation();
        close(false);
      }
    });
    return {
      ask(o) {
        title.textContent = o.title;
        mark.replaceChildren(icon(o.icon || "trash"));
        body.replaceChildren(...o.body);
        ok.textContent = o.okText;
        onOk = o.onOk;
        showLayer(layer);
        setTimeout(() => cancel.focus(), 30);
      },
      isOpen: () => !layer.hidden,
    };
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genNotify = Object.freeze({ createToasts, createConfirm, showLayer, hideLayer });
})();
