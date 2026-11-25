/* Colab GPU Manager — DOM builder shared by the pure UI pieces (classic script, one namespace: window.ColabDom).
 * h(tag, props, ...kids): props "class", "text", "dataset" (null / false entries skipped, since dataset turns null
 * into the string "null"), live properties (value, checked, disabled, readOnly, controls, muted), anything else as an
 * attribute (true → empty attribute; null / false → omitted). Kids may be nested arrays; null / false are skipped,
 * strings become text nodes. Must load before ui/*.js.
 */
(() => {
  "use strict";

  const PROPS = new Set(["value", "checked", "disabled", "readOnly", "controls", "muted"]);

  function h(tag, props, ...kids) {
    const el = document.createElement(tag);
    for (const [key, val] of Object.entries(props || {})) {
      if (val == null || val === false) continue;
      if (key === "class") el.className = val;
      else if (key === "text") el.textContent = val;
      else if (key === "dataset") {
        for (const [dk, dv] of Object.entries(val)) if (dv != null && dv !== false) el.dataset[dk] = String(dv);
      } else if (PROPS.has(key)) el[key] = val;
      else el.setAttribute(key, val === true ? "" : String(val));
    }
    for (const kid of kids.flat(Infinity)) {
      if (kid == null || kid === false) continue;
      el.appendChild(typeof kid === "string" ? document.createTextNode(kid) : kid);
    }
    return el;
  }

  window.ColabDom = Object.freeze({ h });
})();
