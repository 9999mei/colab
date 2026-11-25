/* Colab GPU Manager — 模型目录 shared pieces (pure UI; classic script, namespace window.ColabUI.catalogCommon).
 * UI standard: design/ui-v3-a-modal.html. What catalog_cells.js, catalog_detail.js, catalog_form.js and the page's
 * load-error box share: number / commit formatting, the kv grid, the read-only conversion list (ConversionView), and how a CatalogReasonView list reads.
 * Decides nothing the backend decides: no validation rules, no derived sizes or paths.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;

  const shortRev = (rev) => (rev ? String(rev).slice(0, 7) : "");
  const gb = (bytes) => `${(bytes / 2 ** 30).toFixed(2)} GB`;
  const quoteNames = (names) => names.map((n) => `「${n}」`).join("");

  function code(text, cls) {
    return h("code", { class: cls || null, text });
  }

  function kv(pairs) {
    return h("dl", { class: "kv-grid" }, pairs.filter(Boolean).flatMap(([k, v]) => [h("dt", { text: k }), h("dd", null, v)]));
  }

  function conversionList(convert, files) {
    return h(
      "dl",
      { class: "kv-grid" },
      convert.flatMap((c) => {
        const src = files.find((f) => f.role === c.source);
        return [
          h("dt", { text: "源文件" }),
          h("dd", null, code(c.source), src ? h("span", { class: "muted", text: ` ← ${src.repo} / ${src.path}` }) : null),
          h("dt", { text: "转换为" }),
          h("dd", null, code(c.target, "wrap-code"), h("div", { class: "status-sub", text: [c.remove_source === true ? "转换后删除源文件" : c.remove_source === false ? "保留源文件" : null, c.sha256 ? `sha256 ${String(c.sha256).slice(0, 8)}…` : null].filter(Boolean).join(" · ") })),
        ];
      })
    );
  }

  function reasonItem(r) {
    const extra = [];
    if (r.line != null) extra.push(`第 ${r.line} 行`);
    if (r.entry && !r.message.includes(r.entry)) extra.push(`条目 ${r.entry}`); // most messages already name their entry
    return h("li", null, r.message, extra.length ? ` · ${extra.join(" · ")}` : null, r.retryable ? "（可重试）" : null);
  }

  /** A list of CatalogReasonView (check result or catalog load error) as the fit-box reasons list. */
  function reasonList(reasons) {
    return h("ul", { class: "fit-reasons" }, reasons.map(reasonItem));
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.catalogCommon = Object.freeze({ code, kv, conversionList, reasonList, shortRev, gb, quoteNames });
})();
