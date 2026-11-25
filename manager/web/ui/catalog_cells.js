/* Colab GPU Manager — 模型目录 list cells (pure UI; classic script, namespace window.ColabUI.catalogCells).
 * UI standard: design/ui-v3-a-modal.html. Cells of the model table from CatalogModelView: actions with the backend reason, 使用情况 from `usage`,
 * and the inline delete confirmation for a model that presets reference.
 * Decides nothing the backend decides: no validation rules, no derived sizes or paths.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { quoteNames } = window.ColabUI.catalogCommon;

  /** Action cell content for one CatalogModelView: 详情 / 编辑 / 删除, disabled with the backend reason. */
  function actions(model, cb) {
    const frag = document.createDocumentFragment();
    const button = (text, cls, onClick, action) => {
      const b = h("button", { type: "button", class: cls, text, disabled: action ? !action.allowed : false, title: action && !action.allowed ? action.reason || "" : null });
      b.addEventListener("click", onClick);
      return b;
    };
    frag.appendChild(
      h(
        "div",
        { class: "act-stack" },
        button("详情", "btn btn-sm", () => cb.onDetail(model.id)),
        button("编辑", "btn btn-sm", () => cb.onEdit(model.id), model.edit),
        button("删除", "btn btn-sm btn-danger-ghost", () => cb.onDelete(model.id), model.delete)
      )
    );
    const reasons = [...new Set([model.edit, model.delete].filter((a) => !a.allowed && a.reason).map((a) => a.reason))];
    if (reasons.length) frag.appendChild(h("div", { class: "status-sub", text: reasons.join("；") }));
    return frag;
  }

  /** 使用情况 cell content from CatalogModelView.usage {machines: [label], presets: [{id, name}]}. */
  function usageCell(usage) {
    const frag = document.createDocumentFragment();
    if (usage.machines.length) {
      frag.appendChild(h("span", { class: "tag tag-ok" }, h("i", { class: "dot" }), "运行中"));
      frag.appendChild(h("div", { class: "status-sub", text: usage.machines.join("、") }));
    }
    if (usage.presets.length) frag.appendChild(h("div", { class: "status-sub", text: `预设：${usage.presets.map((x) => x.name).join("、")}` }));
    if (!frag.childNodes.length) frag.appendChild(h("span", { class: "muted", text: "未使用" }));
    return frag;
  }

  /** Inline confirmation row shown under a model that presets reference. cb: {onCancel(), onConfirm()} */
  function deleteConfirmRow(model, colspan, cb) {
    const cancel = h("button", { type: "button", class: "btn btn-sm", text: "取消" });
    const confirm = h("button", { type: "button", class: "btn btn-sm btn-danger-ghost", text: "仍然删除" });
    cancel.addEventListener("click", () => cb.onCancel());
    confirm.addEventListener("click", () => cb.onConfirm());
    const names = model.usage.presets.map((x) => x.name);
    return h(
      "tr",
      { class: "confirm-row" },
      h(
        "td",
        { colspan: String(colspan) },
        h(
          "div",
          { class: "confirm-box" },
          h("span", null, h("strong", { text: `删除「${model.name}」？` }), names.length ? `预设${quoteNames(names)}引用了它，删除后这些预设不能部署，需要编辑后去掉该模型。` : null),
          h("span", { class: "head-actions" }, cancel, confirm)
        )
      )
    );
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.catalogCells = Object.freeze({ actions, usageCell, deleteConfirmRow });
})();
