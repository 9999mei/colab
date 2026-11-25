/* Colab GPU Manager — 模型目录 wiring (business; classic script, namespace window.ColabCatalogEdit).
 * Renders the model table from CatalogView with ColabUI.catalogCells, and drives the detail / add / edit modal
 * (ColabUI.catalogDetail / catalogForm) against the catalog endpoints (mapping §4.2): a debounced check whose reply is
 * applied only to the draft it was asked for, save carrying the fingerprint that check returned, delete carrying the
 * catalog's fingerprint, and the backend's reasons shown as given. Holds no catalog rule of its own.
 */
(() => {
  "use strict";

  const { apiFetch } = window.ColabApi;
  const { h } = window.ColabDom;
  const UI = window.ColabUI;

  const CHECK_DEBOUNCE_MS = 400;
  const COLS = 7;

  let deps = null; // {labels: {kind, engine}, fmtNum, groupModelsByKind, refresh()}
  let slots = null;
  let catalog = null;
  let confirmId = null;
  let modal = null; // the open modal: {kind: "detail" | "form", ...}

  const modelUrl = (id) => `/api/catalog/models/${encodeURIComponent(id)}`;
  const findModel = (id) => (catalog ? catalog.models.find((m) => m.id === id) : null) || null;

  function showActionError(text) {
    slots.actionError.textContent = text || "";
    slots.actionError.hidden = !text;
  }

  /* ---------- table ---------- */

  function update(cat) {
    catalog = cat;
    if (confirmId && !findModel(confirmId)) confirmId = null;
    renderTable();
  }

  function renderTable() {
    const models = catalog.models || [];
    slots.empty.hidden = models.length > 0;
    slots.tableWrap.hidden = models.length === 0;
    const rows = [];
    for (const grp of deps.groupModelsByKind(models)) {
      const pref = grp.models[0] ? grp.models[0].route_prefix : "";
      const kind = deps.labels.kind[grp.kind] || grp.kind;
      rows.push(h("tr", null, h("td", { colspan: String(COLS), class: "group-title", text: pref ? `${kind} · ${pref}` : kind })));
      for (const m of grp.models) {
        rows.push(
          h(
            "tr",
            null,
            h("td", null, h("strong", { text: m.name }), m.note ? h("span", { class: "muted", text: ` · ${m.note}` }) : null),
            h("td", { text: deps.labels.engine[m.engine] || m.engine }),
            h("td", null, h("code", { class: "code-nowrap", text: m.served_name })),
            h("td", { class: "col-num num", text: `${deps.fmtNum(m.vram_gib)} GB` }),
            h("td", { class: "col-num num", text: `${deps.fmtNum(m.disk_gib)} GB` }),
            h("td", { class: "usage-cell" }, UI.catalogCells.usageCell(m.usage)),
            h("td", { class: "col-act" }, UI.catalogCells.actions(m, { onDetail: openDetail, onEdit: openEdit, onDelete: requestDelete }))
          )
        );
        if (m.id === confirmId) {
          rows.push(UI.catalogCells.deleteConfirmRow(m, COLS, { onCancel: () => { confirmId = null; renderTable(); }, onConfirm: () => doDelete(m.id) }));
        }
      }
    }
    slots.tbody.replaceChildren(...rows);
  }

  /* ---------- delete ---------- */

  function requestDelete(id) {
    showActionError(null);
    const m = findModel(id);
    if (m && m.usage.presets.length) {
      confirmId = id;
      renderTable();
      return;
    }
    doDelete(id);
  }

  async function doDelete(id) {
    showActionError(null);
    try {
      await apiFetch("DELETE", modelUrl(id), { fingerprint: catalog.fingerprint });
      confirmId = null;
      await deps.refresh();
    } catch (err) {
      confirmId = null;
      const reasons = err.details && Array.isArray(err.details.reasons) ? err.details.reasons.map((r) => r.message) : [];
      showActionError([err.message, ...reasons].join("；"));
      renderTable();
    }
  }

  /* ---------- modal shell ---------- */

  function openModal(title, kind) {
    closeModal();
    modal = { kind };
    slots.title.textContent = title;
    slots.body.replaceChildren(h("p", { class: "note", text: "正在读取…" }));
    slots.foot.replaceChildren();
    slots.modal.hidden = false;
    return modal;
  }

  function closeModal() {
    if (modal && modal.timer) clearTimeout(modal.timer);
    modal = null;
    slots.modal.hidden = true;
  }

  function modalFailed(m, err) {
    if (modal !== m) return;
    slots.body.replaceChildren(h("p", { class: "fail-line", role: "alert", text: err.message }));
    slots.foot.replaceChildren(h("div", { class: "modal-foot-actions" }, button("关闭", "btn", closeModal)));
  }

  function button(text, cls, onClick, action) {
    const b = h("button", { type: "button", class: cls, text, disabled: action ? !action.allowed : false, title: action && !action.allowed ? action.reason || "" : null });
    b.addEventListener("click", onClick);
    return b;
  }

  /* ---------- detail ---------- */

  async function openDetail(id) {
    const model = findModel(id);
    const m = openModal(model ? model.name : id, "detail");
    try {
      const [entry, options] = await Promise.all([apiFetch("GET", modelUrl(id)), apiFetch("GET", "/api/catalog/options")]);
      if (modal !== m) return;
      const current = findModel(id);
      UI.catalogDetail.render(slots.body, { model: current, entry, options, labels: deps.labels });
      slots.foot.replaceChildren(
        button("删除", "btn btn-sm btn-danger-ghost", () => { closeModal(); requestDelete(id); }, current.delete),
        h("div", { class: "modal-foot-actions" }, button("关闭", "btn", closeModal), button("编辑", "btn btn-primary", () => openEdit(id), current.edit))
      );
    } catch (err) {
      modalFailed(m, err);
    }
  }

  /* ---------- add / edit form ---------- */

  async function openNew() {
    const m = openModal("新增模型", "form");
    try {
      const options = await apiFetch("GET", "/api/catalog/options");
      if (modal !== m) return;
      startForm(m, { mode: "new", id: null, options, entry: null, hint: null });
    } catch (err) {
      modalFailed(m, err);
    }
  }

  async function openEdit(id) {
    const model = findModel(id);
    const m = openModal(`编辑模型 · ${model ? model.name : id}`, "form");
    try {
      const [entry, options] = await Promise.all([apiFetch("GET", modelUrl(id)), apiFetch("GET", "/api/catalog/options")]);
      if (modal !== m) return;
      startForm(m, { mode: "edit", id, options, entry, hint: model ? UI.catalogForm.presetHint(model.usage) : null });
    } catch (err) {
      modalFailed(m, err);
    }
  }

  function startForm(m, { mode, id, options, entry, hint }) {
    const holder = h("div");
    const reasonsEl = h("div");
    slots.body.replaceChildren(holder, reasonsEl);
    Object.assign(m, { mode, id, hint, reasonsEl, seq: 0, checking: false, saving: false, lastCheck: null, timer: null });
    m.ctl = UI.catalogForm.create(
      holder,
      {
        mode,
        draft: entry ? entry.draft : null,
        options,
        convert: entry ? entry.convert : [],
        lockedFileIndexes: entry ? entry.locked_file_indexes : [],
        files: entry ? entry.files : [],
        labels: deps.labels,
      },
      { onChange: () => scheduleCheck(m, false) }
    );
    UI.catalogForm.renderReasons(reasonsEl, "idle", null, hint);
    renderFoot(m);
    if (mode === "edit") scheduleCheck(m, true);
  }

  /** Any edit invalidates the last check (save waits for the next one). */
  function scheduleCheck(m, immediate) {
    clearTimeout(m.timer);
    m.lastCheck = null;
    renderFoot(m);
    m.timer = setTimeout(() => runCheck(m), immediate ? 0 : CHECK_DEBOUNCE_MS);
  }

  async function runCheck(m) {
    if (modal !== m) return;
    const { draft } = m.ctl.getDraft();
    if (!draft) {
      // the inputs cannot be expressed as a draft yet (shown beside the field); nothing to ask the backend
      UI.catalogForm.renderReasons(m.reasonsEl, "idle", null, m.hint);
      renderFoot(m);
      return;
    }
    const seq = ++m.seq;
    m.checking = true;
    m.ctl.setFileResults(true, [], [], []);
    UI.catalogForm.renderReasons(m.reasonsEl, "checking", null, m.hint);
    renderFoot(m);
    try {
      const res = await apiFetch("POST", "/api/catalog/check", { draft, editing_id: m.mode === "edit" ? m.id : null });
      if (modal !== m || seq !== m.seq) return; // a newer draft is being checked
      m.lastCheck = res;
      m.ctl.setError(null);
      m.ctl.setFileResults(false, res.reasons, res.files, draft.comfyui ? draft.comfyui.files || [] : []);
      m.ctl.setVllmRevision(res.vllm_revision, draft.vllm ? draft.vllm.revision : null);
      m.ctl.setTotalBytes(res.total_bytes);
      UI.catalogForm.renderReasons(m.reasonsEl, "result", res, m.hint);
    } catch (err) {
      if (modal !== m || seq !== m.seq) return;
      m.ctl.setFileResults(false, [], [], []);
      m.ctl.setError(err.message);
      UI.catalogForm.renderReasons(m.reasonsEl, "idle", null, m.hint);
    } finally {
      if (modal === m && seq === m.seq) {
        m.checking = false;
        renderFoot(m);
      }
    }
  }

  function renderFoot(m) {
    if (modal !== m) return;
    const state = m.checking ? "checking" : m.lastCheck ? "result" : "idle";
    const canSave = Boolean(m.lastCheck && m.lastCheck.ok) && !m.checking && !m.saving;
    const save = button(m.saving ? "保存中…" : "保存", "btn btn-primary", () => save_(m));
    save.disabled = !canSave;
    slots.foot.replaceChildren(UI.catalogForm.reasonsSummary(state, m.lastCheck), h("div", { class: "modal-foot-actions" }, button("取消", "btn", closeModal), save));
  }

  async function save_(m) {
    const checked = m.lastCheck;
    const { draft } = m.ctl.getDraft(); // carries the commits that check resolved
    if (!checked || !checked.ok || !draft) return;
    m.saving = true;
    m.ctl.setError(null);
    renderFoot(m);
    try {
      const body = { draft, fingerprint: checked.fingerprint };
      if (m.mode === "edit") await apiFetch("PUT", modelUrl(m.id), body);
      else await apiFetch("POST", "/api/catalog/models", body);
      if (modal === m) closeModal();
      await deps.refresh();
    } catch (err) {
      if (modal !== m) return;
      m.ctl.setError(err.message);
      if (err.details && Array.isArray(err.details.reasons)) {
        m.lastCheck = null;
        UI.catalogForm.renderReasons(m.reasonsEl, "result", { ok: false, reasons: err.details.reasons }, m.hint);
      }
    } finally {
      if (modal === m) {
        m.saving = false;
        renderFoot(m);
      }
    }
  }

  /** section: the 模型目录 tab panel; modalEl: the catalog modal backdrop (index.html); d: see deps above. */
  function mount(section, modalEl, d) {
    deps = d;
    const slot = (root, name) => root.querySelector(`[data-slot="${name}"]`);
    slots = {
      tbody: slot(section, "catalog-models"),
      tableWrap: slot(section, "catalog-table-wrap"),
      empty: slot(section, "catalog-empty"),
      actionError: slot(section, "catalog-action-error"),
      modal: modalEl,
      title: slot(modalEl, "cm-title"),
      body: slot(modalEl, "cm-body"),
      foot: slot(modalEl, "cm-foot"),
    };
    slot(section, "catalog-new").addEventListener("click", openNew);
    slot(modalEl, "cm-close").addEventListener("click", closeModal);
  }

  window.ColabCatalogEdit = Object.freeze({ mount, update });
})();
