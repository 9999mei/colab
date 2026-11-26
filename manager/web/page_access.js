/* Colab GPU Manager — 局域网访问管理页 switch on the 网关 page (business; classic script, namespace window.ColabPageAccess).
 * Shows StateView.page_access as the manager reports it ({lan_enabled, lan_url}) and sends PUT /api/page-access on
 * change. The switch shows the manager's value only: after a successful request it draws the answer; after any failed
 * request it is redrawn at once from the last state and the page then refreshes from the manager. No rule of its own.
 */
(() => {
  "use strict";

  const { apiFetch } = window.ColabApi;

  let deps = null; // {slot, setVis, showError, refresh}
  let el = null;
  let last = null; // the manager's page_access: from the last state, or the answer of the last successful change
  let busy = false;

  function draw() {
    if (!busy) el.switch.checked = last.lan_enabled; // while a change is in flight the click is shown only as pending
    el.switch.disabled = busy;
    el.switchWrap.classList.toggle("is-disabled", busy);
    if (last.lan_url !== null) el.url.textContent = last.lan_url;
    deps.setVis(el.urlLine, last.lan_url !== null);
    deps.setVis(el.noAddr, last.lan_enabled && last.lan_url === null);
  }

  /** page_access: StateView.page_access of the latest poll. */
  function update(pageAccess) {
    last = pageAccess;
    draw();
  }

  async function onChange() {
    const wanted = el.switch.checked;
    busy = true;
    deps.showError(el.error, "");
    draw();
    let failed = false;
    try {
      last = await apiFetch("PUT", "/api/page-access", { lan_enabled: wanted });
    } catch (err) {
      failed = true;
      deps.showError(el.error, err.message);
    } finally {
      busy = false;
      draw();
      if (failed) deps.refresh();
    }
  }

  /** row: the switch row on the 网关 page (index.html data-slot="pa-row"); d: {slot, setVis, showError, refresh} */
  function mount(row, d) {
    deps = d;
    el = {
      switch: d.slot(row, "pa-switch"),
      switchWrap: d.slot(row, "pa-switch-wrap"),
      urlLine: d.slot(row, "pa-url-line"),
      url: d.slot(row, "pa-url"),
      noAddr: d.slot(row, "pa-no-addr"),
      error: d.slot(row, "pa-error"),
    };
    el.switch.addEventListener("change", onChange);
  }

  window.ColabPageAccess = Object.freeze({ mount, update });
})();
