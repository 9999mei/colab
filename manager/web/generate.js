/* Colab GPU Manager — 生成 page wiring (business; classic script, namespace window.ColabGenerate).
 * Orchestrates ColabUI.genModels / schemaForm / genResult against the 生成 endpoints (mapping §4.3). Holds no parameter
 * rules: availability, reasons, parameters, limits and media addresses all come from the backend. app.js stays the only
 * state poller and calls update(state) after each poll; this module only fetches on selection, submit, stream events,
 * and when an instance's queue counts change.
 * Per browser tab and instance: one stable stream id (sessionStorage) opens the event stream and goes with every submit,
 * and the last submitted prompt id is kept so that after a reload the step display resumes.
 */
(() => {
  "use strict";

  const { apiFetch, apiUpload } = window.ColabApi;
  const UI = window.ColabUI;

  let deps = null; // {labels, fmt, terminalPhases, gotoTab(tab), openDeploy()}
  let slots = null;
  let items = [];
  let selectedKey = null;
  let cur = null; // view of the selected instance; replaced (and its stream closed) when the selection changes
  let gone = null; // {name, reason}: the selected instance disappeared while its job was running
  let uploadSeq = 0;

  const keyOf = (item) => UI.genModels.keyOf(item);
  const base = (key) => {
    const [m, e] = key.split("/");
    return `/api/generate/${encodeURIComponent(m)}/${encodeURIComponent(e)}`;
  };
  const TERMINAL_JOB = new Set(["completed", "failed", "cancelled"]);
  const storeKey = (what, key) => `colab.generate.${what}.${key}`;
  const now = () => Date.now() / 1000;
  const mb = (bytes) => `${(bytes / 2 ** 20).toFixed(1)} MB`;

  function clientId(key) {
    let id = sessionStorage.getItem(storeKey("client", key));
    if (!id) {
      // getRandomValues, not randomUUID: the page may be opened on a plain-HTTP LAN address (not a secure context)
      const bytes = crypto.getRandomValues(new Uint8Array(16));
      id = `g${Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("")}`;
      sessionStorage.setItem(storeKey("client", key), id);
    }
    return id;
  }

  /** Every image / video instance of a machine that has not ended (InstanceView.generate is null for others). */
  function listItems(state) {
    const out = [];
    for (const m of state.machines || []) {
      if (deps.terminalPhases.has(m.phase)) continue;
      for (const inst of m.instances || []) {
        if (inst.generate) out.push({ machine_id: m.id, machine_label: m.label, instance: inst });
      }
    }
    return out;
  }

  function newView(item) {
    return {
      key: keyOf(item),
      name: item.instance.name,
      offered: item.instance.generate.allowed,
      counts: null,
      schema: null,
      form: null,
      jobs: [],
      jobsError: null,
      jobsInFlight: false,
      jobsAgain: false,
      selectedJobId: null,
      own: null, // {promptId, status, createTime, startTime, error, fromStorage}
      progress: null, // {stage, value, max} for the own prompt, from the event stream
      lost: null, // reason: the instance stopped being offered while the own job was active
      uploads: new Map(), // key → {param, state, previewUrl}
      ws: null,
    };
  }

  function dropView(view) {
    if (!view) return;
    if (view.ws) {
      const ws = view.ws;
      view.ws = null;
      ws.close();
    }
    for (const u of view.uploads.values()) if (u.previewUrl) URL.revokeObjectURL(u.previewUrl);
    view.uploads.clear();
  }

  /** The own prompt counts once the instance's job list knows it or the event stream reported on it (a prompt id
   *  remembered from before a reload stays a silent candidate until then). */
  function ownStatus(view) {
    if (!view || !view.own) return null;
    const listed = view.jobs.find((j) => j.id === view.own.promptId);
    return listed && (TERMINAL_JOB.has(listed.status) || !view.own.status) ? listed.status : view.own.status;
  }
  const ownActive = (view) => ["pending", "in_progress"].includes(ownStatus(view));

  /* ---------- state from the poll ---------- */

  function update(state) {
    items = listItems(state);
    if (selectedKey && !items.some((it) => keyOf(it) === selectedKey)) {
      if (ownActive(cur)) gone = { name: cur.name, reason: "机器已结束或不再提供这个模型" };
      dropView(cur);
      cur = null;
      selectedKey = null;
    }
    if (!items.length) {
      renderEmpty();
      return;
    }
    if (!selectedKey) {
      const first = items.find((it) => it.instance.generate.allowed) || items[0];
      select(keyOf(first));
      return;
    }
    const item = items.find((it) => keyOf(it) === selectedKey);
    onInstanceChanged(item);
    render();
  }

  function select(key) {
    if (cur && cur.key === key) return;
    dropView(cur);
    selectedKey = key;
    const item = items.find((it) => keyOf(it) === key);
    cur = newView(item);
    const stored = sessionStorage.getItem(storeKey("prompt", key));
    if (stored) cur.own = { promptId: stored, status: null, createTime: null, startTime: null, error: null, fromStorage: true };
    cur.counts = countsOf(item);
    render();
    loadSchema(cur, item);
    refreshJobs(cur);
    connect(cur);
  }

  const countsOf = (item) => [item.instance.running, item.instance.pending, item.instance.images_done].join("/");

  function onInstanceChanged(item) {
    const inst = item.instance;
    const offered = inst.generate.allowed;
    if (offered !== cur.offered) {
      cur.offered = offered;
      if (!offered) {
        if (ownActive(cur)) cur.lost = inst.generate.reason;
        if (cur.form) cur.form.setDisabled(inst.generate.reason);
        else UI.schemaForm.renderMessage(slots.params, inst.generate.reason, false);
      } else {
        cur.lost = null;
        loadSchema(cur, item);
      }
    }
    const counts = countsOf(item);
    if (counts !== cur.counts) {
      cur.counts = counts;
      refreshJobs(cur);
    }
    if (cur.form) cur.form.setIdleNote((inst.running || 0) + (inst.pending || 0) > 0 ? "可以继续提交，新任务排在队尾" : "结果显示在右侧");
    if (!cur.ws) connect(cur); // a dropped stream reconnects on the next poll with the same stream id
  }

  /* ---------- schema / form ---------- */

  async function loadSchema(view, item) {
    view.schema = null;
    view.form = null;
    if (!item.instance.generate.allowed) {
      UI.schemaForm.renderMessage(slots.params, item.instance.generate.reason, false);
      return;
    }
    UI.schemaForm.renderMessage(slots.params, "正在读取参数…", false);
    try {
      const schema = await apiFetch("GET", `${base(view.key)}/schema`);
      if (cur !== view) return;
      view.schema = schema;
      view.form = UI.schemaForm.create(slots.params, { schema, disabledReason: view.offered ? null : item.instance.generate.reason, labels: deps.labels }, {
        onAddFiles: (param, files) => addFiles(view, param, files),
        onRemoveMedia: (_param, key) => removeUpload(view, key),
        onSubmit: () => submit(view),
        onChange: () => {},
      });
      syncSubmitBlock(view);
      renderResult();
    } catch (err) {
      if (cur !== view) return;
      UI.schemaForm.renderMessage(slots.params, err.message, err.code !== "not_offered");
    }
  }

  function addFiles(view, param, files) {
    const limit = view.schema.max_upload_bytes;
    for (const file of files) {
      const key = `u${++uploadSeq}`;
      if (limit != null && file.size > limit) {
        view.form.addMedia(param, { key, fileName: file.name, previewUrl: null, state: "failed", name: null, error: `${mb(file.size)}，超过这个模型的上传上限 ${mb(limit)}` });
        view.uploads.set(key, { param, state: "failed", previewUrl: null });
        continue;
      }
      const previewUrl = file.type.startsWith("image/") ? URL.createObjectURL(file) : null;
      view.uploads.set(key, { param, state: "uploading", previewUrl });
      view.form.addMedia(param, { key, fileName: file.name, previewUrl, state: "uploading", name: null, error: null });
      apiUpload(`${base(view.key)}/upload`, "image", file).then(
        (res) => finishUpload(view, param, key, { state: "done", name: res.name }),
        (err) => finishUpload(view, param, key, { state: "failed", error: err.message })
      );
    }
    syncSubmitBlock(view);
  }

  function finishUpload(view, param, key, patch) {
    const u = view.uploads.get(key);
    if (cur !== view || !u) return;
    u.state = patch.state;
    view.form.updateMedia(param, key, patch);
    syncSubmitBlock(view);
  }

  function removeUpload(view, key) {
    const u = view.uploads.get(key);
    if (u && u.previewUrl) URL.revokeObjectURL(u.previewUrl);
    view.uploads.delete(key);
    syncSubmitBlock(view);
  }

  /** Files still uploading or failed are not part of the submitted values, so 生成 waits until they are done or removed. */
  function syncSubmitBlock(view) {
    if (!view.form) return;
    const states = [...view.uploads.values()].map((u) => u.state);
    view.form.setSubmitBlocked(states.includes("uploading") ? "等待文件上传完成" : states.includes("failed") ? "先移除上传失败的文件" : null);
  }

  async function submit(view) {
    const params = view.form.getValues();
    view.form.setBusy(true);
    view.form.setReasons([]);
    connect(view); // the stream is open under this tab's id before the prompt that names it
    try {
      const res = await apiFetch("POST", `${base(view.key)}/jobs`, { client_id: clientId(view.key), params });
      if (cur !== view) return;
      view.own = { promptId: res.prompt_id, status: "pending", createTime: now(), startTime: null, error: null, fromStorage: false };
      view.progress = null;
      view.selectedJobId = null;
      sessionStorage.setItem(storeKey("prompt", view.key), res.prompt_id);
      refreshJobs(view);
    } catch (err) {
      if (cur !== view) return;
      const reasons = err.details && Array.isArray(err.details.reasons) ? err.details.reasons : [];
      view.form.setReasons([err.message, ...reasons]);
    } finally {
      if (cur === view) {
        view.form.setBusy(false);
        renderResult();
      }
    }
  }

  /* ---------- job list ---------- */

  async function refreshJobs(view) {
    if (view.jobsInFlight) {
      view.jobsAgain = true;
      return;
    }
    view.jobsInFlight = true;
    try {
      const res = await apiFetch("GET", `${base(view.key)}/jobs`);
      if (cur !== view) return;
      view.jobs = res.jobs;
      view.jobsError = null;
    } catch (err) {
      if (cur !== view) return;
      view.jobsError = err.message;
    } finally {
      view.jobsInFlight = false;
      if (cur === view) {
        renderResult();
        renderRecent();
        if (view.jobsAgain) {
          view.jobsAgain = false;
          refreshJobs(view);
        }
      }
    }
  }

  /* ---------- event stream (raw ComfyUI frames) ---------- */

  function connect(view) {
    if (view.ws) return;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}${base(view.key)}/ws?clientId=${encodeURIComponent(clientId(view.key))}`);
    view.ws = ws;
    ws.addEventListener("message", (ev) => {
      if (cur !== view || view.ws !== ws || typeof ev.data !== "string") return;
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (_err) {
        return; // previews and other non-JSON frames carry nothing this page shows
      }
      onEvent(view, msg);
    });
    ws.addEventListener("close", () => {
      if (view.ws === ws) view.ws = null;
    });
  }

  function onEvent(view, msg) {
    const d = msg.data || {};
    const own = view.own && d.prompt_id && d.prompt_id === view.own.promptId ? view.own : null;
    const stageOf = (node) => (view.schema && node != null && Object.prototype.hasOwnProperty.call(view.schema.node_stages, node) ? view.schema.node_stages[node] : null);
    switch (msg.type) {
      case "execution_start":
        if (own) {
          own.status = "in_progress";
          own.startTime = now();
        }
        break;
      case "executing":
        if (d.node == null) {
          refreshJobs(view);
        } else if (own) {
          own.status = "in_progress";
          const stage = stageOf(d.node);
          view.progress = { stage: stage != null ? stage : view.progress ? view.progress.stage : null, value: null, max: null };
        }
        break;
      case "progress":
        if (own) {
          const stage = stageOf(d.node);
          view.progress = { stage: stage != null ? stage : view.progress ? view.progress.stage : null, value: d.value, max: d.max };
        }
        break;
      case "execution_success":
        if (own) own.status = "completed";
        refreshJobs(view);
        break;
      case "execution_error":
        if (own) {
          own.status = "failed";
          own.error = d.exception_message || null;
        }
        refreshJobs(view);
        break;
      case "execution_interrupted":
        if (own) own.status = "cancelled";
        refreshJobs(view);
        break;
      case "status":
        refreshJobs(view);
        return;
      default:
        return;
    }
    renderResult();
  }

  /* ---------- rendering ---------- */

  /** The own prompt: the instance's job entry once it is final, otherwise what the event stream reported. */
  function ownJob(view) {
    const o = view.own;
    const listed = view.jobs.find((j) => j.id === o.promptId) || null;
    if (listed && (TERMINAL_JOB.has(listed.status) || !o.status)) return listed;
    return {
      id: o.promptId,
      status: o.status || "pending",
      ahead: listed ? listed.ahead : null,
      create_time: listed ? listed.create_time : o.createTime,
      start_time: listed && listed.start_time != null ? listed.start_time : o.startTime,
      end_time: null,
      error: o.error,
      media: null,
    };
  }

  function resultView(view) {
    const stages = view.schema ? view.schema.stages : [];
    if (view.lost) return { job: ownStatus(view) ? ownJob(view) : null, stages, progress: null, foreign: false, lostReason: view.lost };
    const picked = view.selectedJobId ? view.jobs.find((j) => j.id === view.selectedJobId) : null;
    if (picked) return { job: picked, stages, progress: null, foreign: false, lostReason: null };
    if (ownStatus(view)) {
      const job = ownJob(view);
      return { job, stages, progress: job.status === "in_progress" ? view.progress : null, foreign: false, lostReason: null };
    }
    const active = view.jobs.find((j) => j.status === "in_progress") || view.jobs.find((j) => j.status === "pending") || null;
    return { job: active, stages, progress: null, foreign: Boolean(active), lostReason: null };
  }

  function renderEmpty() {
    slots.split.hidden = true;
    slots.empty.hidden = false;
    UI.genModels.renderEmpty(slots.empty, { onDeploy: () => deps.openDeploy(), onPresets: () => deps.gotoTab("presets") });
    renderNotice();
  }

  function render() {
    slots.empty.hidden = true;
    slots.split.hidden = false;
    UI.genModels.renderPanel(slots.models, { items, selectedKey, page: { protocol: location.protocol, hostname: location.hostname }, labels: deps.labels }, {
      onSelect: (key) => {
        gone = null;
        select(key);
      },
    });
    renderNotice();
    renderResult();
    renderRecent();
  }

  function renderNotice() {
    const notice = cur && cur.lost ? { name: cur.name, reason: cur.lost } : gone;
    slots.notice.replaceChildren();
    if (!notice) return;
    const stack = document.createElement("div");
    stack.className = "notice-stack";
    stack.appendChild(UI.genResult.lostNotice(notice.name, notice.reason, { onGotoRunning: () => deps.gotoTab("running"), onDeploy: () => deps.openDeploy() }));
    slots.notice.appendChild(stack);
  }

  function renderResult() {
    if (!cur) return;
    UI.genResult.renderResult(slots.result, resultView(cur), { labels: deps.labels, fmt: deps.fmt, now: now() });
  }

  function renderRecent() {
    if (!cur) return;
    const view = cur;
    UI.genResult.renderRecent(slots.recent, view.jobs, view.selectedJobId, { labels: deps.labels, fmt: deps.fmt }, {
      onSelect: (id) => {
        view.selectedJobId = id;
        renderResult();
        renderRecent();
      },
    }, view.jobsError);
  }

  /** section: the 生成 tab panel (index.html); d: {labels, fmt, terminalPhases, gotoTab, openDeploy} */
  function mount(section, d) {
    deps = d;
    const slot = (name) => section.querySelector(`[data-slot="${name}"]`);
    slots = { notice: slot("gen-notice"), empty: slot("gen-empty"), split: slot("gen-split"), models: slot("gen-models"), params: slot("gen-params"), result: slot("gen-result"), recent: slot("gen-recent") };
  }

  window.ColabGenerate = Object.freeze({ mount, update });
})();
