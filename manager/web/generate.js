/* Colab GPU Manager — 生成 page (business; classic script, namespace window.ColabGenerate). UI standard:
 * design/ui-v5-b-composer.html. The only place of the page that calls the 生成 and 本机 ComfyUI endpoints
 * (plan L2.4); the ColabUI.gen* / schemaForm pieces only draw what this module hands them.
 * Targets: the local ComfyUI's models (state.local_comfy.models, key "local/<model>") and every image / video
 * instance of a machine that has not ended (key "<machine>/<entry>"); the route is /api/generate/{m}/{e}.
 * Availability, reasons, parameters, limits, modes, sizes and media addresses all come from the manager; app.js
 * stays the only state poller and calls update(state) after each poll. The composer is built once per schema and
 * only updated in place, so a poll never replaces a file input or a value being edited.
 * Per browser tab and target: one stable stream id (sessionStorage) opens the event stream and goes with every
 * submit; the last submitted prompt id is kept so that after a reload its progress resumes.
 */
(() => {
  "use strict";

  const { apiFetch, apiUpload } = window.ColabApi;
  const { h } = window.ColabDom;
  const UI = window.ColabUI;
  const { icon } = UI.genIcons;
  const Paint = UI.genPainter;
  const View = window.ColabGenerateView;
  const { gpuText, vramData } = window.ColabGenerateGpu;

  const TERMINAL = new Set(["completed", "failed", "cancelled"]);
  const ACTIVE = new Set(["pending", "in_progress"]);
  const PREVIEW_MS = 250;
  let deps = null; // {labels: {instanceState, mediaDone, jobStatus, mediaKind, modelKind}, fmt, terminalPhases, gotoTab, openDeploy, refresh}
  let el = null; // slots of the 生成 section
  let pop = null;
  let toast = null;
  let confirmBox = null;
  let sheet = null;
  let seq = 0;
  const S = {
    state: null,
    targets: { local: [], cloud: [] },
    conn: sessionStorage.getItem("colab.generate.conn"),
    sel: { local: sessionStorage.getItem("colab.generate.sel.local"), cloud: sessionStorage.getItem("colab.generate.sel.cloud") },
    cur: null,
    view: "image",
    paint: null, // {painter, snapshot, bar, preview}
    maskShown: true,
    draft: null, // 本机设置 being edited
    // the local runtime as this page drove it: {busy: "starting" | "stopping" while that request is out, started: it
    // started it and the connection still says "connecting" (shown as 启动中)} | null
    power: null,
    schemas: new Map(), // target key → schema (labels for the settings sheet)
  };

  const now = () => Date.now() / 1000;
  const own = Object.prototype.hasOwnProperty;
  const routeOf = (t) => `/api/generate/${encodeURIComponent(t.m)}/${encodeURIComponent(t.e)}`;
  const storeKey = (what, key) => `colab.generate.${what}.${key}`;
  const mb = (bytes) => `${(bytes / 2 ** 20).toFixed(1)} MB`;
  const paramOf = (v, name) => v.schema.params.find((p) => p.name === name) || null;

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

  /* ==================== targets ==================== */

  function targetsOf(state) {
    const local = state.local_comfy.models.map((m) => ({
      key: `local/${m.entry_id}`, conn: "local", m: "local", e: m.entry_id, name: m.name, served: m.served_name, kind: m.kind,
      offered: m.generate.allowed, reason: m.generate.reason, model: m,
    }));
    const cloud = [];
    for (const mach of state.machines || []) {
      if (deps.terminalPhases.has(mach.phase)) continue;
      for (const inst of mach.instances || []) {
        if (!inst.generate) continue;
        cloud.push({
          key: `${mach.id}/${inst.entry_id}`, conn: "cloud", m: mach.id, e: inst.entry_id, name: inst.name, served: inst.served_name, kind: inst.kind,
          offered: inst.generate.allowed, reason: inst.generate.reason, inst, machine: mach,
        });
      }
    }
    return { local, cloud };
  }

  function countsOf(t) {
    if (t.conn === "local") {
      const L = S.state.local_comfy;
      return `${L.running}/${L.pending}`;
    }
    return `${t.inst.running}/${t.inst.pending}/${t.inst.images_done}`;
  }

  /** The local files a model's roles resolve to: when they change, the schema's requirement reasons change too. */
  const weightsKey = (t) => (t.conn === "local" ? JSON.stringify(t.model.weights.map((w) => [w.role, w.current])) : "");

  function update(state) {
    S.state = state;
    if (S.power && !S.power.busy && state.local_comfy.status !== "connecting") S.power = null; // started: it answered, or not
    S.targets = targetsOf(state);
    if (!S.conn) S.conn = state.local_comfy.enabled || !S.targets.cloud.length ? "local" : "cloud";
    syncTarget();
    render();
    if (S.draft) renderSettings();
  }

  function syncTarget() {
    const list = S.targets[S.conn];
    const t = list.find((x) => x.key === S.sel[S.conn]) || list.find((x) => x.offered) || list[0] || null;
    if (!t) {
      dropView(S.cur);
      S.cur = null;
      return;
    }
    if (!S.cur || S.cur.key !== t.key) {
      select(t);
      return;
    }
    const v = S.cur;
    v.t = t;
    if (t.offered !== v.offered) {
      // not offered for a while (e.g. re-probed after 本机设置 is saved): the composer is only hidden, so what was
      // typed and uploaded stays; once it is back its schema is read again (requirement reasons may have changed)
      v.offered = t.offered;
      if (t.offered) {
        if (v.form) reloadSchema(v);
        else loadSchema(v);
        connect(v);
        refreshJobs(v);
      } else if (S.paint) endPaint(false);
    }
    const counts = countsOf(t);
    if (counts !== v.counts) {
      v.counts = counts;
      if (v.offered) refreshJobs(v);
    }
    const weights = weightsKey(t);
    if (weights !== v.weights) {
      v.weights = weights;
      if (v.offered && v.form) reloadSchema(v);
    }
    if (v.offered && !v.ws) connect(v); // a dropped stream reconnects on the next poll with the same stream id
  }

  function newView(t) {
    return {
      key: t.key, t, base: routeOf(t), offered: t.offered, counts: countsOf(t), weights: weightsKey(t),
      schema: null, schemaError: null, roles: null, form: null, pushed: {},
      media: new Map(), mask: null, flash: null, basis: null, prevPrompt: null, errors: [], submitting: false,
      imageKey: null, // the item of image 1's tray the stage's image view shows (null: item 1)
      preview: { seq: 0, timer: 0, data: null, error: null },
      jobs: [], jobsLoaded: false, jobsError: null, jobsInFlight: false, jobsAgain: false, jobsReq: 0, details: new Map(), deleteReport: null,
      own: null, progress: new Map(), ws: null, jobId: null,
      hist: { mode: "all", status: null, sel: null, pick: new Set() },
    };
  }

  function dropView(v) {
    if (!v) return;
    if (S.paint) endPaint(false);
    clearTimeout(v.preview.timer);
    if (v.ws) {
      const ws = v.ws;
      v.ws = null;
      ws.close();
    }
    for (const items of v.media.values()) for (const it of items) if (it.revoke) URL.revokeObjectURL(it.url);
    View.dropPainter();
  }

  function select(t) {
    dropView(S.cur);
    pop.close();
    S.sel[S.conn] = t.key;
    sessionStorage.setItem(`colab.generate.sel.${S.conn}`, t.key);
    const v = newView(t);
    S.cur = v;
    const stored = sessionStorage.getItem(storeKey("prompt", t.key));
    if (stored) v.own = { promptId: stored, status: null, error: null, since: 0 };
    if (t.offered) {
      loadSchema(v);
      refreshJobs(v);
      connect(v);
    }
  }

  function setConn(conn) {
    if (S.conn === conn) return;
    S.conn = conn;
    sessionStorage.setItem("colab.generate.conn", conn);
    syncTarget();
    render();
  }

  function pickTarget(key) {
    pop.close();
    S.sel[S.conn] = key;
    syncTarget();
    render();
  }

  /* ==================== schema and composer ==================== */

  function rolesOf(schema) {
    const L = UI.schemaForm.layout(schema.params);
    // the seed input (ParamView.seed): its `min` means random; a schema without one has no seed choice
    const seed = schema.params.find((p) => p.seed) || null;
    // the sampling-steps input (ParamView.steps): its `min` (0) asks for the automatic choice, the record's `steps` is what ran
    const steps = schema.params.find((p) => p.steps) || null;
    return { text: L.text, mask: L.mask, primary: L.primary, seed, steps, media: schema.params.filter((p) => p.type === "media" && p.media.kind !== "mask") };
  }

  async function loadSchema(v) {
    v.schema = null;
    v.form = null;
    v.schemaError = null;
    render();
    try {
      const schema = await apiFetch("GET", `${v.base}/schema`);
      if (S.cur !== v) return;
      v.schema = schema;
      v.roles = rolesOf(schema);
      S.schemas.set(v.key, schema);
      buildForm(v);
    } catch (err) {
      if (S.cur !== v) return;
      v.schemaError = err.message;
    }
    render();
  }

  /** The parameters without their requirement reasons: equal shapes keep the composer and its values. */
  const shapeOf = (schema) => JSON.stringify(schema.params.map((p) => ({ ...p, requires: (p.requires || []).map((r) => ({ ...r, reason: null })) })));

  /** Re-reads the schema (requirement reasons changed); the composer is rebuilt only if the parameters changed. */
  async function reloadSchema(v) {
    try {
      const schema = await apiFetch("GET", `${v.base}/schema`);
      if (S.cur !== v || !v.form) return;
      const same = shapeOf(schema) === shapeOf(v.schema);
      v.schema = schema;
      v.roles = rolesOf(schema);
      S.schemas.set(v.key, schema);
      if (!same) buildForm(v);
      pushForm(v);
      schedulePreview(v);
      render();
    } catch (err) {
      if (S.cur === v) toast(`重新读取参数失败：${err.message}`, "warn");
    }
  }

  function buildForm(v) {
    v.media = new Map(v.roles.media.map((p) => [p.name, []]));
    v.pushed = {};
    v.form = UI.schemaForm.create(el.composerForm, { schema: v.schema, pop }, {
      onChange: () => formChanged(v),
      onAddFiles: (param, files) => addFiles(v, param, files),
      onRemoveMedia: (param, key) => removeMedia(v, param, key),
      onMoveMedia: (param, key, to) => moveMedia(v, param, key, to),
      onMaskStart: () => startPaint(),
      onMaskClear: () => clearMask(v),
      onMaskBack: () => View.showImage(v, null),
      onShowMedia: (param, key) => View.showImage(v, key),
      onSubmit: () => submit(v),
      onSeedMode: (mode) => setSeedMode(v, mode),
      onBasisClose: () => {
        v.basis = null;
        pushForm(v);
      },
      onUsePrev: () => {
        v.form.setValues({ [v.roles.text.name]: v.prevPrompt });
        formChanged(v);
      },
      onFlashClose: () => {
        v.flash = null;
        pushForm(v);
      },
      onOpenSettings: () => openSettings(),
    });
    if (S.view === "image" && !v.roles.primary) S.view = "result";
    pushForm(v);
    schedulePreview(v);
  }

  function formChanged(v) {
    pushForm(v);
    schedulePreview(v);
    View.renderStage();
  }

  /** The first requirement of a bool that applies with the current media and is unavailable here, or null. */
  function blockedReason(p, countOf) {
    for (const r of p.requires || []) {
      if (!r.reason) continue;
      if (r.media_param != null && r.media_present != null && countOf(r.media_param) > 0 !== r.media_present) continue;
      return r.reason;
    }
    return null;
  }
  const liveCount = (v) => (name) => (v.media.get(name) || []).filter((it) => it.state !== "failed").length;

  function blockedMap(v) {
    const out = {};
    for (const p of v.schema.params) {
      if (p.type !== "bool") continue;
      const reason = blockedReason(p, liveCount(v));
      out[p.name] = reason ? { reason, settings: v.t.conn === "local" } : null;
    }
    return out;
  }

  /** Params the current mode does not use, as the manager's preview says (none while it has not answered). */
  const ignoredOf = (v) => new Set((v.preview.data && v.preview.data.ignored) || []);

  function maskAvailability(v) {
    const p = v.roles.primary;
    const i1 = v.media.get(p.name)[0];
    if (!i1) return { ok: false, why: `先放入${p.label}` };
    if (ignoredOf(v).has(v.roles.mask.name)) {
      const mode = v.preview.data.mode_label ? `「${v.preview.data.mode_label}」` : "";
      return { ok: false, why: `当前模式${mode}不使用${v.roles.mask.label}${v.mask ? "；已保留，换回能用它的模式后生效" : ""}` };
    }
    // the mask is drawn on image 1: while the stage shows another image, the way back is offered with the reason
    const on = S.view === "image" ? stageImage(v) : null;
    if (on && on.index > 0) return { ok: false, why: `${v.roles.mask.label}只能画在图1 上，舞台现在显示的是图${on.index + 1}`, back: true };
    if (i1.state === "uploading") return { ok: false, why: "等图1 上传完成" };
    if (i1.state === "failed") return { ok: false, why: "图1 上传失败，移除后重新添加" };
    if (!i1.img) return { ok: false, why: "正在读取图1" };
    return { ok: true, why: null };
  }

  function submitState(v) {
    if (S.paint) return { disabled: true, note: "先在画布上点「确定」或「取消」结束绘制", tone: "info" };
    const items = [...v.media.values()].flat();
    if (items.some((it) => it.state === "uploading")) return { disabled: true, note: "等待文件上传完成", tone: "info" };
    if (v.mask && v.mask.state === "uploading") return { disabled: true, note: "等待遮罩上传完成", tone: "info" };
    if (items.some((it) => it.state === "failed")) return { disabled: true, note: "先移除上传失败的文件", tone: "danger" };
    if (v.mask && v.mask.state === "failed") return { disabled: true, note: "遮罩不可用：先清除或重新绘制", tone: "danger" };
    if (v.submitting) return { busy: true, note: "", tone: "" };
    if (v.jobs.some((j) => ACTIVE.has(j.status))) return { note: "可以继续提交，新任务排在队尾", tone: "info" };
    return { note: "", tone: "" };
  }

  function seedModeOf(v) {
    const value = v.form.getValues()[v.roles.seed.name];
    if (value === v.basis.seed) return "keep";
    return value === v.roles.seed.min ? "random" : null;
  }

  function basisView(v) {
    const b = v.basis;
    if (!b) return null;
    if (b.kind === "continue") return { kind: "continue", no: View.idText(b.id), dropped: b.dropped };
    const blocked = blockedMap(v);
    const lost = b.wanted.filter((name) => blocked[name]).map((name) => paramOf(v, name).label);
    return { kind: "reuse", no: View.idText(b.id), seed: v.roles.seed ? b.seed : null, seedMode: v.roles.seed ? seedModeOf(v) : null, lost };
  }

  /** A tray's items for the composer. With 2+ items (uploading and failed ones count) and a tag format the schema
   *  declares for the param, each item carries the text that names it in the prompt. */
  function trayItems(p, items) {
    const tagged = Boolean(p.media.tag) && items.length >= 2;
    return items.map((it, i) => ({ key: it.key, fileName: it.fileName, thumb: it.kind === "image" ? it.url : null, state: it.state, pct: it.pct, error: it.error, w: it.w, h: it.h, stored: it.stored, note: it.note, tag: tagged ? p.media.tag.replace("{n}", String(i + 1)) : null }));
  }

  /** Whether item 1 of media param `p` is the base: the preview says this run makes the picture on it, and the tray
   *  holds 2+ items (one rule for the 底图 mark, its ring and the stage's badge). */
  function baseMarked(v, p) {
    return Boolean(v.preview.data && v.preview.data.base === p.name) && v.media.get(p.name).length >= 2;
  }

  /** The item of image 1's tray the stage's image view shows: the one asked for (v.imageKey), or item 1 — also once
   *  that one has left the tray. {item, index} | null (an empty tray). */
  function stageImage(v) {
    const items = v.media.get(v.roles.primary.name);
    const at = items.findIndex((it) => it.key === v.imageKey);
    const index = at < 0 ? 0 : at;
    return items[index] ? { item: items[index], index } : null;
  }

  /** Pushes a piece of state into the composer only when it changed (a redraw never interrupts a drag or a focus). */
  function pushOnce(v, name, data, apply) {
    const key = JSON.stringify(data);
    if (v.pushed[name] === key) return;
    v.pushed[name] = key;
    apply(data);
  }

  function pushForm(v) {
    if (!v.form || S.cur !== v) return;
    for (const p of v.roles.media) {
      // the item the stage shows: only image 1's tray, and only while the stage is on its image view
      const on = p === v.roles.primary && S.view === "image" ? stageImage(v) : null;
      const mark = { base: baseMarked(v, p), shown: on ? on.item.key : null };
      pushOnce(v, `media:${p.name}`, { items: trayItems(p, v.media.get(p.name)), mark }, (d) => v.form.setMedia(p.name, d.items, d.mark));
    }
    if (v.roles.mask) {
      const st = maskAvailability(v);
      const m = v.mask;
      pushOnce(v, "mask", { available: st.ok, reason: st.why, back: Boolean(st.back), mask: m ? { thumb: m.thumb, cover: m.cover, state: m.state, error: m.error } : null }, (d) => v.form.setMask(d));
    }
    pushOnce(v, "blocked", blockedMap(v), (d) => v.form.setBlocked(d));
    pushOnce(v, "flash", v.flash, (d) => v.form.setFlash(d));
    pushOnce(v, "basis", basisView(v), (d) => v.form.setBasis(d));
    pushOnce(v, "prev", v.prevPrompt, (d) => v.form.setPrev(d));
    pushOnce(v, "submit", submitState(v), (d) => v.form.setSubmit(d));
    pushOnce(v, "errors", v.errors, (d) => v.form.setErrors(d));
    pushOnce(v, "dim", Boolean(S.paint), (d) => v.form.setDim(d));
    const d = v.preview.data;
    pushOnce(v, "ignored", { names: [...ignoredOf(v)], modeLabel: d && d.mode_label }, (x) => v.form.setIgnored(x));
    pushOnce(v, "summary", { modeKey: d && d.mode, modeLabel: d && d.mode_label, text: d && d.summary, warn: v.preview.error }, (x) => v.form.setSummary(x));
  }

  function setSeedMode(v, mode) {
    v.form.setValues({ [v.roles.seed.name]: mode === "keep" ? v.basis.seed : v.roles.seed.min });
    formChanged(v);
  }

  /* ==================== parameters, preview, submit ==================== */

  /** What 生成 submits: every entry input; a bool whose requirement is unavailable here goes as false. */
  function paramsOf(v) {
    const out = v.form.getValues();
    for (const p of v.schema.params) if (p.type === "bool" && blockedReason(p, liveCount(v))) out[p.name] = false;
    for (const p of v.roles.media) out[p.name] = v.media.get(p.name).filter((it) => it.state === "done").map((it) => it.name);
    if (v.roles.mask) out[v.roles.mask.name] = v.mask && v.mask.state === "done" ? [v.mask.name] : [];
    return out;
  }

  /** The preview's parameters: like a submit, but a file still uploading counts with its own file name. */
  function previewParams(v) {
    const out = paramsOf(v);
    for (const p of v.roles.media) out[p.name] = v.media.get(p.name).filter((it) => it.state !== "failed").map((it) => it.name || it.fileName);
    if (v.roles.mask && v.mask && v.mask.state !== "failed") out[v.roles.mask.name] = [v.mask.name || "mask.png"];
    return out;
  }

  /** Known pixel sizes per image parameter, in order (a prefix: sizes stop at the first item not read yet). */
  function mediaSizes(v) {
    const out = {};
    for (const p of v.roles.media) {
      if (p.media.kind !== "image") continue;
      const sizes = [];
      for (const it of v.media.get(p.name)) {
        if (it.state === "failed") continue;
        if (!it.w) break;
        sizes.push([it.w, it.h]);
      }
      if (sizes.length) out[p.name] = sizes;
    }
    if (v.roles.mask && v.mask && v.mask.state !== "failed") {
      const i1 = v.media.get(v.roles.primary.name)[0];
      if (i1 && i1.w) out[v.roles.mask.name] = [[i1.w, i1.h]];
    }
    return out;
  }

  function schedulePreview(v) {
    clearTimeout(v.preview.timer);
    v.preview.timer = setTimeout(() => runPreview(v), PREVIEW_MS);
  }

  async function runPreview(v) {
    if (!v.form || S.cur !== v) return;
    const mine = ++v.preview.seq;
    try {
      const res = await apiFetch("POST", `${v.base}/preview`, { params: previewParams(v), media_sizes: mediaSizes(v) });
      if (S.cur !== v || mine !== v.preview.seq) return;
      v.preview.data = res;
      v.preview.error = null;
    } catch (err) {
      if (S.cur !== v || mine !== v.preview.seq) return;
      v.preview.data = null;
      // invalid_request: the manager says these parameters cannot run as they are; anything else: no answer
      v.preview.error = err.code === "invalid_request" ? err.message : `模式摘要读取失败：${err.message}`;
    }
    pushForm(v);
    View.renderStage(); // the mask tools and overlay follow what the mode uses
  }

  const rejectLines = (err) => [err.message, ...(err.details && Array.isArray(err.details.reasons) ? err.details.reasons : [])];

  async function postJob(v, params, sourceId) {
    connect(v); // the stream is open under this tab's id before the prompt that names it
    const body = { client_id: clientId(v.key), params };
    if (sourceId) body.source_id = sourceId;
    const res = await apiFetch("POST", `${v.base}/jobs`, body);
    if (S.cur !== v) return res;
    v.own = { promptId: res.prompt_id, status: "pending", error: null, since: v.jobsReq }; // lists asked after this one must have it
    sessionStorage.setItem(storeKey("prompt", v.key), res.prompt_id);
    v.jobId = res.prompt_id;
    if (!S.paint) S.view = "result";
    refreshJobs(v);
    return res;
  }

  async function submit(v) {
    const st = submitState(v);
    if (st.disabled || st.busy) return;
    v.submitting = true;
    v.errors = [];
    pushForm(v);
    try {
      await postJob(v, paramsOf(v), v.basis ? v.basis.id : null);
    } catch (err) {
      if (S.cur === v) v.errors = rejectLines(err);
    } finally {
      v.submitting = false;
      if (S.cur === v) render();
    }
  }

  /* ==================== media ==================== */

  function loadImage(v, it) {
    const img = new Image();
    img.onload = () => {
      it.img = img;
      it.w = img.naturalWidth;
      it.h = img.naturalHeight;
      if (S.cur === v) mediaUpdated(v);
    };
    img.onerror = () => {
      if (it.state === "failed") return;
      it.state = "failed";
      it.error = "无法读取这张图片";
      if (S.cur === v) mediaUpdated(v);
    };
    img.src = it.url;
  }

  function mediaUpdated(v) {
    pushForm(v);
    schedulePreview(v);
    View.renderStage();
  }

  function newItem(kind, o) {
    return { key: `m${++seq}`, kind, fileName: o.fileName, note: o.note || null, url: o.url || null, revoke: false, state: o.state || "uploading", pct: 0, error: o.error || null, name: o.name || null, w: 0, h: 0, img: null, stored: Boolean(o.stored) };
  }

  /** A file already on the ComfyUI (a record's reference image or output): no upload. ref: {spec, url} */
  function storedItem(v, kind, ref, note) {
    const it = newItem(kind, { fileName: ref.spec, note, url: ref.url, name: ref.spec, state: "done", stored: true });
    if (kind === "image") loadImage(v, it);
    return it;
  }

  function addFiles(v, param, files) {
    const p = paramOf(v, param);
    const items = v.media.get(param);
    const room = Math.max(0, p.media.max - items.length);
    if (files.length > room) toast(`${p.label}最多 ${p.media.max} 个，${files.length - room} 个没有添加`, "warn");
    const limit = v.schema.max_upload_bytes;
    const noun = deps.labels.mediaKind[p.media.kind] || p.media.kind;
    for (const file of files.slice(0, room)) {
      const it = newItem(p.media.kind, { fileName: file.name || `粘贴的${noun}` });
      items.push(it);
      if (!(file.type || "").startsWith(`${p.media.kind}/`)) {
        it.state = "failed";
        it.error = `不是${noun}文件（${file.type || "未知类型"}）`;
        continue;
      }
      if (limit != null && file.size > limit) {
        it.state = "failed";
        it.error = `${mb(file.size)}，超过这个模型的上传上限 ${mb(limit)}`;
        continue;
      }
      it.url = URL.createObjectURL(file);
      it.revoke = true;
      if (p.media.kind === "image") loadImage(v, it);
      upload(v, it, file);
    }
    mediaChanged(v, param, "add");
  }

  function upload(v, it, file) {
    apiUpload(`${v.base}/upload`, "image", file, (pct) => {
      it.pct = pct;
      if (S.cur === v) pushForm(v);
    }).then(
      (res) => {
        it.state = "done";
        it.name = res.name;
        if (S.cur === v) mediaUpdated(v);
      },
      (err) => {
        it.state = "failed";
        it.error = err.message;
        if (S.cur === v) mediaUpdated(v);
      }
    );
  }

  function removeMedia(v, param, key) {
    const items = v.media.get(param);
    const i = items.findIndex((it) => it.key === key);
    if (i < 0) return;
    if (items[i].revoke) URL.revokeObjectURL(items[i].url);
    items.splice(i, 1);
    mediaChanged(v, param, "remove");
  }

  function moveMedia(v, param, key, to) {
    const items = v.media.get(param);
    const from = items.findIndex((it) => it.key === key);
    if (from < 0 || to < 0 || to >= items.length || from === to) return;
    items.splice(to, 0, items.splice(from, 1)[0]);
    mediaChanged(v, param, "reorder");
  }

  function mediaChanged(v, param, cause) {
    const primary = v.roles.primary;
    if (S.paint && primary && param === primary.name) endPaint(false); // image 1 may change under the painter
    if (v.mask && primary && param === primary.name) {
      const first = v.media.get(param)[0];
      if (!first || first.key !== v.mask.imgKey) {
        v.mask = null;
        v.flash = cause === "remove" ? "图1 已移除，遮罩已清除" : "图1 已更换，遮罩已清除";
      }
    }
    const shown = shownJob(v);
    if (cause === "add" && primary && param === primary.name && S.view !== "history" && !S.paint && !(shown && shown.status === "in_progress")) S.view = "image";
    mediaUpdated(v);
  }

  /* ==================== mask painting ==================== */

  function startPaint() {
    const v = S.cur;
    if (!v || !v.form || S.paint || !v.roles.mask || !maskAvailability(v).ok) return;
    v.imageKey = null; // the mask is painted on image 1
    S.view = "image";
    pop.close();
    View.renderStage();
    const painter = View.painter();
    if (!painter) return;
    const bar = UI.genResult.paintBar({
      onTool: (t) => {
        painter.setTool(t);
        syncPaint();
      },
      onSize: (px) => {
        painter.setSize(px);
        syncPaint();
      },
      onUndo: () => painter.undo(),
      onClear: () => painter.clear(),
      onInvert: () => painter.invert(),
      onEye: () => {
        S.maskShown = !S.maskShown;
        painter.setMaskVisible(S.maskShown);
        syncPaint();
      },
      onCancel: () => endPaint(false),
      onOk: () => endPaint(true),
    });
    S.paint = { painter, snapshot: painter.getOps(), bar, preview: "" };
    S.maskShown = true;
    painter.setMaskVisible(true);
    painter.setEnabled(true);
    syncPaint();
    render();
  }

  function syncPaint() {
    const P = S.paint;
    if (!P) return;
    const p = P.painter;
    P.preview = Paint.scaledURL(Paint.exportMask(p.maskCanvas), 120);
    P.bar.update({ tool: p.tool, size: p.size, max: p.maxSize, dot: Math.max(4, Math.min(18, Math.round(p.size * p.scale))), canUndo: p.canUndo(), maskShown: S.maskShown });
    View.renderFoot(S.cur);
  }

  function endPaint(save) {
    const P = S.paint;
    if (!P) return;
    const v = S.cur;
    if (save) {
      const cover = Paint.coverage(P.painter.maskCanvas);
      if (cover > 0) saveMask(v, P.painter, cover);
      else {
        v.mask = null;
        toast("遮罩是空的，没有保存", "warn");
      }
    } else P.painter.setOps(P.snapshot);
    P.painter.setEnabled(false);
    S.paint = null;
    if (v) {
      pushForm(v);
      schedulePreview(v);
    }
    render();
  }

  function saveMask(v, painter, cover) {
    const i1 = v.media.get(v.roles.primary.name)[0];
    const kept = v.mask && v.mask.imgKey === i1.key ? v.mask : null;
    const m = {
      imgKey: i1.key, ops: painter.getOps(), baseUrl: kept ? kept.baseUrl : null, baseImg: kept ? kept.baseImg : null, cover,
      thumb: Paint.overlayURL(painter.source, painter.maskCanvas, 360, Paint.theme(el.paintHost).alpha), state: "uploading", name: null, error: null,
    };
    v.mask = m;
    Paint.exportMask(painter.maskCanvas).toBlob((blob) => {
      const done = (patch) => {
        if (v.mask !== m) return;
        Object.assign(m, patch);
        if (S.cur === v) mediaUpdated(v);
      };
      if (!blob) {
        done({ state: "failed", error: "无法导出遮罩图片" });
        return;
      }
      apiUpload(`${v.base}/upload`, "image", new File([blob], "mask.png", { type: "image/png" })).then(
        (res) => done({ state: "done", name: res.name }),
        (err) => done({ state: "failed", error: `上传失败：${err.message}` })
      );
    }, "image/png");
  }

  function clearMask(v) {
    const stored = Boolean(v.mask && v.mask.baseUrl);
    v.mask = null;
    v.flash = null;
    if (stored) View.dropPainter(); // its layer started from the record's mask: rebuild without it
    else if (View.painter()) View.painter().setOps([]);
    pushForm(v);
    schedulePreview(v);
    render();
  }

  /* ==================== jobs, details, event stream ==================== */

  async function refreshJobs(v) {
    if (v.jobsInFlight) {
      v.jobsAgain = true;
      return;
    }
    v.jobsInFlight = true;
    const req = ++v.jobsReq;
    try {
      const res = await apiFetch("GET", `${v.base}/jobs`);
      if (S.cur !== v) return;
      v.jobs = res.jobs;
      // cancelled while queued, deleted elsewhere, or past the list's end: a list asked after the page knew its own
      // job and not holding it means the job is gone
      if (v.own && req > v.own.since && !v.jobs.some((j) => j.id === v.own.promptId)) dropOwn(v);
      // a reload while this page's own job is still running opens on its progress
      const ownJob = v.own && v.jobs.find((j) => j.id === v.own.promptId);
      if (!v.jobsLoaded && ownJob && ACTIVE.has(ownJob.status) && S.view === "image" && !S.paint) S.view = "result";
      v.jobsLoaded = true;
      v.jobsError = null;
      const ids = new Set(v.jobs.map((j) => j.id));
      for (const id of [...v.hist.pick]) if (!ids.has(id)) v.hist.pick.delete(id);
    } catch (err) {
      if (S.cur !== v) return;
      v.jobsError = `历史读取失败：${err.message}`;
    } finally {
      v.jobsInFlight = false;
      if (S.cur === v) {
        render();
        if (v.jobsAgain) {
          v.jobsAgain = false;
          refreshJobs(v);
        }
      }
    }
  }

  /** Forgets this page's own job (and the id kept for a reload). */
  function dropOwn(v) {
    const id = v.own.promptId;
    sessionStorage.removeItem(storeKey("prompt", v.key));
    v.progress.delete(id);
    if (v.jobId === id) v.jobId = null;
    v.own = null;
  }

  /** The cached detail of a record ({data, error, loading}); a terminal record's detail never changes. */
  function detailOf(v, id) {
    const entry = v.details.get(id) || null;
    const job = v.jobs.find((j) => j.id === id);
    if (!entry || (job && entry.forStatus !== job.status && !entry.loading)) ensureDetail(v, id).catch(() => {}); // the error is kept on the entry and shown
    return v.details.get(id) || null;
  }

  function ensureDetail(v, id) {
    const job = v.jobs.find((j) => j.id === id);
    const cached = v.details.get(id);
    if (cached && (cached.loading || (cached.data && (!job || cached.forStatus === job.status)))) return cached.promise;
    // forStatus: the list's status this read was for (the detail itself may already be further along)
    const entry = { loading: true, data: cached ? cached.data : null, error: null, forStatus: job ? job.status : null, promise: null };
    entry.promise = apiFetch("GET", `${v.base}/jobs/${encodeURIComponent(id)}`).then(
      (d) => {
        entry.loading = false;
        entry.data = d;
        if (S.cur === v) render();
        return d;
      },
      (err) => {
        entry.loading = false;
        entry.error = err.message;
        if (S.cur === v) render();
        throw err;
      }
    );
    v.details.set(id, entry);
    return entry.promise;
  }

  /** The params a record's run did not use, as the manager's preview says for the record's own parameters (one
   *  rule with the composer's greyed tools), and the param whose item 1 the run made the picture on. {set: Set | null
   *  (null until read), base: the preview's base | null, error: the preview's refusal | null}, or null while the
   *  record's params or the schema are not known or the model is not offered. */
  function recordIgnored(v, id) {
    const entry = v.details.get(id);
    const d = entry && entry.data;
    if (!d || !d.params || !v.schema || !v.offered) return null;
    if (!entry.ignored) {
      entry.ignored = { set: null, base: null, error: null };
      const params = {};
      for (const p of v.schema.params) {
        if (own.call(d.params, p.name)) params[p.name] = p.type === "media" ? d.params[p.name].map((r) => r.spec) : d.params[p.name];
      }
      apiFetch("POST", `${v.base}/preview`, { params }).then(
        (res) => {
          entry.ignored.set = new Set(res.ignored);
          entry.ignored.base = res.base;
          if (S.cur === v) render();
        },
        (err) => {
          entry.ignored.error = err.message;
          if (S.cur === v) render();
        }
      );
    }
    return entry.ignored;
  }

  /** Runs fn(detail) for a record once read — only while this target's composer exists to take it. */
  function withDetail(v, id, fn) {
    ensureDetail(v, id).then(
      (d) => {
        if (S.cur !== v) return;
        if (!v.form || !v.offered) toast(`${v.offered ? "参数表还没有读到" : "这个模型暂不可用"}，${View.idText(id)} 没有填入`, "warn");
        else fn(d);
      },
      (err) => toast(`读取 ${View.idText(id)} 失败：${err.message}`, "warn")
    );
  }

  function connect(v) {
    if (v.ws || !v.offered) return;
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${location.host}${v.base}/ws?clientId=${encodeURIComponent(clientId(v.key))}`);
    v.ws = ws;
    ws.addEventListener("message", (ev) => {
      if (S.cur !== v || v.ws !== ws || typeof ev.data !== "string") return;
      let msg;
      try {
        msg = JSON.parse(ev.data);
      } catch (_err) {
        return; // previews and other non-JSON frames carry nothing this page shows
      }
      onEvent(v, msg);
    });
    ws.addEventListener("close", () => {
      if (v.ws === ws) v.ws = null;
    });
  }

  function onEvent(v, msg) {
    const d = msg.data || {};
    const pid = d.prompt_id || null;
    const stageOf = (node) => (v.schema && node != null && own.call(v.schema.node_stages, node) ? v.schema.node_stages[node] : null);
    const mine = v.own && pid === v.own.promptId ? v.own : null;
    const prog = (patch) => {
      if (!pid) return;
      const p = v.progress.get(pid) || { stage: null, value: null, max: null };
      v.progress.set(pid, { ...p, ...patch });
    };
    switch (msg.type) {
      case "execution_start":
        prog({ started: now() });
        if (mine) mine.status = "in_progress";
        refreshJobs(v); // queued → running: the list (history cards, counts) says so too, not only 结果
        break;
      case "executing":
        if (d.node == null) {
          refreshJobs(v);
          break;
        }
        if (mine) mine.status = "in_progress";
        {
          // before the schema is read (e.g. right after a reload) the node is kept; its stage is read once it is
          const st = stageOf(d.node);
          if (st != null) prog({ stage: st, node: d.node, value: null, max: null });
          else if (!v.schema) prog({ node: d.node, value: null, max: null });
        }
        break;
      case "progress": {
        const st = stageOf(d.node);
        if (st != null) prog({ stage: st, node: d.node, value: d.value, max: d.max });
        else prog(v.schema ? { value: d.value, max: d.max } : { node: d.node, value: d.value, max: d.max });
        break;
      }
      case "execution_success":
        // the job stays in progress here until the list has it completed with its output (no card in between)
        refreshJobs(v);
        break;
      case "execution_error":
        if (mine) {
          mine.status = "failed";
          mine.error = d.exception_message || null;
        }
        refreshJobs(v);
        break;
      case "execution_interrupted":
        if (mine) mine.status = "cancelled";
        refreshJobs(v);
        break;
      case "status":
        refreshJobs(v);
        return;
      default:
        return;
    }
    View.renderStage();
  }

  /** A job as the page knows it: the list's entry, or this page's own prompt before the list has it. */
  function jobOf(v, id) {
    const listed = v.jobs.find((j) => j.id === id) || null;
    const mine = v.own && v.own.promptId === id ? v.own : null;
    if (!mine || (listed && (TERMINAL.has(listed.status) || !mine.status))) return listed;
    if (!listed && !mine.status) return null; // remembered from before a reload, not known to the instance yet
    return { ...(listed || { id, ahead: null, create_time: null, start_time: null, end_time: null, media: null, mode: null, mode_label: null, source_id: null }), status: mine.status, error: mine.error };
  }

  /** The finished records with a picture or video, newest first (the 最近 rail; the list comes newest first). */
  const finished = (v) => v.jobs.filter((j) => j.status === "completed" && j.media && (j.media.kind === "image" || j.media.kind === "video"));

  /** The job the 结果 view shows: the one picked, this page's latest, one running on the instance, else the newest
   *  finished record (after a reload, or once the shown record is deleted). */
  function shownJob(v) {
    if (!v) return null;
    if (v.jobId) {
      const j = jobOf(v, v.jobId);
      if (j) return j;
    }
    if (v.own) {
      const j = jobOf(v, v.own.promptId);
      if (j) return j;
    }
    return v.jobs.find((j) => j.status === "in_progress") || v.jobs.find((j) => j.status === "pending") || finished(v)[0] || null;
  }

  /* ==================== record actions ==================== */

  /** Values of a record for the composer's own inputs (non-media), and its media as items. */
  function applyRecord(v, d, values) {
    v.form.setValues(values);
    for (const p of v.roles.media) {
      for (const it of v.media.get(p.name)) if (it.revoke) URL.revokeObjectURL(it.url);
      const refs = d && d.params && Array.isArray(d.params[p.name]) ? d.params[p.name] : [];
      v.media.set(p.name, refs.map((r) => storedItem(v, p.media.kind, r)));
    }
  }

  function reuseRec(v, id) {
    withDetail(v, id, (d) => {
      if (!d.reusable.allowed) {
        toast(d.reusable.reason, "warn");
        return;
      }
      if (S.paint) endPaint(false);
      const values = {};
      for (const p of v.schema.params) if (p.type !== "media" && own.call(d.params, p.name)) values[p.name] = d.params[p.name];
      if (v.roles.seed && d.seed != null) values[v.roles.seed.name] = d.seed;
      applyRecord(v, d, values);
      v.mask = null;
      const maskRefs = v.roles.mask ? d.params[v.roles.mask.name] : null;
      const i1 = v.roles.primary ? v.media.get(v.roles.primary.name)[0] : null;
      if (Array.isArray(maskRefs) && maskRefs.length && i1) storedMask(v, i1, maskRefs[0]);
      const wanted = v.schema.params.filter((p) => p.type === "bool" && d.params[p.name] === true).map((p) => p.name);
      v.basis = { kind: "reuse", id, seed: d.seed, wanted };
      v.prevPrompt = null;
      v.flash = null;
      v.errors = [];
      S.view = v.roles.primary ? "image" : "result";
      mediaUpdated(v);
      render();
      toast(`已把 ${View.idText(id)} 的参数填回创作栏，改好后点「生成」`);
    });
  }

  /** A record's mask (already on the ComfyUI): the painter starts from it; it is submitted as it is. */
  function storedMask(v, i1, ref) {
    const m = { imgKey: i1.key, ops: [], baseUrl: ref.url, baseImg: null, cover: null, thumb: ref.url, state: "done", name: ref.spec, error: null };
    v.mask = m;
    const img = new Image();
    img.onload = () => {
      m.baseImg = img;
      if (S.cur === v) mediaUpdated(v);
    };
    img.onerror = () => {
      Object.assign(m, { state: "failed", error: "无法读取这条记录的遮罩，清除后可以重新绘制" });
      if (S.cur === v) mediaUpdated(v);
    };
    img.src = ref.url;
  }

  function rerunRec(v, id) {
    withDetail(v, id, (d) => {
      if (!d.reusable.allowed) {
        toast(d.reusable.reason, "warn");
        return;
      }
      const params = {};
      for (const p of v.schema.params) {
        const value = d.params[p.name];
        params[p.name] = p.type === "media" ? (value || []).map((r) => r.spec) : value;
      }
      if (v.roles.seed) params[v.roles.seed.name] = v.roles.seed.min;
      const countOf = (name) => (params[name] || []).length;
      const off = v.schema.params.filter((p) => p.type === "bool" && params[p.name] === true && blockedReason(p, countOf));
      for (const p of off) params[p.name] = false;
      postJob(v, params, id).then(
        () => toast(`已提交：${View.idText(id)} 的参数 + 新的随机种子${off.length ? `；${off.map((p) => p.label).join("、")}当前不能开，按关提交` : ""}`),
        (err) => toast(rejectLines(err).join("；"), "warn")
      );
    });
  }

  function outputItem(v, d) {
    return storedItem(v, "image", d.output, `${View.idText(d.job.id)} 的结果`);
  }

  function continueRec(v, id) {
    withDetail(v, id, (d) => {
      if (!d.output || !v.roles.primary) {
        toast(`${View.idText(id)} 没有可用的输出图`, "warn");
        return;
      }
      if (S.paint) endPaint(false);
      const dropped = v.media.get(v.roles.primary.name).length;
      const values = {};
      for (const p of v.schema.params) if (p.type === "enum") values[p.name] = p.default;
      if (v.roles.seed) values[v.roles.seed.name] = v.roles.seed.min;
      if (v.roles.text) values[v.roles.text.name] = "";
      applyRecord(v, null, values);
      v.media.set(v.roles.primary.name, [outputItem(v, d)]);
      v.mask = null;
      v.prevPrompt = v.roles.text && d.params && d.params[v.roles.text.name] ? d.params[v.roles.text.name] : null;
      v.basis = { kind: "continue", id, dropped };
      v.flash = null;
      v.errors = [];
      S.view = "image";
      mediaUpdated(v);
      render();
    });
  }

  function addRefRec(v, id) {
    withDetail(v, id, (d) => {
      const p = v.roles.primary;
      if (!d.output || !p) {
        toast(`${View.idText(id)} 没有可用的输出图`, "warn");
        return;
      }
      const items = v.media.get(p.name);
      if (items.length >= p.media.max) {
        toast(`${p.label}已满 ${p.media.max} 张，先移除一张`, "warn");
        return;
      }
      items.push(outputItem(v, d));
      mediaChanged(v, p.name, "ref"); // added from a record: the view stays where it is
      toast(`${View.idText(id)} 的结果已加入为图${items.length}`);
    });
  }

  function cancelRec(v, id) {
    const job = jobOf(v, id);
    apiFetch("POST", `${v.base}/jobs/${encodeURIComponent(id)}/cancel`, {}).then(
      (r) => {
        if (!r.cancelled) toast(`${View.idText(id)} 已经结束，无需取消`, "info");
        else toast(job && job.status === "pending" ? `已从队列取消 ${View.idText(id)}` : `已取消 ${View.idText(id)}：正在执行的任务已中断，没有结果`);
        refreshJobs(v);
      },
      (err) => toast(`取消 ${View.idText(id)} 失败：${err.message}`, "warn")
    );
  }

  /** What 删除 / 清空历史 remove on this target, as far as the page knows: the records with the files they saved,
   *  unless a delete here already reported that this target drops the records only (its colab_routers predates
   *  the routes that delete the files; the manager says why). {short (tips), foot (under 历史), note (a record's
   *  detail), confirm} */
  function deleteWhat(v) {
    if (v.deleteReport && v.deleteReport.records_only) {
      return {
        short: "只删记录，输出文件保留",
        foot: "这台 ComfyUI 只能删除记录，输出文件保留",
        note: "这台 ComfyUI 的生成节点是旧版本，删除只删记录，输出文件保留。",
        confirm: "这台 ComfyUI 上次删除时只删了记录（它的生成节点是旧版本），这次也只删记录，输出文件保留。删除后不能撤销。",
      };
    }
    return {
      short: "连同输出文件一起删除",
      foot: "删除记录会连同输出文件一起删除",
      note: "删除会连同这条记录保存的输出文件一起删除，不能撤销。",
      confirm: "记录和它保存的输出文件一起删除，不能撤销。若这台 ComfyUI 的生成节点是旧版本，只能删除记录、输出文件保留，删除后会说明。",
    };
  }

  /** The toast for what a delete or a clear did (GenerateDeleteView): the manager's own sentence when only the
   *  records went, else the counts (and why some files stayed, when any did). */
  function deletedToast(v, r, head) {
    v.deleteReport = r;
    if (r.records_only) toast(r.reason, "warn");
    else toast(`${head} ${r.deleted} 条记录${r.files_deleted ? `和 ${r.files_deleted} 个输出文件` : ""}${r.reason ? `；${r.reason}` : ""}`, r.reason ? "warn" : "ok");
  }

  function confirmDelete(v, ids) {
    const jobs = ids.map((id) => v.jobs.find((j) => j.id === id)).filter((j) => j && !ACTIVE.has(j.status));
    if (!jobs.length) return;
    const thumbs = h("div", { class: "g-cf-thumbs" },
      jobs.slice(0, 8).map((j) => h("span", { class: "g-cf-thumb" }, UI.genHistory.thumb(j.media), h("span", { class: "g-mini-no g-num", text: View.idText(j.id) }))),
      jobs.length > 8 ? h("span", { class: "g-muted", text: `等 ${jobs.length} 条` }) : null
    );
    confirmBox.ask({
      title: jobs.length > 1 ? `删除所选 ${jobs.length} 条记录？` : `删除记录 ${View.idText(jobs[0].id)}？`,
      body: [thumbs, h("p", { class: "g-note-box" }, icon("info"), h("span", { text: deleteWhat(v).confirm }))],
      okText: jobs.length > 1 ? `删除 ${jobs.length} 条` : "删除",
      onOk: () => deleteRecs(v, jobs.map((j) => j.id)),
    });
  }

  function deleteRecs(v, ids) {
    apiFetch("POST", `${v.base}/jobs/delete`, { ids }).then(
      (r) => {
        for (const id of ids) {
          v.hist.pick.delete(id);
          v.details.delete(id);
        }
        if (ids.includes(v.hist.sel)) v.hist.sel = null;
        if (ids.includes(v.jobId)) v.jobId = null; // 结果 then shows the newest finished record left (shownJob)
        if (v.own && ids.includes(v.own.promptId)) dropOwn(v);
        v.jobs = v.jobs.filter((j) => !ids.includes(j.id)); // gone (their files may be too): not drawn again while the list is read
        deletedToast(v, r, "已删除");
        render();
        refreshJobs(v);
      },
      (err) => toast(`删除失败：${err.message}`, "warn")
    );
  }

  function confirmClear(v) {
    const done = v.jobs.filter((j) => !ACTIVE.has(j.status)).length;
    const active = v.jobs.length - done;
    confirmBox.ask({
      title: `清空${v.t.conn === "local" ? "本机 ComfyUI " : "这台实例"}的历史？`,
      body: [
        h("p", null, "将删除 ", h("strong", { text: String(done) }), ` 条记录${active ? `；进行中的 ${active} 个任务不受影响` : ""}。`),
        h("p", { class: "g-note-box" }, icon("info"), h("span", { text: deleteWhat(v).confirm })),
      ],
      okText: "清空历史",
      onOk: () =>
        apiFetch("POST", `${v.base}/jobs/clear`, {}).then(
          (r) => {
            const mine = v.own && v.jobs.find((j) => j.id === v.own.promptId);
            if (v.own && !(mine && ACTIVE.has(mine.status))) dropOwn(v); // clearing removes every record but the running ones
            v.hist = { mode: "all", status: null, sel: null, pick: new Set() };
            v.details.clear();
            v.jobId = null;
            v.jobs = v.jobs.filter((j) => ACTIVE.has(j.status));
            deletedToast(v, r, "历史已清空：删除了");
            render();
            refreshJobs(v);
          },
          (err) => toast(`清空失败：${err.message}`, "warn")
        ),
    });
  }

  function onRecAction(act, id) {
    const v = S.cur;
    if (!v) return;
    if (act === "reuse") reuseRec(v, id);
    else if (act === "rerun") rerunRec(v, id);
    else if (act === "continue") continueRec(v, id);
    else if (act === "addref") addRefRec(v, id);
    else if (act === "cancel") cancelRec(v, id);
    else if (act === "delete") confirmDelete(v, [id]);
    else if (act === "view") View.openViewer(v, id, { compare: false });
    else if (act === "compare") View.openViewer(v, id, { compare: true });
  }

  /* ==================== screen ==================== */

  function render() {
    if (!S.state) return;
    View.render(); // its composer step pushes the form
  }

  /* ==================== 本机 ComfyUI ==================== */

  function retryLocal() {
    const L = S.state.local_comfy;
    apiFetch("POST", "/api/local-comfy/test", { url: L.url }).then(
      (r) => {
        if (r.ok) toast(`已连接 ${L.url}${r.gpu ? ` · ${r.gpu}` : ""}`);
        else toast(`仍然不可达：${r.reason}`, "warn");
        deps.refresh();
      },
      (err) => toast(`测试连接失败：${err.message}`, "warn")
    );
  }

  /** Draws what shows the local runtime's state: the pill, the stage and, while open, the settings sheet. */
  function powerChanged() {
    render();
    if (S.draft) renderSettings();
  }

  /** Starts the project's local runtime; the state poll then follows it from 启动中 to 已连接. */
  function startLocal() {
    if (S.power && S.power.busy) return;
    S.power = { busy: "starting", started: false };
    powerChanged();
    apiFetch("POST", "/api/local-comfy/start", {}).then(
      () => {
        S.power = { busy: null, started: true };
        toast("正在启动本机 ComfyUI，连接上后就能生成", "info");
      },
      (err) => {
        S.power = null;
        toast(`启动失败：${err.message}`, "warn");
      }
    ).finally(() => {
      powerChanged();
      deps.refresh();
    });
  }

  /** Asks before the local runtime is stopped, naming the local jobs it would end; `again` says how to use it again,
   *  `onOk` stops it. */
  function confirmEndLocal(again, onOk) {
    const L = S.state.local_comfy;
    const jobs = L.running == null
      ? "读不到本机的任务状态：进行中和排队的本机任务会随它中断。"
      : L.running + L.pending
      ? `正在执行的 ${L.running} 个、排队的 ${L.pending} 个本机任务会中断，不留结果。`
      : "现在没有进行中或排队的本机任务。";
    confirmBox.ask({
      title: "关闭本机 ComfyUI？",
      icon: "power",
      body: [
        h("p", { text: jobs }),
        h("p", { class: "g-note-box" }, icon("info"), h("span", { text: `关闭后它不再占用显存和内存；${again}` })),
      ],
      okText: "关闭",
      onOk,
    });
  }

  function confirmStopLocal() {
    confirmEndLocal("要再用时点连接胶囊里的电源，或在本机设置里启动。", () => stopLocal());
  }

  function stopLocal() {
    if (S.power && S.power.busy) return;
    S.power = { busy: "stopping", started: false };
    powerChanged();
    apiFetch("POST", "/api/local-comfy/stop", {}).then(
      () => toast("本机 ComfyUI 已关闭", "ok", S.conn === "local" ? { text: "切到云 GPU", onClick: () => setConn("cloud") } : null),
      (err) => toast(`关闭失败：${err.message}`, "warn")
    ).finally(() => {
      S.power = null;
      powerChanged();
      deps.refresh();
    });
  }

  /** Unloads the local ComfyUI's models without stopping it. */
  function freeLocal() {
    apiFetch("POST", "/api/local-comfy/free", {}).then(
      () => toast("已释放本机 ComfyUI 的显存：模型在下次生成时重新载入"),
      (err) => toast(`释放显存失败：${err.message}`, "warn")
    );
  }

  function openSettings() {
    const L = S.state.local_comfy;
    pop.close();
    const curModel = S.cur && S.cur.t.conn === "local" ? S.cur.t.e : null;
    S.draft = { enabled: L.enabled, url: L.url, weights: {}, model: curModel || (L.models[0] ? L.models[0].entry_id : null), test: null, saving: false, error: null };
    renderSettings();
    sheet.open();
  }

  function closeSettings() {
    S.draft = null;
    sheet.close();
  }

  /** The draft's file for a role: an edit in this sheet, else the saved override. */
  function draftSel(modelId, w) {
    const edits = S.draft.weights[modelId];
    return edits && own.call(edits, w.role) ? edits[w.role] : w.selected;
  }

  /** What the role would use with the draft, by the contract's rule: selected if listed, else expected if listed. */
  function draftCurrent(modelId, w) {
    const sel = draftSel(modelId, w);
    if (sel != null && w.options.includes(sel)) return sel;
    return w.options.includes(w.expected) ? w.expected : null;
  }

  function gateLabels(modelId, names) {
    const schema = S.schemas.get(`local/${modelId}`);
    return names.map((n) => {
      const p = schema && schema.params.find((x) => x.name === n);
      return p ? p.label : n;
    });
  }

  function renderSettings() {
    const d = S.draft;
    if (!d) return;
    const L = S.state.local_comfy;
    const models = L.models;
    const m = models.find((x) => x.entry_id === d.model) || models[0] || null;
    const rowOf = (w) => {
      const value = draftCurrent(m.entry_id, w);
      const status = value == null ? (w.optional ? { text: "未配置", tone: "muted" } : { text: "缺失", tone: "danger" }) : value === w.expected ? { text: "已有", tone: "ok" } : { text: "已改选", tone: "info" };
      const gates = gateLabels(m.entry_id, w.gates);
      return {
        role: w.role, label: w.label, optional: w.optional, status, expected: w.expected, folder: w.folder, value, options: w.options,
        hint: w.optional && value == null ? `不选：本机不能开${gates.length ? gates.map((g) => `「${g}」`).join("") : "对应开关"}` : null,
        missing: !w.optional && value == null, changed: value != null && value !== w.expected,
      };
    };
    const missingOf = (x) => x.weights.filter((w) => !w.optional && draftCurrent(x.entry_id, w) == null).length;
    let model = null;
    if (m) {
      const rows = m.weights.map(rowOf);
      const optional = rows.filter((r) => r.optional);
      const gateNames = [...new Set(m.weights.filter((w) => w.optional).flatMap((w) => w.gates))];
      const optionalNote = gateNames.map((g) => {
        const ws = m.weights.filter((w) => w.optional && w.gates.includes(g));
        const set = ws.filter((w) => draftCurrent(m.entry_id, w) != null).length;
        return `${gateLabels(m.entry_id, [g])[0]} ${set === ws.length ? "可开" : set ? "部分可开" : "不可开"}`;
      }).join(" · ");
      model = { missing: missingOf(m), note: m.generate.allowed ? null : m.generate.reason, required: rows.filter((r) => !r.optional), optional, optionalNote };
    }
    const R = L.runtime;
    const switchNote = R.controls ? "关闭后同时关闭本机 ComfyUI，释放显存和内存；打开时自动启动" : "这个地址不是本项目的本机运行时，开关只影响连接";
    const runtime = {
      state: R.running ? { text: `运行中${R.pid != null ? ` · pid ${R.pid}` : ""}`, tone: "ok" } : R.available ? { text: "未运行", tone: "muted" } : { text: "未安装", tone: "muted" },
      note: R.controls ? null : R.reason,
      start: R.controls && !R.running, stop: R.controls && R.running, free: L.status === "connected", busy: S.power && S.power.busy,
    };
    sheet.render({
      enabled: d.enabled, switchNote, url: d.url, test: d.test, current: View.localStatus(L), runtime, vram: vramData(L),
      models: models.map((x) => ({ id: x.entry_id, name: x.name, missing: missingOf(x), active: m && x.entry_id === m.entry_id })),
      modelsEmpty: "管理器没有可在本机运行的图像 / 视频模型。",
      model, saving: d.saving, error: d.error,
    });
  }

  async function testSettings() {
    const d = S.draft;
    if (!d || !d.enabled || (d.test && d.test.busy)) return;
    const url = d.url.trim();
    d.test = { busy: true, tone: "info", word: "连接中", text: `正在连接 ${url} …` };
    renderSettings();
    try {
      const r = await apiFetch("POST", "/api/local-comfy/test", { url });
      if (S.draft !== d) return;
      d.test = r.ok
        ? { tone: "ok", word: "已连接", text: r.gpu ? gpuText(r.gpu, r.vram_gib) : "ComfyUI 已应答" }
        : { tone: "danger", word: "不可达", text: r.reason };
    } catch (err) {
      if (S.draft !== d) return;
      d.test = { tone: "danger", word: "出错", text: rejectLines(err).join("；") };
    }
    renderSettings();
  }

  /** Saves the sheet. Switching the connection off stops the project's runtime with it (manager/local_comfy.py), so
   *  that asks first while local jobs run or wait on it. */
  function saveSettings() {
    const d = S.draft;
    if (!d || d.saving) return;
    const L = S.state.local_comfy;
    if (L.enabled && !d.enabled && L.runtime.controls && L.runtime.running && L.running + L.pending > 0) {
      confirmEndLocal("要再用时在本机设置里打开「启用本机 ComfyUI」。", () => putSettings(d));
      return;
    }
    putSettings(d);
  }

  /** What a save did, read from its answer `r` against the connection `before` it: {started (the runtime started with
   *  the switch), toast: [text, kind, action]}. Where the save switched the connection and the manager could not stop or
   *  start the runtime, the answer's reason says why. */
  function savedOutcome(before, r) {
    const was = before.runtime;
    const now = r.runtime;
    if (before.enabled === r.enabled) return { toast: [r.enabled ? "已保存，正在重新连接本机 ComfyUI" : "已保存：本机 ComfyUI 已停用", "info"] };
    if (!r.enabled) {
      if (r.reason) return { toast: [`已停用本机连接；${r.reason}`, "warn"] };
      if (was.controls && was.running && !now.running) {
        return { toast: ["已停用，本机 ComfyUI 已关闭：显存和内存已释放", "ok", S.conn === "local" ? { text: "切到云 GPU", onClick: () => setConn("cloud") } : null] };
      }
      return { toast: ["已保存：本机 ComfyUI 已停用", "info"] };
    }
    if (now.controls && now.running && !was.running) return { started: true, toast: ["已启用，正在启动本机 ComfyUI，连接上后就能生成", "info"] };
    if (now.controls && !now.running) return { toast: [`已启用本机连接；${r.reason}`, "warn"] };
    return { toast: ["已保存，正在重新连接本机 ComfyUI", "info"] };
  }

  async function putSettings(d) {
    if (S.draft !== d || d.saving) return;
    const before = S.state.local_comfy;
    const weights = {};
    for (const m of before.models) {
      weights[m.entry_id] = {};
      for (const w of m.weights) weights[m.entry_id][w.role] = draftSel(m.entry_id, w);
    }
    d.saving = true;
    d.error = null;
    renderSettings();
    try {
      const r = await apiFetch("PUT", "/api/local-comfy", { enabled: d.enabled, url: d.url.trim(), weights });
      if (S.draft !== d) return;
      closeSettings();
      const done = savedOutcome(before, r);
      if (done.started) S.power = { busy: null, started: true }; // 启动中 until it answers, as after 启动
      toast(...done.toast);
      deps.refresh();
    } catch (err) {
      if (S.draft !== d) return;
      d.saving = false;
      d.error = `保存失败：${rejectLines(err).join("；")}`;
      renderSettings();
    }
  }

  /* ==================== page-level input: paste, drop, keys, ticker ==================== */

  /** Where pasted / dropped files go: the image parameter that image 1 belongs to. */
  function dropTarget() {
    const v = S.cur;
    if (!v || !v.offered || !v.form || !v.roles.primary || el.section.hidden || S.paint) return null;
    return v;
  }

  function wirePage() {
    document.addEventListener("paste", (e) => {
      const v = dropTarget();
      if (!v) return;
      const files = Array.from((e.clipboardData && e.clipboardData.files) || []).filter((f) => f.type.startsWith("image/"));
      if (!files.length) return;
      e.preventDefault();
      addFiles(v, v.roles.primary.name, files);
      toast(`已从剪贴板加入 ${files.length} 张图片`);
    });
    const isFiles = (e) => Array.from(e.dataTransfer.types || []).includes("Files");
    const zoneOf = (e) => {
      const zone = e.target.closest && e.target.closest("[data-drop]");
      return zone && el.section.contains(zone) && !(S.view === "history" && zone === el.stage) ? zone : null;
    };
    const clear = () => el.section.querySelectorAll("[data-drop].is-over").forEach((z) => z.classList.remove("is-over"));
    el.section.addEventListener("dragover", (e) => {
      if (!isFiles(e)) return;
      e.preventDefault(); // a file dropped beside a zone must not open in the tab
      const zone = dropTarget() && zoneOf(e);
      e.dataTransfer.dropEffect = zone ? "copy" : "none";
      clear();
      if (zone) zone.classList.add("is-over");
    });
    el.section.addEventListener("dragleave", (e) => {
      if (!el.section.contains(e.relatedTarget)) clear();
    });
    el.section.addEventListener("drop", (e) => {
      if (!isFiles(e)) return;
      e.preventDefault();
      clear();
      const v = dropTarget();
      if (v && zoneOf(e) && e.dataTransfer.files.length) addFiles(v, v.roles.primary.name, Array.from(e.dataTransfer.files));
    });
    document.addEventListener("keydown", (e) => {
      const P = S.paint;
      if (!P || el.section.hidden) return;
      const k = e.key.toLowerCase();
      if (k === "escape") {
        endPaint(false);
        return;
      }
      if (e.target.matches("input[type=text], input[type=number], textarea, select")) return;
      if ((e.ctrlKey || e.metaKey) && k === "z") {
        e.preventDefault();
        P.painter.undo();
        return;
      }
      if (k === "b" || k === "e") P.painter.setTool(k === "b" ? "brush" : "eraser");
      else if (k === "[" || k === "]") {
        e.preventDefault();
        P.painter.setSize(Math.round((P.painter.size * (k === "]" ? 1.2 : 1 / 1.2)) / 4) * 4);
      } else return;
      syncPaint();
    });
    setInterval(() => View.tick(), 1000);
  }

  /** section: the 生成 tab panel (index.html); d: {labels, fmt, terminalPhases, gotoTab, openDeploy, refresh} */
  function mount(section, d) {
    deps = d;
    const slot = (name) => section.querySelector(`[data-slot="${name}"]`);
    el = {
      section, top: slot("g-top"), body: slot("g-body"), stageHead: slot("g-stage-head"), stage: slot("g-stage"), paintHost: slot("g-paint-host"),
      layer: slot("g-stage-layer"), stageFoot: slot("g-stage-foot"), composer: slot("g-composer"), composerForm: slot("g-composer-form"),
      composerBar: slot("g-composer-bar"), side: slot("g-side"),
    };
    UI.genFloat.mountTips(slot("g-tip"));
    pop = UI.genFloat.createPopover(slot("g-pop"), { onClose: () => {} });
    toast = UI.genNotify.createToasts(slot("g-toasts"));
    confirmBox = UI.genNotify.createConfirm(slot("g-confirm"));
    const viewer = UI.genViewer.createViewer(slot("g-viewer"));
    sheet = UI.genSettings.createSettings(slot("g-settings"), {
      onEnabled: (on) => {
        S.draft.enabled = on;
        S.draft.test = null;
        renderSettings();
      },
      onUrl: (text) => {
        S.draft.url = text;
      },
      onTest: () => testSettings(),
      onStart: () => startLocal(),
      onStop: () => confirmStopLocal(),
      onFree: () => freeLocal(),
      onModel: (id) => {
        S.draft.model = id;
        renderSettings();
      },
      onWeight: (role, file) => {
        const draft = S.draft;
        const m = S.state.local_comfy.models.find((x) => x.entry_id === draft.model) || S.state.local_comfy.models[0];
        draft.weights[m.entry_id] = { ...(draft.weights[m.entry_id] || {}), [role]: file };
        renderSettings();
      },
      onSave: () => saveSettings(),
      onClose: () => closeSettings(),
    });
    View.mount({
      S, el, pop, deps, ACTIVE, viewer,
      q: { shownJob, finished, detailOf, recordIgnored, maskAvailability, ignoredOf, deleteWhat, stageImage, baseMarked },
      act: { setConn, pickTarget, retryLocal, startLocal, confirmStopLocal, openSettings, loadSchema, startPaint, clearMask, endPaint, syncPaint, onRecAction, cancelRec, confirmDelete, confirmClear, pushForm },
    });
    wirePage();
  }

  window.ColabGenerate = Object.freeze({ mount, update });
})();
