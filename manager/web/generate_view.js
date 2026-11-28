/* Colab GPU Manager — 生成 page: the screen (business; classic script, namespace window.ColabGenerateView).
 * UI standard: design/ui-v5-b-composer.html, with design/ui-v7-c-chip-key.html (the image view of any thumbnail,
 * compare in the viewer). Turns the page state of generate.js into calls of the ColabUI.gen* pieces — top bar, stage
 * (图N / 结果 / 历史), side panel (最近 / 记录详情), the viewer and the composer's reason bar — and wires their
 * callbacks to generate.js's actions. Calls no endpoint: what needs the manager goes through ctx.act (actions) and
 * ctx.q (queries, e.g. a record's detail). Owns the stage's live objects (mask painter, progress card) and the view
 * state it switches (S.view, S.maskShown, the image view's item, a target's history picks).
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const UI = window.ColabUI;
  const { icon, iconButton } = UI.genIcons;
  const Paint = UI.genPainter;
  const Gpu = window.ColabGenerateGpu;

  const LOCAL_STATUS = {
    disabled: { text: "未启用", tone: "muted" },
    connecting: { text: "连接中", tone: "info", live: true },
    connected: { text: "已连接", tone: "ok" },
    unreachable: { text: "不可达", tone: "danger" },
    stopped: { text: "已关闭", tone: "muted" },
  };
  /** The local connection's status word: "connecting" after this page started the runtime is it starting up. */
  const localStatus = (L) => (L.status === "connecting" && S.power && S.power.started ? { text: "启动中", tone: "info", live: true } : LOCAL_STATUS[L.status]);
  const TAG_TONE = { "tag-ok": "ok", "tag-info": "info", "tag-warn": "warn", "tag-danger": "danger", "tag-muted": "muted" };
  const JOB_TONE = { pending: "info", in_progress: "info", completed: "ok", failed: "danger", cancelled: "muted" };
  const SUBMITTER = { page: "本页", other: "其他客户端" };
  const MODE_ICON = UI.schemaForm.MODE_ICON;
  const LOCAL_ONLY_HERE = "本机 ComfyUI 只能在这台电脑上打开";
  // what the user must know before editing in a cloud instance's native interface (logic 4.5)
  const COMFY_NOTE =
    "在 ComfyUI 里保存的工作流存在这台 VM 上，机器释放后一并删除；空闲计时只算排队和执行中的任务，只在界面里编辑不算在用；" +
    "改内置工作流请另存为新名字：API 客户端从同一个工作流库读取内置工作流，覆盖后会读到改过的版本，直到重新部署（「生成」页不受影响）。";

  let S = null; // generate.js's page state
  let el = null;
  let pop = null;
  let deps = null;
  let ACTIVE = null;
  let q = null; // {shownJob, finished, detailOf, recordIgnored, maskAvailability, ignoredOf, deleteWhat, stageImage, baseMarked}
  let act = null; // generate.js's actions
  let viewer = null; // ColabUI.genViewer (放大查看)
  let viewerOf = null; // {v, ids}: the target and the records the viewer was opened with (refreshed in place)
  // the stage's live objects; histHost / railHost are drawn into in place (their kept cards keep their pictures)
  const stage = { painter: null, painterKey: null, progressCard: null, upload: null, histHost: null, railHost: null };

  const now = () => Date.now() / 1000;
  const own = Object.prototype.hasOwnProperty;
  const isLoopback = (host) => host === "localhost" || /^127\./.test(host) || host === "[::1]";
  const connLabel = (t) => (t.conn === "local" ? "本机 ComfyUI" : t.machine.label);
  // ComfyUI's prompt ids are UUIDs: the page shows a record as # + its last 6 characters (short ids as they are),
  // the full id in tooltips — enough to tell the records of one ComfyUI apart, as the template's #a7c2 does
  const idText = (id) => `#${id.length > 8 ? id.slice(-6) : id}`;

  /** Draws `slot` from build() only when `key` changed (keeps focus, hover and scroll across polls). */
  function setSlot(slot, key, build) {
    if (slot._key === key) return false;
    slot._key = key;
    const nodes = [build()].flat().filter(Boolean);
    // a node drawn into in place (the history host) stays attached, so its scroll position survives
    if (nodes.length === 1 && slot.childNodes.length === 1 && slot.firstChild === nodes[0]) return true;
    slot.replaceChildren(...nodes);
    return true;
  }

  /* ==================== rendering: top ==================== */

  function comfyLink(t) {
    if (!t) return { reason: "没有选中的模型" };
    if (t.conn === "local") {
      const L = S.state.local_comfy;
      if (!isLoopback(location.hostname)) return { reason: LOCAL_ONLY_HERE };
      if (L.status !== "connected") return { reason: `本机 ComfyUI ${localStatus(L).text}` };
      return { href: L.url };
    }
    const c = t.inst.comfy_ui;
    if (c.allowed && c.port != null) return { href: `${location.protocol}//${location.hostname}:${c.port}/` };
    return { reason: c.reason };
  }

  function instTag(inst) {
    const meta = deps.labels.instanceState[inst.state] || { text: String(inst.state), cls: "tag-muted" };
    return { text: inst.progress ? `${meta.text} ${inst.progress}` : meta.text, tone: TAG_TONE[meta.cls] || "muted", live: inst.state === "downloading" || inst.state === "starting" };
  }

  function topData() {
    const t = S.cur ? S.cur.t : null;
    let status;
    if (S.conn === "local") {
      const L = S.state.local_comfy;
      const st = localStatus(L);
      status = { ...st, tip: L.reason ? `${st.text} · ${L.reason}` : null, addr: L.enabled ? L.url.replace(/^https?:\/\//, "") : null, mono: true, queue: L.status === "connected" ? `执行 ${L.running} · 排队 ${L.pending}` : null, retry: L.status === "unreachable", power: powerData(L) };
    } else if (t) {
      const tg = instTag(t.inst);
      status = { ...tg, tip: null, addr: t.machine.label, queue: t.inst.running != null ? `执行 ${t.inst.running} · 排队 ${t.inst.pending}` : null, retry: false, power: null };
    } else status = { text: "没有实例", tone: "muted", tip: "云 GPU · 部署带图像或视频模型的机器后在这里生成", addr: null, queue: null, retry: false, power: null };
    const loading = Boolean(t && t.conn === "local" && S.state.local_comfy.status === "connecting");
    return {
      conn: S.conn,
      status,
      vram: S.conn === "local" ? Gpu.vramData(S.state.local_comfy) : null,
      model: t ? { name: t.name, served: t.served, tag: t.offered ? { text: "可用", tone: "ok" } : { text: "不可用", tone: "muted" } } : null,
      loading,
      comfy: comfyLink(t),
    };
  }

  /** The pill's power switch for the project's own local runtime: only where the page may start and stop it. */
  function powerData(L) {
    if (!L.enabled || !L.runtime.controls) return null;
    const busy = S.power && S.power.busy;
    if (busy) return { on: busy === "stopping", busy: true, tip: busy === "stopping" ? "关闭本机 ComfyUI · 正在关闭…" : "启动本机 ComfyUI · 正在启动…" };
    return L.runtime.running
      ? { on: true, busy: false, tip: "关闭本机 ComfyUI · 停掉它的进程，释放显存和内存；进行中和排队的本机任务会中断" }
      : { on: false, busy: false, tip: "启动本机 ComfyUI · 在这台电脑上启动项目的本机 ComfyUI" };
  }

  function weightCounts(m) {
    const req = m.weights.filter((w) => !w.optional);
    const opt = m.weights.filter((w) => w.optional);
    const has = (list) => list.filter((w) => w.current != null).length;
    return `必需 ${has(req)}/${req.length}${opt.length ? ` · 可选 ${has(opt)}/${opt.length}` : ""}`;
  }

  function modelMenuData() {
    const selKey = S.cur ? S.cur.key : null;
    const kind = (k) => deps.labels.modelKind[k] || k;
    if (S.conn === "local") {
      const L = S.state.local_comfy;
      return {
        head: "本机 ComfyUI 上的模型",
        headNote: L.gpu ? Gpu.gpuText(L.gpu, L.vram_gib) : null,
        empty: "管理器没有可在本机运行的图像 / 视频模型",
        rows: S.targets.local.map((t) => ({
          key: t.key, name: t.name, served: t.served, sub: `${kind(t.kind)} · 权重 ${weightCounts(t.model)}`, tag: t.offered ? { text: "可用", tone: "ok" } : { text: "不可用", tone: "muted" },
          queue: null, why: !t.offered && L.status === "connected" ? t.reason : null, selected: t.key === selKey, offered: t.offered,
        })),
        note: L.status === "connected" ? null : L.reason,
      };
    }
    return {
      head: "云 GPU 实例",
      headNote: null,
      empty: "没有运行中的图像 / 视频实例：在「运行中」部署带图像或视频模型的机器",
      rows: S.targets.cloud.map((t) => ({
        key: t.key, name: t.name, served: t.served, sub: [t.machine.label, t.inst.images_done != null ? deps.labels.mediaDone(t.inst) : null].filter(Boolean).join(" · "),
        tag: instTag(t.inst), queue: t.inst.running != null ? `执行 ${t.inst.running} · 排队 ${t.inst.pending}` : null, why: t.offered ? null : t.reason, selected: t.key === selKey, offered: t.offered,
      })),
      note: COMFY_NOTE,
    };
  }

  function renderTop() {
    const btn = UI.genModels.renderTop(el.top, topData(), {
      onConn: (c) => act.setConn(c),
      onModelMenu: (anchor) => {
        if (pop.kind === "model") pop.close();
        else pop.open("model", anchor, UI.genModels.modelMenu(modelMenuData(), { onPick: act.pickTarget }), { place: "bottom", origin: "top center" });
      },
      onRetry: () => act.retryLocal(),
      onPower: () => (S.state.local_comfy.runtime.running ? act.confirmStopLocal() : act.startLocal()),
      onSettings: () => act.openSettings(),
    });
    if (pop.kind === "model") {
      if (btn) {
        pop.reanchor(btn);
        pop.refresh(UI.genModels.modelMenu(modelMenuData(), { onPick: act.pickTarget }));
      } else pop.close();
    }
  }

  /* ==================== rendering: stage ==================== */

  function unavailableData(v) {
    const t = v.t;
    if (t.conn === "local") {
      const L = S.state.local_comfy;
      const tone = L.status === "disabled" || L.status === "stopped" ? "muted" : L.status === "connecting" ? "info" : L.status === "unreachable" ? "danger" : "warn";
      return { tone, title: `${t.name} 暂不能在本机生成`, text: t.reason || L.reason || "", acts: localActs(L) };
    }
    return { tone: "warn", title: `${t.name}（${t.machine.label}）暂不可用`, text: t.reason || "", acts: [{ text: "去运行中查看", icon: "server", onClick: () => deps.gotoTab("running") }] };
  }

  /** Whether a record can be compared with its input images, from what has been read (it never starts a read):
   *  {inputs: null (its detail is being read) | [{label, url, name}], inputsError, why (compare is off, and why)}. */
  function compareState(v, job) {
    const off = (why) => ({ inputs: [], inputsError: null, why });
    if (!job || job.status !== "completed" || !job.media) return off("只有完成的记录可以对比");
    if (job.media.kind === "video") return off("视频结果不能对比");
    if (job.media.kind !== "image") return off("这条记录的结果不是图片");
    const entry = v.details.get(job.id);
    if (!entry || !entry.data) {
      if (entry && entry.error) return { inputs: [], inputsError: entry.error, why: null };
      return { inputs: null, inputsError: null, why: null };
    }
    const p = v.roles && v.roles.primary;
    const refs = p && entry.data.params ? entry.data.params[p.name] : null;
    if (!Array.isArray(refs) || !refs.length) return off("这条记录没有输入图");
    return { inputs: refs.map((r, i) => ({ label: `图${i + 1}`, url: r.url, name: r.spec })), inputsError: null, why: null };
  }

  function fixView(v) {
    if (!v || !v.schema) return;
    if (S.view === "image" && !v.roles.primary) S.view = "result";
  }

  function viewTabs(v) {
    const job = q.shownJob(v);
    const active = Boolean(v.offered && job && ACTIVE.has(job.status)); // not offered: what runs there is not known
    const on = v.schema && v.roles.primary ? q.stageImage(v) : null;
    const tabs = [];
    if (on && on.index > 0) tabs.push({ key: "image", icon: "image", label: `图${on.index + 1}`, tip: "点创作栏的缩略图换一张看；遮罩只画在图1 上" });
    else if (!v.schema || v.roles.primary) tabs.push({ key: "image", icon: "image", label: v.mask ? "图1 · 遮罩" : "图1", tip: "图1 与遮罩" });
    tabs.push({ key: "result", icon: "sparkles", label: "结果", tip: active ? "生成中" : "", live: active });
    tabs.push({ key: "history", icon: "history", label: "历史", tip: v.offered ? `${v.jobs.length} 条记录` : "暂不可用，记录读不到", count: v.offered ? v.jobs.length : null });
    return tabs;
  }

  function recView(v, job) {
    const entry = v.details.get(job.id);
    const d = entry && entry.data;
    return {
      id: job.id, no: idText(job.id), ready: Boolean(v.form) && v.offered, active: ACTIVE.has(job.status), queued: job.status === "pending", done: job.status === "completed",
      url: job.media ? job.media.url : null, size: d && d.width ? `${d.width}×${d.height}` : null, reuse: d ? d.reusable : null,
      output: Boolean(job.status === "completed" && job.media && job.media.kind === "image" && v.roles && v.roles.primary && (!d || d.output)),
      viewable: Boolean(job.status === "completed" && job.media && (job.media.kind === "image" || job.media.kind === "video")),
      compare: compareOn(v, job),
      delTip: q.deleteWhat(v).short,
    };
  }

  /** 对比 on a record's action bar: the viewer's own reading of compareState (one wording for both). */
  function compareOn(v, job) {
    const st = UI.genCompare.stateOf({ id: job.id, ...compareState(v, job) });
    return { ok: st.ok, why: st.ok ? null : st.why };
  }

  /** 放大查看 on record `id`, stepping (← →) through this connection's finished records, newest first. o: {compare
   *  (open comparing)}. The viewer keeps that list; the record it shows has its detail read (its input images), and
   *  each render hands the open viewer the records' compare state (refreshViewer). */
  function openViewer(v, id, o) {
    const list = q.finished(v);
    const index = list.findIndex((j) => j.id === id);
    if (index < 0) return; // gone from the list since the click was drawn
    const title = (j) => [idText(j.id), j.mode_label, j.end_time != null ? deps.fmt.clock(j.end_time) : null].filter(Boolean).join(" · ");
    viewerOf = { v, ids: list.map((j) => j.id) };
    viewer.open({
      items: list.map((j) => ({ id: j.id, url: j.media.url, kind: j.media.kind, title: title(j), ...compareState(v, j) })),
      index,
      compare: o.compare,
      onShow: (shownId) => q.detailOf(v, shownId),
    });
  }

  function refreshViewer() {
    if (!viewerOf || !viewer.isOpen() || S.cur !== viewerOf.v) return;
    const v = viewerOf.v;
    const states = {};
    for (const id of viewerOf.ids) {
      const job = v.jobs.find((j) => j.id === id);
      if (job) states[id] = compareState(v, job);
    }
    viewer.refresh(states);
  }

  function headTools(v) {
    if (!v.offered || !v.schema) return [];
    const st = S.view === "image" && v.roles.mask ? q.maskAvailability(v) : null;
    if (st && st.back) {
      // the stage shows another image than image 1: no mask tools there, and the way back
      const back = h("button", { type: "button", class: "g-btn is-sm is-soft" }, icon("chevronLeft"), "回到图1");
      back.addEventListener("click", () => showImage(v, null));
      return [h("span", { class: "g-head-note" }, icon("info"), `${v.roles.mask.label}只能画在图1 上`), back];
    }
    if (st && stage.painter) {
      if (!st.ok) return [h("span", { class: "g-head-note" }, icon("info"), `遮罩：${st.why}`)];
      return [
        v.mask ? iconButton({ icon: S.maskShown ? "eye" : "eyeOff", tip: S.maskShown ? "隐藏遮罩叠加" : "显示遮罩叠加", pos: "bottom", pressed: !S.maskShown, onClick: () => { S.maskShown = !S.maskShown; stage.painter.setMaskVisible(S.maskShown); renderStage(); } }) : null,
        v.mask ? iconButton({ icon: "trash", tip: "清除遮罩", tone: "danger", pos: "bottom", onClick: () => act.clearMask(v) }) : null,
        iconButton({ icon: "brush", tip: v.mask ? "修改遮罩" : "绘制遮罩 · 只重绘涂到的部分", cls: "is-accent", pos: "bottom", onClick: () => act.startPaint() }),
      ];
    }
    const job = q.shownJob(v);
    if (S.view === "result" && job) return [UI.genResult.recordActions(recView(v, job), { pos: "bottom" }, { onAction: act.onRecAction })];
    if (S.view === "history") {
      const n = v.hist.pick.size;
      if (n) {
        return [
          h("span", { class: "g-pick-count" }, "已选 ", h("b", { class: "g-num", text: String(n) }), " 条"),
          iconButton({ icon: "checks", tip: "全选 · 当前筛选里可删除的记录", pos: "bottom", onClick: () => { filtered(v).filter((j) => !ACTIVE.has(j.status)).forEach((j) => v.hist.pick.add(j.id)); renderStage(); } }),
          iconButton({ icon: "x", tip: "取消选择", pos: "bottom", onClick: () => { v.hist.pick.clear(); renderStage(); } }),
          iconButton({ icon: "trash", tip: `删除所选 ${n} 条`, tone: "danger", pos: "bottom", onClick: () => act.confirmDelete(v, [...v.hist.pick]) }),
        ];
      }
      return [
        h("span", { class: "g-head-note", text: "悬停卡片勾选，可批量删除" }),
        iconButton({ icon: "listX", tip: `清空历史 · ${q.deleteWhat(v).short}`, label: "清空历史", tone: "danger", pos: "bottom", disabled: !v.jobs.some((j) => !ACTIVE.has(j.status)), onClick: () => act.confirmClear(v) }),
      ];
    }
    return [];
  }

  function renderHead(v) {
    if (S.paint) {
      setSlot(el.stageHead, "paint", () => S.paint.bar.el);
      return;
    }
    if (!v) {
      setSlot(el.stageHead, "none", () => []);
      return;
    }
    const tabs = viewTabs(v);
    const job = q.shownJob(v);
    const key = JSON.stringify([S.view, tabs, v.offered, Boolean(v.schema), Boolean(stage.painter), v.mask && v.mask.state, S.maskShown, maskAvailabilityKey(v), job && recView(v, job), [...v.hist.pick], v.jobs.map((j) => j.status), q.deleteWhat(v).short]);
    setSlot(el.stageHead, key, () => [UI.genResult.viewTabs(tabs, S.view, { onView: (k) => setView(k) }), h("div", { class: "g-head-tools" }, headTools(v))]);
  }
  const maskAvailabilityKey = (v) => (v.schema && v.roles.mask ? q.maskAvailability(v).why : null);

  /** Leaves mask painting without saving (another view or record was asked for). */
  function leavePaint() {
    if (S.paint) act.endPaint(false);
  }

  function setView(k) {
    leavePaint();
    S.view = k;
    pop.close();
    render();
  }

  /** The stage's image view on item `key` of image 1's tray (null: item 1); a painting in progress ends unsaved. */
  function showImage(v, key) {
    leavePaint();
    v.imageKey = key;
    S.view = "image";
    pop.close();
    render();
  }

  /** The next steps a local reason card offers: start a stopped runtime (then the cloud as the other way), test an
   *  unreachable address, and the settings. */
  function localActs(L) {
    const acts = [];
    if (L.status === "stopped" && L.runtime.controls) {
      acts.push({ text: "启动本机 ComfyUI", icon: "power", onClick: () => act.startLocal() });
      acts.push({ text: "切到云 GPU", icon: "cloud", soft: true, onClick: () => act.setConn("cloud") });
    }
    if (L.status === "unreachable") acts.push({ text: "测试连接", icon: "plugZap", onClick: () => act.retryLocal() });
    acts.push({ text: "打开本机设置", icon: "settings", soft: true, onClick: () => act.openSettings() });
    return acts;
  }

  /** The local connection offers no model at all: not enabled, or nothing in the catalog it could run. */
  function noLocalModel() {
    const L = S.state.local_comfy;
    if (!L.enabled) return { tone: "muted", title: "本机 ComfyUI 未启用", text: "在本机设置里启用并填写这台电脑上 ComfyUI 的地址，就能用本机的显卡生成。", acts: localActs(L) };
    return { tone: "muted", title: "本机 ComfyUI 没有可用的模型", text: L.reason || "管理器没有可在本机运行的图像 / 视频模型。", acts: localActs(L) };
  }

  function stageLayer(v) {
    if (!v) {
      const cloud = S.conn === "cloud";
      return {
        key: `none|${S.conn}|${JSON.stringify(noLocalModel(), (k, x) => (typeof x === "function" ? undefined : x))}`,
        build: () => cloud
          ? UI.genResult.unavailable({ tone: "muted", title: "没有可用的云 GPU 图像 / 视频模型", text: "部署一台带图像或视频模型的机器，就绪后在这里直接生成。", acts: [{ text: "部署设备", icon: "server", soft: true, onClick: () => deps.openDeploy() }, { text: "去预设", icon: "list", onClick: () => deps.gotoTab("presets") }] })
          : UI.genResult.unavailable(noLocalModel(), false),
      };
    }
    // not offered: its records cannot be read (pictures, details), so the list read before is not shown either —
    // only a job that was running when it went away keeps its card on 结果 (resultLayer says its state is lost)
    const shown = q.shownJob(v);
    if (!v.offered && !(S.view === "result" && shown && ACTIVE.has(shown.status))) return { key: `na|${JSON.stringify(unavailableData(v), (k, x) => (typeof x === "function" ? undefined : x))}`, build: () => UI.genResult.unavailable(unavailableData(v), false) };
    if (S.view === "history") return historyLayer(v);
    if (!v.schema) {
      if (v.schemaError) return { key: `se|${v.schemaError}`, build: () => UI.genResult.emptyState({ icon: "alert", title: "读取参数失败", text: v.schemaError, tone: "danger" }) };
      if (S.view === "image") return { key: "loading", build: () => UI.genResult.emptyState({ icon: "sliders", title: "正在读取参数…", text: "读取这个模型的入口参数。" }) };
    }
    if (S.view === "image") return imageLayer(v);
    return resultLayer(v);
  }

  /** The image view: the item of image 1's tray the stage shows (q.stageImage), drawn by the painter (whose mask is
   *  image 1's only); an empty tray is the drop zone. */
  function imageLayer(v) {
    const p = v.roles.primary;
    const on = q.stageImage(v);
    if (!on) return { key: `drop|${p.name}`, build: () => UI.genResult.dropZone({ title: p.tooltip || `把${p.label}拖到这里`, onPick: () => v.form.openPicker(p.name) }) };
    const { item, index } = on;
    const no = `图${index + 1}`;
    if (item.state === "failed") return { key: `fail|${item.key}|${no}|${item.error}`, build: () => UI.genResult.emptyState({ icon: "alert", title: `${no} 上传失败`, text: `${item.error}；在创作栏移除后重新添加`, tone: "danger" }) };
    if (item.state === "uploading" || !item.img) {
      const note = index === 0 && v.roles.mask ? "上传完成后在这里显示，可以直接在图上画遮罩" : "上传完成后在这里显示";
      const data = () => ({ thumb: item.url, w: item.w, h: item.h, pct: item.state === "uploading" ? item.pct : 100, no, note });
      return {
        key: `up|${item.key}`,
        build: () => {
          stage.upload = UI.genResult.uploading(data());
          return stage.upload.el;
        },
        patch: () => stage.upload.patch(data()),
      };
    }
    return { key: "paint", painter: on, build: () => [] };
  }

  /** The image view's badge: 「图1」 (「图1 · 底图」 when item 1 is the base) in the accent, any other image neutral. */
  function imageBadge(v, index) {
    if (index > 0) return { text: `图${index + 1}`, tone: "neutral" };
    return { text: q.baseMarked(v, v.roles.primary) ? "图1 · 底图" : "图1", tone: "accent" };
  }

  /** A job's progress with its stage: the one recorded, or the stage of its last node once the schema is read. */
  function progressOf(v, job) {
    const p = v.progress.get(job.id);
    if (!p || p.stage != null || p.node == null || !v.schema || !own.call(v.schema.node_stages, p.node)) return p || null;
    return { ...p, stage: v.schema.node_stages[p.node] };
  }

  function stagesOf(v, job, failedAt) {
    const p = progressOf(v, job);
    if (!v.schema || !p || p.stage == null) return null;
    return v.schema.stages.map((label, i) => {
      if (failedAt != null && i === p.stage) return { label, state: "failed", prog: failedAt };
      if (i < p.stage || job.status === "completed") return { label, state: "done", prog: null };
      if (i === p.stage && job.status === "in_progress") return { label, state: "cur", prog: p.value != null && p.max ? `第 ${p.value}/${p.max} 步` : "进行中" };
      return { label, state: "pending", prog: null };
    });
  }

  function progressData(v, job) {
    const t = v.t;
    const modeText = job.mode_label ? ` · ${job.mode_label}` : "";
    if (job.status === "pending") {
      return { id: job.id, queued: true, title: "排队中", sub: `${idText(job.id)}${job.ahead != null ? ` · 前面还有 ${job.ahead} 个任务` : ""}`, pct: null, meta: null, stages: null, note: "同一 ComfyUI 的任务按提交顺序执行，网关调用方的任务也在同一队列里。" };
    }
    const p = progressOf(v, job);
    const stages = v.schema ? v.schema.stages : [];
    const started = job.start_time != null ? job.start_time : p && p.started != null ? p.started : null;
    const elapsed = started != null ? `已用 ${deps.fmt.duration(now() - started)}` : null;
    if (!p || p.stage == null) {
      const mine = Boolean(p) || Boolean(v.own && v.own.promptId === job.id);
      return { id: job.id, queued: false, title: "生成中", sub: `${idText(job.id)}${modeText} · ${connLabel(t)}`, pct: null, meta: elapsed, stages: null, note: mine ? null : "这个任务不是本页提交的，只显示状态，没有步骤详情。" };
    }
    const frac = p.value != null && p.max ? p.value / p.max : 0;
    const pct = Math.round(((p.stage + frac) / Math.max(1, stages.length)) * 100);
    const meta = [p.value != null && p.max ? `第 ${p.value}/${p.max} 步` : null, `阶段 ${p.stage + 1}/${stages.length}`, elapsed].filter(Boolean).join(" · ");
    return { id: job.id, queued: false, title: stages[p.stage] || "生成中", sub: `${idText(job.id)}${modeText} · ${connLabel(t)}`, pct, meta, stages: stagesOf(v, job), note: null };
  }

  function resultLayer(v) {
    const job = q.shownJob(v);
    if (!job) {
      return { key: "res-empty", build: () => UI.genResult.emptyState({ icon: "sparkles", title: "还没有结果", text: "写好提示词后点「生成」，进度和结果显示在这里；以前的结果在右侧和「历史」里。" }) };
    }
    if (ACTIVE.has(job.status) && !v.offered) {
      const data = { title: "已不可用", sub: `${idText(job.id)} · ${connLabel(v.t)}`, stages: null, error: null, note: `${v.t.name} 已不可用：${v.t.reason || ""}；这次任务的状态读不到了。` };
      return { key: `lost|${JSON.stringify(data)}`, build: () => UI.genResult.failCard(data) };
    }
    if (ACTIVE.has(job.status)) {
      return {
        key: `prog|${job.id}`, // queued → running is patched in, so the card (and its spinner) is not drawn again
        build: () => {
          stage.progressCard = UI.genResult.progressCard(progressData(v, job), { onCancel: (id) => act.cancelRec(v, id) });
          return stage.progressCard.el;
        },
        patch: () => stage.progressCard.patch(progressData(v, job)),
      };
    }
    if (job.status === "completed" && job.media) return { key: `done|${job.id}|${job.media.url}`, build: () => UI.genResult.media({ url: job.media.url, kind: job.media.kind, alt: `生成结果 ${idText(job.id)}`, onOpen: () => openViewer(v, job.id, { compare: false }) }) };
    const title = deps.labels.jobStatus[job.status] ? deps.labels.jobStatus[job.status].text : job.status;
    const p = v.progress.get(job.id);
    const failedAt = job.status === "failed" ? (p && p.value != null && p.max ? `失败 · 第 ${p.value}/${p.max} 步` : "失败") : "已取消";
    const data = {
      title,
      sub: `${idText(job.id)}${job.end_time != null ? ` · ${deps.fmt.clock(job.end_time)}` : ""} · ${connLabel(v.t)}`,
      stages: stagesOf(v, job, failedAt),
      error: job.error,
      note: job.status === "failed" ? "参数已保留，改好后直接再点「生成」，或点右上角的「再来一次」。" : null,
    };
    return { key: `end|${JSON.stringify(data)}`, build: () => UI.genResult.failCard(data) };
  }

  function dropPainter() {
    if (stage.painter) stage.painter.destroy();
    stage.painter = null;
    stage.painterKey = null;
  }

  function renderLayer(v) {
    const L = stageLayer(v);
    const painting = L.key === "paint";
    el.paintHost.hidden = !painting;
    el.layer.classList.toggle("is-overlay", painting);
    el.layer.classList.toggle("is-history", historyOn(v));
    if (painting) {
      const { item, index } = L.painter;
      const mask = index === 0 ? v.mask : null; // the mask is image 1's
      const pkey = `${v.key}|${item.key}|${mask && mask.baseUrl ? mask.baseUrl : ""}`;
      // a record's mask is the painter's first layer once read; if it cannot be read, image 1 shows without it
      const baseReady = !(mask && mask.baseUrl) || mask.baseImg || mask.state === "failed";
      if (stage.painterKey !== pkey && baseReady) {
        dropPainter();
        stage.painter = Paint.createPainter(el.paintHost, { source: item.img, w: item.w, h: item.h, base: mask ? mask.baseImg : null, ops: mask ? mask.ops : [], enabled: false, badge: imageBadge(v, index), onChange: act.syncPaint });
        stage.painterKey = pkey;
      }
      if (stage.painterKey === pkey) {
        stage.painter.setBadge(imageBadge(v, index)); // the base follows the preview without a new painter
        // a mask the current mode does not use stays kept but is not shown over image 1
        const maskUsed = !(v.roles.mask && q.ignoredOf(v).has(v.roles.mask.name)) || Boolean(S.paint);
        stage.painter.setMaskVisible(index === 0 && S.maskShown && maskUsed);
      }
    }
    const changed = setSlot(el.layer, L.key, L.build);
    if (!changed && L.patch) L.patch();
    if (L.after) L.after();
  }

  function renderFoot(v) {
    const parts = footParts(v);
    setSlot(el.stageFoot, JSON.stringify(parts.key), () => UI.genResult.foot(parts));
  }

  function footParts(v) {
    const keys = (...xs) => ["", "", ...xs];
    if (!v) return { key: keys("none"), left: [], right: [] };
    if (S.paint) {
      const i1 = v.media.get(v.roles.primary.name)[0];
      const legend = h("span", { class: "g-mask-legend" }, h("img", { alt: "导出的遮罩预览", src: S.paint.preview }));
      return {
        key: keys("paint", S.paint.preview),
        left: [legend, `导出与图1 原图同尺寸（${i1.w}×${i1.h}）：白 = 重绘，黑 = 保留`],
        right: [h("kbd", { text: "B" }), "画笔 ", h("kbd", { text: "E" }), "橡皮擦 ", h("kbd", { text: "[" }), h("kbd", { text: "]" }), "大小 ", h("kbd", { text: "Ctrl" }), "+", h("kbd", { text: "Z" }), "撤销 ", h("kbd", { text: "Esc" }), "取消"],
      };
    }
    if (!v.offered || !v.schema) return { key: keys("empty"), left: [], right: [] };
    if (S.view === "image" && v.roles.primary) {
      const on = q.stageImage(v);
      if (!on) {
        const text = `${v.roles.primary.label}可选；放入后图1 显示在这里`;
        return { key: keys("img-none", text), left: [text], right: [] };
      }
      const { item, index } = on;
      if (!item.w) return { key: keys("img-wait"), left: [], right: [] };
      const mask = index === 0 ? v.mask : null; // the mask is image 1's
      const cover = mask && mask.cover != null ? ` · 遮罩覆盖约 ${Math.max(1, Math.round(mask.cover * 100))}%` : mask ? " · 已有遮罩" : "";
      const left = `图${index + 1} · ${item.note || item.fileName} · ${item.w}×${item.h}${cover}`;
      const maskIgnored = Boolean(mask && v.roles.mask && q.ignoredOf(v).has(v.roles.mask.name));
      const right = index > 0 ? (v.roles.mask ? `${v.roles.mask.label}只画在图1 上` : "") : mask && mask.state === "failed" ? mask.error : maskIgnored ? `当前模式不使用${v.roles.mask.label}，已保留` : mask ? "换掉或移除图1 会清除遮罩" : "";
      return { key: keys("img", left, right), left: [h("span", { class: "g-num", text: left })], right: right ? [right] : [] };
    }
    const job = q.shownJob(v);
    if (S.view === "result" && job) return jobFoot(v, job);
    if (S.view === "history") {
      const shown = filtered(v).length;
      const left = `${connLabel(v.t)} · ${v.jobs.length} 条记录${shown !== v.jobs.length ? `（筛选后 ${shown} 条）` : ""}`;
      const right = q.deleteWhat(v).foot;
      return { key: keys("hist", left, right), left: [left], right: [right] };
    }
    return { key: keys("blank"), left: [], right: [] };
  }

  function jobFoot(v, job) {
    const from = job.source_id ? ` · 源自 ${idText(job.source_id)}` : "";
    const mode = job.mode_label ? ` · ${job.mode_label}` : "";
    let left;
    let right = "";
    if (ACTIVE.has(job.status)) {
      left = `${idText(job.id)}${job.create_time != null ? ` · 提交于 ${deps.fmt.clock(job.create_time)}` : ""} · ${connLabel(v.t)}${mode}${from}`;
      right = "可以继续提交，新任务排在队尾";
    } else if (job.status === "completed") {
      const entry = q.detailOf(v, job.id);
      const d = entry && entry.data;
      const size = d && d.width ? ` · ${d.width}×${d.height}` : "";
      const seed = d && d.seed != null ? ` · 种子 ${d.seed}` : "";
      const took = job.start_time != null && job.end_time != null ? ` · 用时 ${deps.fmt.duration(job.end_time - job.start_time)}` : "";
      left = `${idText(job.id)}${size}${mode}${seed}${took} · ${connLabel(v.t)}${from}`;
    } else {
      const meta = deps.labels.jobStatus[job.status];
      left = `${idText(job.id)} · ${meta ? meta.text : job.status}${job.end_time != null ? `于 ${deps.fmt.clock(job.end_time)}` : ""} · ${connLabel(v.t)}`;
    }
    return { key: ["", "", "job", left, right], left: [h("span", { class: "g-num", text: left })], right: right ? [right] : [] };
  }

  function renderStage() {
    const v = S.cur;
    if (S.state === null) return;
    fixView(v);
    el.body.classList.toggle("is-history", historyOn(v));
    el.stage.classList.toggle("is-history", historyOn(v));
    renderHead(v);
    renderLayer(v);
    renderFoot(v);
    renderSide(v);
  }

  /* ==================== rendering: history, detail, recent ==================== */

  /** The history grid and record detail are shown: 历史 is picked and the model's records can be read. */
  const historyOn = (v) => S.view === "history" && Boolean(v) && v.offered;
  const groupOf = (j) => (j.status === "completed" ? "done" : j.status === "failed" ? "failed" : ACTIVE.has(j.status) ? "active" : "other");
  function filtered(v) {
    return v.jobs.filter((j) => (v.hist.mode === "all" || j.mode === v.hist.mode) && (!v.hist.status || groupOf(j) === v.hist.status));
  }
  function histSel(v) {
    const list = filtered(v);
    return list.find((j) => j.id === v.hist.sel) || list[0] || null;
  }

  function badgeOf(j) {
    if (j.status === "failed") return { kind: "failed", text: "失败" };
    if (j.status === "pending") return { kind: "queued", text: "排队中" };
    if (j.status === "cancelled") return { kind: "cancelled", text: "已取消" };
    if (j.status === "in_progress") return { kind: "running", text: "生成中" };
    return null;
  }

  /** A running job's percentage as text, or null while its stage is unknown. Changes with every step, so it is never
   *  part of a slot's key: it is written into the drawn card (the card, its picture and its spinner stay). */
  function pctOf(v, j) {
    if (j.status !== "in_progress") return null;
    const pct = progressData(v, j).pct;
    return pct != null ? `${pct}%` : null;
  }

  function historyLayer(v) {
    const all = v.jobs;
    const modes = [];
    for (const j of all) if (j.mode && !modes.some((m) => m.key === j.mode)) modes.push({ key: j.mode, label: j.mode_label || j.mode });
    const sel = histSel(v);
    const data = {
      modes: [{ key: "all", label: "全部", count: all.length, on: v.hist.mode === "all" }, ...modes.map((m) => ({ ...m, count: all.filter((j) => j.mode === m.key).length, on: v.hist.mode === m.key }))],
      statuses: [["done", "成功"], ["failed", "失败"], ["active", "进行中"]].map(([key, label]) => ({ key, label, count: all.filter((j) => groupOf(j) === key).length, on: v.hist.status === key })),
      cards: filtered(v).map((j) => {
        const entry = v.details.get(j.id);
        const refs = entry && entry.data && entry.data.params && v.roles && v.roles.primary ? entry.data.params[v.roles.primary.name] : null;
        const active = ACTIVE.has(j.status);
        const meta = deps.labels.jobStatus[j.status];
        const time = j.create_time != null ? deps.fmt.clock(j.create_time) : "";
        return {
          id: j.id, no: idText(j.id), fromNo: j.source_id ? idText(j.source_id) : null, label: `${idText(j.id)} · ${time} · ${j.mode_label || ""} · ${meta ? meta.text : j.status}`,
          thumb: j.media && (j.media.kind === "image" || j.media.kind === "video") ? j.media.url : Array.isArray(refs) && refs.length ? refs[0].url : null,
          video: Boolean(j.media && j.media.kind === "video"), dim: !(j.media && (j.media.kind === "image" || j.media.kind === "video")),
          blankIcon: j.media && j.media.kind === "video" ? "film" : "image", badge: badgeOf(j), time, mode: j.mode_label, from: j.source_id,
          selected: Boolean(sel && sel.id === j.id), picked: v.hist.pick.has(j.id), pickable: !active, pickTip: active ? "进行中的任务不能删除，先取消" : `选择 ${idText(j.id)}`,
          del: active ? null : { id: j.id, no: idText(j.id), delTip: q.deleteWhat(v).short },
        };
      }),
      picking: v.hist.pick.size > 0,
      empty: all.length ? { icon: "grid", title: "没有符合筛选的记录", text: "换一个筛选条件，或点「全部」。" } : { icon: "history", title: v.jobsError ? "历史读取失败" : "这里还没有记录", text: v.jobsError || "生成过的任务会出现在这里。" },
    };
    const live = Object.fromEntries(v.jobs.map((j) => [j.id, pctOf(v, j)]).filter(([, text]) => text));
    return {
      key: `hist|${JSON.stringify(data)}`,
      build: () => {
        const box = stage.histHost || (stage.histHost = h("div", { class: "g-hist-host" }));
        UI.genHistory.render(box, { ...data, live }, {
          onMode: (k) => { v.hist.mode = k; renderStage(); },
          onStatus: (k) => { v.hist.status = v.hist.status === k ? null : k; renderStage(); },
          onSelect: (id) => { v.hist.sel = id; renderStage(); },
          onPick: (id, on) => { if (on) v.hist.pick.add(id); else v.hist.pick.delete(id); renderStage(); },
          onDelete: (id) => act.confirmDelete(v, [id]),
        });
        return box;
      },
      patch: () => UI.genHistory.patchCards(stage.histHost, live),
    };
  }

  function fmtValue(p, value) {
    if (value == null) return "—";
    if (p.type === "bool") return value ? "开" : "关";
    if (p.type === "enum") {
      const o = (p.options || []).find((x) => JSON.stringify(x.value) === JSON.stringify(value));
      return o ? o.label : String(value);
    }
    return String(value);
  }

  // 步数 as the run used it (GenerateJobDetailView.steps): the submitted `min` (0) asked for the automatic choice, which
  // is said, with the run's number once it is known — never the submitted 0
  function stepsValue(p, submitted, used) {
    const auto = submitted === p.min;
    if (used == null) return auto ? "自动" : fmtValue(p, submitted);
    return h("span", null, h("span", { class: "g-num", text: String(used) }), auto ? h("span", { class: "g-muted", text: "（自动）" }) : null);
  }

  function detailData(v, job) {
    const entry = q.detailOf(v, job.id);
    const d = entry && entry.data;
    const meta = deps.labels.jobStatus[job.status] || { text: job.status };
    const active = ACTIVE.has(job.status);
    const preview = job.media && (job.media.kind === "image" || job.media.kind === "video")
      ? { url: job.media.url, video: job.media.kind === "video", dim: null, over: null, onOpen: () => openViewer(v, job.id, { compare: false }) }
      : { url: null, dim: d && v.roles && v.roles.primary && d.params && Array.isArray(d.params[v.roles.primary.name]) && d.params[v.roles.primary.name][0] ? d.params[v.roles.primary.name][0].url : null,
          // a running job's percentage is written in by renderSide, not drawn with the detail
          over: active ? { text: job.status === "pending" ? "排队中" : "生成中", spin: true } : job.status === "completed" ? { text: "输出不是图片，可下载或新标签打开" } : { text: job.status === "failed" ? "失败，没有结果" : "已取消，没有结果", tone: "danger" } };
    // the record's own view of the job: a queued or running one has its mode only there (the list has none yet)
    const jm = d && d.job.mode ? d.job : job;
    const kv = [];
    if (jm.mode_label) kv.push(["模式", jm.mode_label]);
    if (d && d.width) kv.push(["输出", h("span", { class: "g-num", text: `${d.width}×${d.height}` })]);
    const seedParam = v.roles ? v.roles.seed : null;
    if (d && d.seed != null) kv.push(["种子", h("span", null, h("span", { class: "g-num", text: String(d.seed) }), seedParam && d.params && d.params[seedParam.name] === seedParam.min ? h("span", { class: "g-muted", text: "（随机得到）" }) : null)]);
    // the params the record's mode did not use are left out (as the manager's preview says for its parameters)
    const ig = q.recordIgnored(v, job.id);
    const unused = (name) => Boolean(ig && ig.set && ig.set.has(name));
    if (d && d.params && v.schema) {
      for (const p of v.schema.params) {
        if (p.type === "media" || (seedParam && p.name === seedParam.name) || (v.roles.text && p.name === v.roles.text.name) || !own.call(d.params, p.name) || unused(p.name)) continue;
        const isSteps = v.roles.steps && p.name === v.roles.steps.name;
        kv.push([p.label, isSteps ? stepsValue(p, d.params[p.name], d.steps) : fmtValue(p, d.params[p.name])]);
      }
    }
    const time = job.create_time != null ? deps.fmt.clock(job.create_time) : "—";
    const took = job.start_time != null && job.end_time != null ? ` · 用时 ${deps.fmt.duration(job.end_time - job.start_time)}` : "";
    kv.push(["时间", h("span", { class: "g-num", text: `${time}${took}` })]);
    if (job.source_id) {
      const link = h("button", { type: "button", class: "g-link g-num" }, icon("from"), idText(job.source_id));
      const known = v.jobs.some((j) => j.id === job.source_id);
      link.addEventListener("click", () => {
        v.hist.sel = job.source_id;
        if (!filtered(v).some((j) => j.id === job.source_id)) v.hist = { ...v.hist, mode: "all", status: null };
        renderStage();
      });
      kv.push(["源自", h("span", null, known ? link : h("span", { class: "g-num", text: idText(job.source_id) }), known ? null : h("span", { class: "g-muted", text: "（已不在历史里）" }))]);
    }
    if (d) kv.push(["提交方", `${SUBMITTER[d.submitter] || d.submitter} · ${connLabel(v.t)}`]);
    const media = [];
    if (d && d.params && v.roles) {
      for (const p of v.roles.media) {
        const refs = d.params[p.name];
        if (!Array.isArray(refs) || !refs.length || unused(p.name)) continue;
        const noun = { image: "图", video: "视频", audio: "音频" }[p.media.kind] || "";
        // the ring: item 1 when the record's own preview says the run made its picture on it
        media.push({ label: p.label, items: refs.map((r, i) => ({ url: p.media.kind === "image" ? r.url : null, label: `${noun}${i + 1}`, tip: `${noun}${i + 1} · ${r.spec}`, first: i === 0 && Boolean(ig && ig.base === p.name) })) });
      }
    }
    const maskRefs = d && d.params && v.roles && v.roles.mask && !unused(v.roles.mask.name) ? d.params[v.roles.mask.name] : null;
    return {
      id: job.id, no: idText(job.id), status: { text: meta.text, tone: JOB_TONE[job.status] || "muted", live: active }, mode: jm.mode_label ? { text: jm.mode_label, icon: MODE_ICON[jm.mode] || "sparkles" } : null,
      time: job.create_time != null ? deps.fmt.clock(job.create_time) : "", preview, error: job.error,
      loading: Boolean(entry && entry.loading && !d),
      loadError: entry && entry.error ? `读取参数失败：${entry.error}` : ig && ig.error ? `读取这条记录的模式失败，参数全部列出：${ig.error}` : null,
      prompt: d && d.params && v.roles && v.roles.text ? { label: v.roles.text.label, text: d.params[v.roles.text.name] || "" } : null,
      kv, media, mask: Array.isArray(maskRefs) && maskRefs.length ? { label: v.roles.mask.label, url: maskRefs[0].url } : null,
      note: active ? "进行中的任务不能删除，先取消。" : q.deleteWhat(v).note,
    };
  }

  function renderSide(v) {
    const history = historyOn(v);
    el.side.setAttribute("aria-label", history ? "记录详情" : "最近结果");
    if (!v) {
      setSlot(el.side, "none", () => []);
      return;
    }
    if (history) {
      const job = histSel(v);
      const data = job ? detailData(v, job) : null;
      const key = `dt|${JSON.stringify(data, (k, x) => (x instanceof Node ? x.textContent : x))}|${job ? JSON.stringify(recView(v, job)) : ""}`;
      setSlot(el.side, key, () => h("div", { class: "g-detail" }, UI.genHistory.detail(data ? { ...data, actions: UI.genResult.recordActions(recView(v, job), { pos: "top" }, { onAction: act.onRecAction }) } : null)));
      const pct = job ? pctOf(v, job) : null;
      UI.genHistory.patchDetail(el.side, pct ? `生成中 ${pct}` : null); // drawn or kept: its percentage is written in
      return;
    }
    const shown = q.shownJob(v);
    const done = v.offered ? q.finished(v) : []; // not offered: the records read before cannot be shown now
    const data = {
      items: done.map((j) => {
        const time = j.end_time != null ? deps.fmt.clock(j.end_time) : j.create_time != null ? deps.fmt.clock(j.create_time) : "";
        return { id: j.id, thumb: j.media.url, video: j.media.kind === "video", time, tip: `${idText(j.id)}${j.mode_label ? ` · ${j.mode_label}` : ""}`, label: `查看 ${idText(j.id)} · ${time}`, selected: Boolean(shown && shown.id === j.id && S.view !== "image"), rec: recView(v, j) };
      }),
      running: v.offered ? v.jobs.filter((j) => ACTIVE.has(j.status)).length : 0,
      total: v.offered ? v.jobs.length : 0,
      info: `${connLabel(v.t)} · 只列成功的，不含网关自测图`,
      empty: v.offered ? "还没有结果" : "暂不可用",
      error: v.jobsError,
    };
    setSlot(el.side, `rr|${JSON.stringify(data)}`, () => {
      const box = stage.railHost || (stage.railHost = h("div", { class: "g-rail-host" }));
      UI.genHistory.recent(box, data, {
        onOpen: (id) => { leavePaint(); v.jobId = id; S.view = "result"; render(); },
        onRunning: () => { leavePaint(); v.jobId = null; S.view = "result"; render(); },
        onAll: () => setView("history"),
        onAction: act.onRecAction,
      });
      return box;
    });
  }

  /* ==================== rendering: composer ==================== */

  /** The composer's place: the form (drawn by generate.js) while the model is offered, else a reason bar. */
  function renderComposer(v) {
    let bar = null;
    if (v && !v.offered) bar = unavailableData(v);
    else if (v && !v.form && v.schemaError) bar = { tone: "danger", title: "读取参数失败", text: v.schemaError, acts: [{ text: "重试", icon: "rotate", onClick: () => act.loadSchema(v) }] };
    el.composerForm.hidden = !(v && v.offered && v.form);
    el.composerBar.hidden = !bar || (S.view === "image" && !v.offered);
    el.composer.hidden = el.composerForm.hidden && el.composerBar.hidden;
    if (bar) setSlot(el.composerBar, `bar|${JSON.stringify(bar, (k, x) => (typeof x === "function" ? undefined : x))}`, () => UI.genResult.unavailable(bar, true));
    if (v) act.pushForm(v); // what the form shows follows the view too (the item shown, the mask's reason)
  }

  function render() {
    renderTop();
    renderStage();
    renderComposer(S.cur);
    refreshViewer();
  }


  /** The 1 s ticker: a running job's elapsed time on its progress card. */
  function tick() {
    const v = S.cur;
    if (!v || S.view !== "result" || el.section.hidden || !stage.progressCard || !el.layer.contains(stage.progressCard.el)) return;
    const job = q.shownJob(v);
    if (job && job.status === "in_progress") stage.progressCard.patch(progressData(v, job));
  }

  /** ctx: {S, el, pop, deps, ACTIVE, q, act} from generate.js. */
  function mount(ctx) {
    ({ S, el, pop, deps, ACTIVE, q, act, viewer } = ctx);
  }

  window.ColabGenerateView = Object.freeze({
    mount, render, renderStage, renderFoot, tick, dropPainter, leavePaint, setView, showImage, openViewer, idText, localStatus,
    painter: () => stage.painter,
  });
})();
