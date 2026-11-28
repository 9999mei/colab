/* Colab GPU Manager — UI v2 frontend wiring (biz layer over manager/web/index.html).
 * Strictly consumes manager/contract.py (§8.2); holds zero placement/lifecycle business rules.
 */
(() => {
  "use strict";

  const POLL_MS = 2000;
  const CHECK_DEBOUNCE_MS = 180;
  const INSPECT_WAIT_TEXT = "正在连接这台机器并检查硬件，通常约 40 秒，最长 3 分钟左右";
  // The idle choice a dialog opens with when nothing (a preset) supplies one.
  const BLANK_IDLE_MINUTES = 30;
  // Per dialog mode: the fit box's verdict lines, its hint while a choice is missing, and the submit button.
  const MODAL_MODE_TEXTS = {
    deploy: {
      fitOk: "✓ 后端核算通过，可立即部署",
      fitNo: "✗ 后端核算未通过，不能部署：",
      incomplete: "请为每台机器选择账号、GPU 及至少 1 个模型，后端将自动核算放置条件。",
      submit: "确定部署",
      saving: "提交部署中…",
    },
    takeover: {
      fitOk: "✓ 后端核算通过，可立即接管",
      fitNo: "✗ 后端核算未通过，不能接管：",
      incomplete: "请至少选择 1 个模型，后端将自动核算放置条件。",
      submit: "确定接管",
      saving: "提交接管中…",
    },
    switch: {
      fitOk: "✓ 后端核算通过，可立即更换",
      fitNo: "✗ 后端核算未通过，不能更换：",
      incomplete: "请至少选择 1 个模型，后端将自动核算放置条件。",
      submit: "确定更换",
      saving: "提交更换中…",
    },
    edit: {
      fitOk: "✓ 后端核算通过，可保存预设",
      fitNo: "✗ 存在放置问题（仍可保存预设，但不能部署）：",
      incomplete: "请为每台机器选择账号、GPU 及至少 1 个模型，后端将自动核算放置条件。",
      submit: "保存预设",
      saving: "保存中…",
    },
  };
  const KIND_ORDER = ["llm", "image", "video"];
  const TABS = ["running", "generate", "presets", "accounts", "gateway", "catalog"];
  const LEGACY_RUNNING_TABS = new Set(["deploy", "overview"]);
  const TERMINAL_PHASES = new Set(["alloc_failed", "ended"]);
  const TESTABLE_ROUTE_KINDS = new Set(["llm", "image", "video"]);

  /* ---------- Authoritative UI label maps (unknown keys pass through verbatim) ---------- */

  const MODEL_KIND_LABELS = { llm: "语言", image: "图像", video: "视频" };
  const BASE_URL_LABELS = { llm: "语言（OpenAI 兼容）", image: "图像", video: "视频" };
  const ENGINE_LABELS = { vllm: "vLLM", comfyui: "ComfyUI" };
  const LOG_SOURCE_LABELS = { local: "本机", agent: "代理", engine: "引擎", gateway: "网关" };
  const LOG_SOURCE_CLS = { local: "ls-local", agent: "ls-agent", engine: "ls-engine", gateway: "ls-gateway" };
  const ENDED_REASON_LABELS = {
    idle: "空闲自动释放",
    user_stop: "用户手动停止",
    cancelled: "已取消申请",
    low_balance: "余额低于阈值自动释放",
    deterministic_failure: "确定性失败自动释放",
    not_serving: "未在服务超时自动释放",
  };

  const AUTH_META = {
    ok: { text: "正常", cls: "tag-ok" },
    reauth_required: { text: "已过期", cls: "tag-danger" },
    unknown: { text: "未刷新", cls: "tag-muted" },
  };

  const PRESET_STATUS_META = {
    undeployed: { text: "未部署", cls: "tag-muted" },
    allocating: { text: "申请中", cls: "tag-info" },
    deploying: { text: "部署中", cls: "tag-info" },
    running: { text: "运行中", cls: "tag-ok" },
    partial: { text: "部分运行", cls: "tag-warn" },
    releasing: { text: "释放中", cls: "tag-warn" },
    attention: { text: "需要关注", cls: "tag-danger" },
  };

  const MACHINE_PHASE_META = {
    allocating: { text: "申请中", cls: "tag-info" },
    alloc_failed: { text: "申请失败", cls: "tag-danger" },
    deploying: { text: "部署中", cls: "tag-info" },
    running: { text: "运行中", cls: "tag-ok" },
    failed: { text: "部署失败", cls: "tag-danger" },
    releasing: { text: "释放中", cls: "tag-warn" },
    release_failed: { text: "释放失败", cls: "tag-danger" },
    ended: { text: "会话已结束", cls: "tag-muted" },
  };

  const MACHINE_ALERT_META = {
    forward_reconnecting: { text: "转发重连中", cls: "tag-warn", danger: false },
    task_lost: { text: "任务丢失", cls: "tag-danger", danger: true },
    vm_unreachable: { text: "暂时失联", cls: "tag-warn", danger: false },
    status_unknown: { text: "状态未知", cls: "tag-warn", danger: true },
    switch_aborted: { text: "更换未进行", cls: "tag-warn", danger: false },
  };

  // A switch shows as 更换中 / 更换失败 in place of its deploying / failed phase (MachineView.switching, FailureView.kind).
  const SWITCHING_META = { text: "更换中", cls: "tag-info" };
  const SWITCH_FAILED_META = { text: "更换失败", cls: "tag-danger" };
  // SwitchView.step → what the machine is doing (an unknown value shows as itself)
  const SWITCH_STEP_LABELS = { stopping: "正在停止原模型（机器保留）", deploying: "正在部署新模型" };
  const SWITCHING_IDLE_TEXT = "更换中：新模型全部就绪前不自动释放，就绪后由代理按所选时间空闲释放";
  const SWITCH_KEPT_TEXT = "更换失败 · 机器保留，仍在计费";

  const INSTANCE_STATE_META = {
    pending: { text: "等待启动", cls: "tag-muted" },
    downloading: { text: "下载中", cls: "tag-info" },
    starting: { text: "启动中", cls: "tag-info" },
    ready: { text: "运行中", cls: "tag-ok" },
    failed: { text: "失败", cls: "tag-danger" },
    stopped: { text: "已停止", cls: "tag-muted" },
    unknown: { text: "未知", cls: "tag-warn" },
  };

  // AllocatingView.wait_reason → why the allocation is waiting for its next attempt (an unknown value shows as itself)
  const ALLOCATION_WAIT_LABELS = {
    no_capacity: "暂时没货",
    network: "申请时网络出错",
    server_error: "Colab 服务器暂时出错（502/504）",
  };

  const ROUTE_STATE_META = {
    available: { text: "可用", cls: "tag-ok" },
    available_unknown: { text: "可用 · 机器状态未知", cls: "tag-warn" },
    allocating: { text: "未就绪 · 申请中", cls: "tag-info" },
    deploying: { text: "未就绪 · 部署中", cls: "tag-info" },
    reconnecting: { text: "未就绪 · 转发重连中", cls: "tag-warn" },
    failed: { text: "不可用 · 部署失败", cls: "tag-danger" },
    releasing: { text: "释放中", cls: "tag-warn" },
    release_failed: { text: "不可用 · 释放失败", cls: "tag-danger" },
    not_running: { text: "未运行", cls: "tag-muted" },
  };

  const JOB_STATUS_META = {
    pending: { text: "排队中", cls: "tag-info" },
    in_progress: { text: "生成中", cls: "tag-info" },
    completed: { text: "完成", cls: "tag-ok" },
    failed: { text: "失败", cls: "tag-danger" },
    cancelled: { text: "已取消", cls: "tag-muted" },
  };

  const MEDIA_KIND_LABELS = { image: "图片", video: "视频", audio: "音频", other: "文件" };

  const enumLabel = (t, k) => (Object.prototype.hasOwnProperty.call(t, k) ? t[k] : String(k));
  const enumMeta = (t, k) =>
    Object.prototype.hasOwnProperty.call(t, k) ? t[k] : { text: String(k), cls: "tag-muted", danger: false };

  /* ---------- DOM & formatting helpers ---------- */

  const qs = (root, sel) => root.querySelector(sel);
  const slot = (root, name) =>
    root && root.nodeType === 1 && root.dataset && root.dataset.slot === name
      ? root
      : root.querySelector(`[data-slot="${name}"]`);
  const setVis = (el, show) => {
    if (el) el.hidden = !show;
  };
  const showError = (el, msg) => {
    if (!el) return;
    el.textContent = msg || "";
    el.hidden = !msg;
  };
  const cloneTemplate = (id) => document.getElementById(id).content.firstElementChild.cloneNode(true);
  const setTag = (el, text, cls) => {
    el.textContent = text;
    el.className = cls ? `tag ${cls}` : "tag";
  };
  const setMiniPill = (el, text, cls) => {
    el.textContent = text;
    el.className = cls ? `mini-pill ${cls}` : "mini-pill";
  };
  const nowSec = () => Date.now() / 1000;
  // A machine stopped while it was still being requested: no VM was started, so there is no forward or session to stop.
  const isCancellingRequest = (m) => m.phase === "releasing" && m.started_at == null;
  const CANCEL_REQUEST_TEXT = "正在取消申请…";
  const isRouteAvailable = (r) => r.state === "available" || r.state === "available_unknown";
  const isSwitchFailure = (m) => m.phase === "failed" && Boolean(m.failure) && m.failure.kind === "switch";
  const machinePhaseMeta = (m) =>
    m.switching ? SWITCHING_META : isSwitchFailure(m) ? SWITCH_FAILED_META : enumMeta(MACHINE_PHASE_META, m.phase);

  function fmtNum(val) {
    if (val == null || Number.isNaN(Number(val))) return "—";
    const n = Number(val);
    return Number.isInteger(n) ? String(n) : Number(n.toFixed(1)).toString();
  }

  function fmtDuration(seconds) {
    const s = Math.max(0, Math.floor(seconds));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const rem = s % 60;
    if (h > 0) return `${h} 小时 ${m} 分`;
    if (m > 0) return `${m} 分 ${rem} 秒`;
    return `${rem} 秒`;
  }

  function fmtMmSs(seconds) {
    const s = Math.max(0, Math.ceil(seconds));
    return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
  }

  function fmtShortRemain(seconds) {
    const s = Math.max(0, Math.ceil(seconds));
    return s < 90 ? `${s} 秒` : `${Math.ceil(s / 60)} 分钟`;
  }

  function fmtClock(tsSec) {
    const d = new Date(tsSec * 1000);
    return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
  }

  function pctTone(pct) {
    if (pct >= 92) return "is-over";
    if (pct >= 80) return "is-high";
    return "";
  }

  function setResBar(barEl, fillEl, pct, forceOver) {
    const clamped = Math.max(0, Math.min(100, Number.isFinite(pct) ? pct : 0));
    fillEl.style.setProperty("--v", `${clamped.toFixed(1)}%`);
    barEl.classList.toggle("is-over", Boolean(forceOver) || clamped >= 92);
    barEl.classList.toggle("is-high", !forceOver && clamped >= 80 && clamped < 92);
  }

  function maskedAccount(email, accountMap) {
    const a = accountMap.get(email);
    return a ? a.email_masked : email;
  }

  function groupModelsByKind(models) {
    const map = new Map();
    for (const m of models || []) {
      if (!map.has(m.kind)) map.set(m.kind, []);
      map.get(m.kind).push(m);
    }
    const keys = [...KIND_ORDER.filter((k) => map.has(k)), ...Array.from(map.keys()).filter((k) => !KIND_ORDER.includes(k))];
    return keys.map((kind) => ({ kind, models: map.get(kind) }));
  }

  function syncKeyedChildren(container, nodeMap, orderedKeys) {
    const keep = new Set(orderedKeys);
    for (const [k, node] of nodeMap.entries()) {
      if (!keep.has(k)) {
        node.remove();
        nodeMap.delete(k);
      }
    }
    let cursor = container.firstElementChild;
    for (const k of orderedKeys) {
      const node = nodeMap.get(k);
      if (!node) continue;
      if (node !== cursor) container.insertBefore(node, cursor);
      else cursor = cursor.nextElementSibling;
    }
  }

  function pruneMapKeys(map, keepSet) {
    for (const k of Array.from(map.keys())) {
      if (!keepSet.has(k)) map.delete(k);
    }
  }

  function formatLogSrc(src, tag) {
    const base = enumLabel(LOG_SOURCE_LABELS, src);
    const cleanTag = tag ? String(tag) : "";
    const same = !cleanTag || cleanTag === src || cleanTag === base;
    return same ? `[${base}]` : `[${base}/${cleanTag}]`;
  }

  function formatMediaDone(inst) {
    return inst.kind === "video" ? `已出视频 ${inst.images_done} 条` : `已出图 ${inst.images_done} 张`;
  }

  function computeMachineElapsed(m, now) {
    if (m.phase === "allocating" || m.phase === "alloc_failed" || m.started_at == null) return null;
    if (TERMINAL_PHASES.has(m.phase)) {
      // NB-1: Strictly freeze terminal duration at ended_at ?? data_at; never fall back to wall-clock now.
      const endTs = m.ended_at != null ? m.ended_at : m.data_at;
      if (endTs == null) return null;
      return { prefix: "运行 ", text: fmtDuration(endTs - m.started_at) };
    }
    // a switch runs on a machine that has been running all along
    const firstDeploy = (m.phase === "deploying" && !m.switching) || (m.phase === "failed" && !isSwitchFailure(m));
    const prefix = firstDeploy ? "已用 " : "已运行 ";
    return { prefix, text: fmtDuration(now - m.started_at) };
  }

  function stepPercent(steps) {
    if (!steps || steps.length === 0) return null;
    const curIdx = steps.findIndex((s) => s.state === "current");
    if (curIdx >= 0) {
      const prog = steps[curIdx].progress || "";
      const pctMatch = /(\d+(?:\.\d+)?)\s*%/.exec(prog);
      if (pctMatch) return Math.max(0, Math.min(100, Number(pctMatch[1])));
      return Math.round(((curIdx + 0.5) / steps.length) * 100);
    }
    const doneCount = steps.filter((s) => s.state === "done").length;
    return doneCount > 0 ? Math.round((doneCount / steps.length) * 100) : null;
  }

  /* ---------- HTTP API client (shared: manager/web/api.js) ---------- */

  const { apiFetch } = window.ColabApi;
  const { reasonList } = window.ColabUI.catalogCommon;
  const { switchParts } = window.ColabUI;

  async function copyString(text, btn) {
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      if (btn) {
        const orig = btn.dataset.origLabel || btn.textContent;
        btn.dataset.origLabel = orig;
        btn.textContent = "已复制";
        clearTimeout(btn._copyTimer);
        btn._copyTimer = setTimeout(() => {
          btn.textContent = orig;
        }, 1200);
      }
    } catch (_err) {
      if (btn) {
        const orig = btn.dataset.origLabel || btn.textContent;
        btn.dataset.origLabel = orig;
        btn.textContent = "复制失败";
        clearTimeout(btn._copyTimer);
        btn._copyTimer = setTimeout(() => {
          btn.textContent = orig;
        }, 1600);
      }
    }
  }

  /* ---------- Client UI state ---------- */

  const ui = {
    state: null,
    activeTab: "running",
    runningSub: "active", // "active" | "history"
    drawerMachineId: null,
    logFilter: "all", // "all" | "local" | "agent" | "engine" | "gateway"
    pendingScrollId: null,
    pollTimer: null,
    pollInFlight: false,
    pollPending: false,
    clearEndedBusy: false,
    clearEndedError: null,
    accountNodes: new Map(),
    presetRowNodes: new Map(),
    machineRowNodes: new Map(),
    unmanagedNodes: new Map(),
    accountErrors: new Map(),
    accountBusy: new Set(),
    presetErrors: new Map(),
    presetBusy: new Set(),
    machineActionErrors: new Map(),
    machineStopBusy: new Set(),
    idleErrors: new Map(),
    idleBusy: new Set(),
    unmanagedErrors: new Map(),
    unmanagedBusy: new Map(), // unmanagedKey -> "inspect" | "release"
    logs: new Map(), // mid -> { next, truncated, inFlight, lines, error }
    oauth: { flowId: null, url: null, reauthEmail: null, reauthMasked: null, loading: false, submitting: false },
    gateway: { revealedKey: null, busy: false, testingModel: null },
    modal: {
      open: false,
      mode: "deploy", // "deploy" | "edit" | "takeover" | "switch"
      presetId: null,
      inspection: null, // takeover mode: the InspectionView the dialog was opened from
      machine: null, // switch mode: the MachineView being switched, as the latest state shows it
      name: "",
      idleMinutes: BLANK_IDLE_MINUTES,
      machines: [],
      updatePreset: false,
      fit: null,
      checking: false,
      checkTimer: null,
      checkSeq: 0,
      saving: false,
      error: null,
    },
  };

  /* ---------- Tab navigation & URL hash persistence ---------- */

  function parseRouteHash(hash) {
    const raw = String(hash || "").replace(/^#/, "");
    if (!raw) return { tab: "running", anchor: null };
    const m = /^tab=([a-z]+)(?:&|$)/.exec(raw);
    if (m) {
      if (TABS.includes(m[1])) return { tab: m[1], anchor: null };
      if (LEGACY_RUNNING_TABS.has(m[1])) return { tab: "running", anchor: null };
      return { tab: "running", anchor: null };
    }
    if (TABS.includes(raw)) return { tab: raw, anchor: raw };
    if (LEGACY_RUNNING_TABS.has(raw)) return { tab: "running", anchor: null };
    if (raw.startsWith("acct-")) return { tab: "accounts", anchor: raw };
    if (raw === "unmanaged" || raw.startsWith("m-")) return { tab: "running", anchor: raw };
    return { tab: "running", anchor: null };
  }

  function switchTab(tab, opts) {
    const o = opts || {};
    const next = TABS.includes(tab) ? tab : "running";
    ui.activeTab = next;

    for (const btn of document.querySelectorAll('.nav-item[data-tab]')) {
      const active = btn.dataset.tab === next;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
    for (const view of document.querySelectorAll("section.view[data-view]")) {
      view.hidden = view.dataset.view !== next;
    }
    syncNavRail();

    if (!o.skipHash) {
      const targetHash = `#tab=${next}`;
      if (location.hash !== targetHash) history.replaceState(null, "", targetHash);
    }
    if (o.scrollId) scrollToAnchor(o.scrollId);
  }

  /** While 生成 is open the nav is a 64 px icon rail: each item's name and badge go into its tooltip. */
  function syncNavRail() {
    const rail = ui.activeTab === "generate";
    document.getElementById("app").classList.toggle("is-rail", rail);
    for (const btn of document.querySelectorAll(".nav-item[data-tab]")) {
      const badge = btn.querySelector(".nav-badge");
      const name = btn.querySelector(".nav-text").textContent;
      if (rail) {
        btn.dataset.tip = badge && !badge.hidden ? `${name} · ${badge.textContent}` : name;
        btn.dataset.tipPos = "right";
      } else {
        delete btn.dataset.tip;
        delete btn.dataset.tipPos;
      }
    }
  }

  function focusMachineById(mid) {
    if (!mid) return;
    const m = ui.state && (ui.state.machines || []).find((x) => x.id === mid);
    if (m) {
      ui.runningSub = TERMINAL_PHASES.has(m.phase) ? "history" : "active";
    }
    ui.drawerMachineId = mid;
    switchTab("running");
    if (ui.state) rerenderRunning();
    scrollToAnchor(`m-${mid}`);
    pollMachineLog(mid);
  }

  function scrollToAnchor(id) {
    const el = document.getElementById(id);
    if (el && !el.hidden) el.scrollIntoView({ block: "nearest" });
  }

  function navigateToAnchor(anchorHref) {
    const parsed = parseRouteHash(anchorHref);
    if (parsed.anchor && parsed.anchor.startsWith("m-")) {
      focusMachineById(parsed.anchor.slice(2));
      return;
    }
    switchTab(parsed.tab, { scrollId: parsed.anchor });
  }

  /* ---------- Top-level render ---------- */

  function renderAll(state) {
    ui.state = state;
    document.getElementById("app").removeAttribute("aria-busy");

    const accountMap = new Map(state.accounts.map((a) => [a.email, a]));
    const gpuMap = new Map(state.catalog.gpus.map((g) => [g.id, g]));
    const modelMap = new Map(state.catalog.models.map((m) => [m.id, m]));

    if (ui.pendingScrollId) {
      const targetId = ui.pendingScrollId;
      ui.pendingScrollId = null;
      if (targetId.startsWith("m-")) {
        const mid = targetId.slice(2);
        const found = (state.machines || []).find((x) => x.id === mid);
        if (found) {
          ui.runningSub = TERMINAL_PHASES.has(found.phase) ? "history" : "active";
          ui.drawerMachineId = mid;
        }
      }
      requestAnimationFrame(() => scrollToAnchor(targetId));
    }

    renderNav(state);
    renderRunningPage(state, accountMap, gpuMap);
    renderPresetsPage(state, accountMap, gpuMap, modelMap);
    renderAccounts(state.accounts);
    renderGateway(state.gateway);
    window.ColabPageAccess.update(state.page_access);
    renderCatalog(state.catalog);
    window.ColabGenerate.update(state);
    if (ui.modal.open) renderModal(false);
  }

  function rerenderRunning() {
    if (!ui.state) return;
    renderRunningPage(
      ui.state,
      new Map(ui.state.accounts.map((a) => [a.email, a])),
      new Map(ui.state.catalog.gpus.map((g) => [g.id, g]))
    );
  }

  /* ---------- Left 5-TAB sidebar badges & gateway footer ---------- */

  function setNavBadge(slotName, text, cls) {
    const el = slot(document, slotName);
    if (!el) return;
    if (!text) {
      setVis(el, false);
      return;
    }
    el.textContent = text;
    el.className = cls ? `nav-badge num ${cls}` : "nav-badge num";
    setVis(el, true);
  }

  function renderNav(state) {
    const machines = state.machines || [];
    const activeMachines = machines.filter((m) => !TERMINAL_PHASES.has(m.phase));
    const runningCount = activeMachines.filter((m) => m.phase === "running").length;
    const problemMachines = activeMachines.filter((m) => m.phase === "failed" || m.phase === "release_failed" || Boolean(m.alert)).length;
    const todoCount = (state.todo || []).length;

    if (todoCount > 0) setNavBadge("nav-badge-running", `需处理 ${todoCount}`, "tag-warn");
    else if (problemMachines > 0) setNavBadge("nav-badge-running", `${activeMachines.length}`, "tag-danger");
    else if (runningCount > 0) setNavBadge("nav-badge-running", `${activeMachines.length}`, "tag-ok");
    else if (activeMachines.length > 0) setNavBadge("nav-badge-running", `${activeMachines.length}`, "tag-info");
    else setNavBadge("nav-badge-running", null);

    const presets = state.presets || [];
    const refusedCount = presets.filter((p) => p.fit && !p.fit.ok).length;
    if (refusedCount > 0) setNavBadge("nav-badge-presets", `放不下 ${refusedCount}`, "tag-danger");
    else if (presets.length > 0) setNavBadge("nav-badge-presets", String(presets.length), "");
    else setNavBadge("nav-badge-presets", null);

    const accounts = state.accounts || [];
    const reauthCount = accounts.filter((a) => a.auth === "reauth_required").length;
    const lowCount = accounts.filter((a) => a.below_threshold).length;
    if (reauthCount > 0) setNavBadge("nav-badge-accounts", `过期 ${reauthCount}`, "tag-danger");
    else if (lowCount > 0) setNavBadge("nav-badge-accounts", `低余额 ${lowCount}`, "tag-warn");
    else if (accounts.length > 0) setNavBadge("nav-badge-accounts", String(accounts.length), "");
    else setNavBadge("nav-badge-accounts", null);

    const routes = (state.gateway && state.gateway.routes) || [];
    const availRoutes = routes.filter(isRouteAvailable).length;
    setNavBadge(
      "nav-badge-gateway",
      routes.length > 0 ? `${availRoutes}/${routes.length}` : null,
      availRoutes > 0 ? "tag-ok" : ""
    );

    const offered =
      activeMachines.reduce((n, m) => n + (m.instances || []).filter((i) => i.generate && i.generate.allowed).length, 0) +
      state.local_comfy.models.filter((m) => m.generate.allowed).length;
    setNavBadge("nav-badge-generate", offered > 0 ? String(offered) : null, offered > 0 ? "tag-ok" : "");

    const models = (state.catalog && state.catalog.models) || [];
    if (state.catalog && state.catalog.error) setNavBadge("nav-badge-catalog", "出错", "tag-danger");
    else if (models.length > 0) setNavBadge("nav-badge-catalog", String(models.length), "");
    else setNavBadge("nav-badge-catalog", null);

    const gwAddr = (state.gateway && (state.gateway.lan_url || state.gateway.local_url)) || "—";
    slot(document, "nav-gateway-addr").textContent = gwAddr.replace(/^https?:\/\//, "");
    syncNavRail();
  }

  /* ---------- 1. Running TAB (table + active/history + right log drawer) ---------- */

  function renderRunningSummary(state) {
    const machines = state.machines || [];
    const running = machines.filter((m) => m.phase === "running").length;
    const deploying = machines.filter((m) => m.phase === "deploying" && !m.switching).length;
    const switching = machines.filter((m) => m.switching).length;
    const allocating = machines.filter((m) => m.phase === "allocating").length;
    const failed = machines.filter((m) => m.phase === "failed" && !isSwitchFailure(m)).length;
    const switchFailed = machines.filter(isSwitchFailure).length;
    const releasing = machines.filter((m) => m.phase === "releasing").length;
    const relFail = machines.filter((m) => m.phase === "release_failed").length;

    slot(document, "sum-running").textContent = String(running);
    const extraParts = [];
    if (deploying) extraParts.push(`${deploying} 台部署中`);
    if (switching) extraParts.push(`${switching} 台更换中`);
    if (allocating) extraParts.push(`${allocating} 台申请中`);
    if (failed) extraParts.push(`${failed} 台部署失败`);
    if (switchFailed) extraParts.push(`${switchFailed} 台更换失败`);
    if (releasing) extraParts.push(`${releasing} 台释放中`);
    if (relFail) extraParts.push(`${relFail} 台释放失败`);
    const extraEl = slot(document, "sum-running-extra");
    if (extraParts.length > 0) {
      extraEl.textContent = `（${extraParts.join(" · ")}）`;
      setVis(extraEl, true);
    } else {
      setVis(extraEl, false);
    }

    // Account-level burn rate only (never sum overlapping per-machine spends).
    const accounts = state.accounts || [];
    const hasReauth = accounts.some((a) => a.auth === "reauth_required");
    const knownRates = accounts.map((a) => a.rate_hourly).filter((r) => typeof r === "number");
    const rateEl = slot(document, "sum-rate");
    if (knownRates.length === 0) {
      rateEl.textContent = "—";
    } else {
      const total = knownRates.reduce((acc, v) => acc + v, 0);
      rateEl.textContent = hasReauth ? `${total.toFixed(2)}+` : total.toFixed(2);
    }

    const routes = (state.gateway && state.gateway.routes) || [];
    const avail = routes.filter(isRouteAvailable).length;
    slot(document, "sum-routes").textContent = `${avail} / ${routes.length}`;

    const todoCount = (state.todo || []).length;
    const todoEl = slot(document, "sum-todo");
    todoEl.textContent = String(todoCount);
    todoEl.classList.toggle("summary-warn", todoCount > 0);
  }

  function renderTodo(items) {
    const box = slot(document, "todo-box");
    const list = slot(document, "todo-list");
    setVis(box, items.length > 0);
    if (items.length === 0) {
      list.textContent = "";
      return;
    }
    const frag = document.createDocumentFragment();
    for (const item of items) {
      const li = cloneTemplate("tpl-todo-item");
      const link = slot(li, "todo-link");
      const txt = slot(li, "todo-text");
      if (item.anchor) {
        link.href = item.anchor;
        link.textContent = item.message;
        setVis(link, true);
        setVis(txt, false);
      } else {
        txt.textContent = item.message;
        setVis(txt, true);
        setVis(link, false);
      }
      frag.appendChild(li);
    }
    list.textContent = "";
    list.appendChild(frag);
  }

  function renderOnboarding(state, showOnboarding, canDeploy) {
    setVis(slot(document, "onboarding-card"), showOnboarding);
    if (!showOnboarding) return;

    const hasAcct = state.accounts.length > 0;
    const hasPreset = state.presets.length > 0;

    slot(document, "step-add-account").classList.toggle("is-done", hasAcct);
    slot(document, "step-add-account-desc").textContent = hasAcct
      ? `· 已添加 ${state.accounts.length} 个账号`
      : "· 至少一个开通付费套餐的 Google 账号";
    const bAcct = slot(document, "btn-step-account");
    bAcct.textContent = hasAcct ? "管理账号" : "去添加";
    bAcct.className = hasAcct ? "btn btn-sm" : "btn btn-primary btn-sm";

    slot(document, "step-create-preset").classList.toggle("is-done", hasPreset);
    slot(document, "step-create-preset-desc").textContent = hasPreset
      ? `· 已创建 ${state.presets.length} 个预设`
      : "· 保存常用机型、账号与模型组合，也可直接点击右上角「部署设备」";
    const bPreset = slot(document, "btn-step-preset");
    bPreset.disabled = !canDeploy;
    bPreset.textContent = !hasAcct ? "先添加账号" : state.catalog.error ? "目录出错" : hasPreset ? "管理预设" : "去新建";
    bPreset.className = hasAcct && !hasPreset && canDeploy ? "btn btn-primary btn-sm" : "btn btn-sm";

    const bDep = slot(document, "btn-step-deploy");
    bDep.disabled = !canDeploy;
    bDep.textContent = !hasAcct ? "先添加账号" : state.catalog.error ? "目录出错" : "直接部署";
    bDep.className = hasAcct && hasPreset && canDeploy ? "btn btn-primary btn-sm" : "btn btn-sm";
  }

  function renderRunningPage(state, accountMap, gpuMap) {
    setVis(slot(document, "running-loading"), false);

    const machines = state.machines || [];
    const activeMachines = machines.filter((m) => !TERMINAL_PHASES.has(m.phase));
    const historyMachines = machines.filter((m) => TERMINAL_PHASES.has(m.phase));

    // Close drawer automatically if the viewed machine no longer exists (e.g. after DELETE /api/machines/ended).
    if (ui.drawerMachineId && !machines.some((m) => m.id === ui.drawerMachineId)) {
      ui.drawerMachineId = null;
    }

    const activeIds = new Set(machines.map((m) => m.id));
    pruneMapKeys(ui.machineActionErrors, activeIds);
    pruneMapKeys(ui.idleErrors, activeIds);
    pruneMapKeys(ui.logs, activeIds);

    const catErr = Boolean(state.catalog.error);
    const canDeploy = !catErr && state.accounts.length > 0 && state.catalog.models.length > 0;
    const deployBtn = slot(document, "btn-open-deploy");
    deployBtn.disabled = !canDeploy;
    deployBtn.title = catErr
      ? "模型目录读取失败"
      : state.accounts.length === 0
      ? "先在「账号」页添加账号"
      : state.catalog.models.length === 0
      ? "模型目录为空"
      : "";

    const showOnboarding = machines.length === 0 && (state.accounts.length === 0 || state.presets.length === 0);
    // NB-3: Keep subbar & table visible whenever any machine exists (including history-only with 0 accounts)
    // or when onboarding is complete.
    const showListArea = machines.length > 0 || !showOnboarding;

    setVis(slot(document, "running-summary"), showListArea || (state.todo || []).length > 0);
    renderRunningSummary(state);

    renderTodo(state.todo || []);
    setVis(slot(document, "running-catalog-alert"), catErr);
    renderUnmanaged(state.unmanaged || [], accountMap);
    const hasNotices = (state.todo || []).length > 0 || catErr || (state.unmanaged || []).length > 0;
    setVis(slot(document, "running-notices"), hasNotices);

    renderOnboarding(state, showOnboarding, canDeploy);

    setVis(slot(document, "running-subbar"), showListArea);
    setVis(slot(document, "machines-panel"), showListArea);

    slot(document, "cnt-active").textContent = String(activeMachines.length);
    slot(document, "cnt-history").textContent = String(historyMachines.length);

    const btnActive = slot(document, "sub-btn-active");
    const btnHistory = slot(document, "sub-btn-history");
    btnActive.classList.toggle("is-active", ui.runningSub === "active");
    btnActive.setAttribute("aria-selected", ui.runningSub === "active" ? "true" : "false");
    btnHistory.classList.toggle("is-active", ui.runningSub === "history");
    btnHistory.setAttribute("aria-selected", ui.runningSub === "history" ? "true" : "false");

    const clearBtn = slot(document, "btn-clear-ended");
    const showClear = ui.runningSub === "history" && historyMachines.length > 0;
    setVis(clearBtn, showClear);
    clearBtn.disabled = ui.clearEndedBusy;
    clearBtn.textContent = ui.clearEndedBusy ? "清空中…" : "清空已结束";
    showError(slot(document, "clear-ended-error"), ui.clearEndedError);

    const visibleRows = ui.runningSub === "active" ? activeMachines : historyMachines;
    const tbody = slot(document, "machines-tbody");
    const wrap = slot(document, "machines-table-wrap");
    const emptyEl = slot(document, "machines-empty");

    if (visibleRows.length === 0) {
      syncKeyedChildren(tbody, ui.machineRowNodes, []);
      setVis(wrap, false);
      setVis(emptyEl, true);
      slot(document, "machines-empty-text").textContent =
        ui.runningSub === "active"
          ? historyMachines.length > 0
            ? `当前没有活跃设备。可点击右上角「+ 部署设备」，或切换到「历史已结束 (${historyMachines.length})」查看归档记录。`
            : "当前没有活跃设备。点击右上角「+ 部署设备」即可选择预设或自定义启动。"
          : "暂无历史已结束记录。";
    } else {
      setVis(wrap, true);
      setVis(emptyEl, false);
      const now = nowSec();
      const keys = visibleRows.map((m) => {
        let row = ui.machineRowNodes.get(m.id);
        if (!row) {
          row = cloneTemplate("tpl-machine-row");
          ui.machineRowNodes.set(m.id, row);
        }
        patchMachineRow(row, m, accountMap, gpuMap, now);
        return m.id;
      });
      syncKeyedChildren(tbody, ui.machineRowNodes, keys);
    }

    renderDrawer(state, accountMap, gpuMap);
  }

  // A machine taken over from the web page shows the VRAM its inspection measured; any other, the catalog's
  // figure for its GPU. `takeover` is absent on a manager that predates take-over: treated as not taken over.
  function machineVramGib(m, gpuMap) {
    if (m.takeover) return m.takeover.vram_gib;
    const gpuInfo = gpuMap.get(m.gpu);
    return gpuInfo ? gpuInfo.vram_gib : null;
  }

  // 更换模型 is offered on a machine that has not ended; MachineView.switch says whether it may run now and, if not,
  // why (shown next to the button as reasonText(reason) and named as the button's description).
  function patchSwitchAction(btn, reasonEl, m, reasonText) {
    const shown = !TERMINAL_PHASES.has(m.phase);
    const blocked = shown && !m.switch.allowed;
    const reason = blocked ? m.switch.reason : null;
    setVis(btn, shown);
    btn.disabled = blocked;
    if (reason) btn.setAttribute("aria-describedby", reasonEl.id);
    else btn.removeAttribute("aria-describedby");
    reasonEl.textContent = reason ? reasonText(reason) : "";
    setVis(reasonEl, Boolean(reason));
  }

  // The idle choice of a machine (row and drawer). During a switch it cannot change (the manager refuses) and shows the
  // minutes the switch applies once the new models are ready (SwitchView.idle_minutes).
  function patchIdleSelect(sel, m) {
    const sw = m.switching;
    const after = slot(sel, "idle-after-switch");
    after.textContent = !sw ? "" : sw.idle_minutes === 0 ? "就绪后不自动释放" : `就绪后为 ${sw.idle_minutes} 分钟`;
    sel.value = sw ? after.value : String(m.idle.minutes);
    sel.disabled = Boolean(sw) || ui.idleBusy.has(m.id);
  }

  function patchMachineRow(row, m, accountMap, gpuMap, now) {
    row.id = `m-${m.id}`;
    row.dataset.machineId = m.id;
    const isSel = ui.drawerMachineId === m.id;
    row.classList.toggle("is-selected", isSel);

    const vramGib = machineVramGib(m, gpuMap);
    const vramLabel = vramGib !== null ? ` · ${fmtNum(vramGib)}G` : "";
    slot(row, "mr-title").textContent = m.preset_name;
    slot(row, "mr-gpu").textContent = `${m.gpu}${vramLabel}`;
    setVis(slot(row, "mr-takeover-tag"), Boolean(m.takeover));
    setVis(slot(row, "mr-highmem-tag"), Boolean(m.high_mem));

    const modelsWrap = slot(row, "mr-models");
    modelsWrap.textContent = "";
    const insts = m.instances || [];
    if (insts.length > 0) {
      const frag = document.createDocumentFragment();
      for (const inst of insts) {
        const line = cloneTemplate("tpl-machine-row-model");
        slot(line, "mrm-name").textContent = inst.name;
        slot(line, "mrm-served").textContent = inst.served_name;

        const stEl = slot(line, "mrm-state");
        const im = enumMeta(INSTANCE_STATE_META, inst.state);
        const stTxt = inst.progress ? `${im.text} ${inst.progress}` : im.text;
        setMiniPill(stEl, stTxt, im.cls);
        setVis(stEl, true);

        const bkEl = slot(line, "mrm-backend");
        if (inst.compute_backend) {
          const slow = inst.compute_backend !== "cuda";
          setMiniPill(bkEl, slow ? `计算后端 ${inst.compute_backend}（慢路径）` : `计算后端 ${inst.compute_backend}`, slow ? "tag-warn" : "");
          setVis(bkEl, true);
        } else {
          setVis(bkEl, false);
        }

        const cntEl = slot(line, "mrm-images-done");
        if (inst.images_done != null) {
          cntEl.textContent = formatMediaDone(inst);
          setVis(cntEl, true);
        } else {
          setVis(cntEl, false);
        }
        frag.appendChild(line);
      }
      modelsWrap.appendChild(frag);
    }

    const acctObj = accountMap.get(m.account);
    const masked = maskedAccount(m.account, accountMap);
    slot(row, "mr-account").textContent = masked;
    const acctSubEl = slot(row, "mr-account-sub");
    let compactSub = masked;
    if (acctObj) {
      let subTxt = "";
      let subCls = "acct-sub num";
      if (acctObj.auth === "reauth_required") {
        subTxt = "授权已过期";
        subCls = "acct-sub num is-danger";
      } else if (acctObj.balance != null) {
        subTxt = acctObj.below_threshold ? `余 ${acctObj.balance.toFixed(2)} · 低余额` : `余 ${acctObj.balance.toFixed(2)}`;
        if (acctObj.below_threshold) subCls = "acct-sub num is-warn";
      }
      acctSubEl.className = subCls;
      acctSubEl.textContent = subTxt;
      setVis(acctSubEl, Boolean(subTxt));
      if (subTxt) compactSub = `${masked} · ${subTxt}`;
    } else {
      setVis(acctSubEl, false);
    }
    slot(row, "mr-compact-acct").textContent = compactSub;

    // Status column
    const pMeta = machinePhaseMeta(m);
    const phaseTag = slot(row, "mr-phase");
    phaseTag.className = pMeta.cls ? `tag ${pMeta.cls}` : "tag";
    slot(row, "mr-phase-text").textContent = pMeta.text;

    const alertTag = slot(row, "mr-alert-tag");
    if (m.alert) {
      const aMeta = enumMeta(MACHINE_ALERT_META, m.alert.kind);
      setTag(alertTag, aMeta.text, aMeta.cls);
      setVis(alertTag, true);
    } else {
      setVis(alertTag, false);
    }

    const subEl = slot(row, "mr-sub");
    const errEl = slot(row, "mr-err");
    const progWrap = slot(row, "mr-prog");
    const progFill = slot(row, "mr-prog-fill");
    setVis(subEl, false);
    setVis(errEl, false);
    setVis(progWrap, false);

    const elapsed = computeMachineElapsed(m, now);
    if (m.phase === "allocating") {
      const a = m.allocating;
      const retry = a && a.next_retry_at != null ? `，${fmtMmSs(a.next_retry_at - now)} 后重试` : "";
      // wait_reason is set exactly while waiting for the next attempt; null (or absent) while an attempt is in flight
      subEl.textContent = !a
        ? `正在申请 ${m.gpu}…`
        : a.wait_reason != null
        ? `${enumLabel(ALLOCATION_WAIT_LABELS, a.wait_reason)} · 第 ${a.attempt} 次重试${retry}`
        : `正在申请 ${m.gpu} · 第 ${a.attempt} 次`;
      setVis(subEl, true);
    } else if (m.phase === "alloc_failed") {
      errEl.textContent = (m.failure && m.failure.message) || "申请 GPU 失败";
      setVis(errEl, true);
    } else if (m.phase === "deploying") {
      const steps = m.steps || [];
      const curIdx = steps.findIndex((s) => s.state === "current");
      const sw = m.switching;
      if (sw && sw.step === "stopping") {
        subEl.textContent = enumLabel(SWITCH_STEP_LABELS, sw.step);
      } else if (curIdx >= 0) {
        const cs = steps[curIdx];
        subEl.textContent = `步骤 ${curIdx + 1}/${steps.length} · ${cs.label}${cs.progress ? ` · ${cs.progress}` : ""}`;
      } else if (sw) {
        subEl.textContent = enumLabel(SWITCH_STEP_LABELS, sw.step);
      } else {
        subEl.textContent = elapsed ? `${elapsed.prefix}${elapsed.text}` : "正在部署…";
      }
      setVis(subEl, true);
      const pct = stepPercent(steps);
      if (pct != null) {
        progFill.style.setProperty("--v", `${pct}%`);
        setVis(progWrap, true);
      }
    } else if (m.phase === "running") {
      const parts = [];
      if (elapsed) parts.push(`${elapsed.prefix}${elapsed.text}`);
      if (m.spend != null) parts.push(`花费 ${m.spend.value.toFixed(2)}`);
      if (parts.length > 0) {
        subEl.textContent = parts.join(" · ");
        setVis(subEl, true);
      }
    } else if (m.phase === "failed") {
      const f = m.failure;
      const rem = f && f.auto_release_at != null ? f.auto_release_at - now : null;
      const suffix = rem != null && rem > 0 ? ` · ${fmtShortRemain(rem)}后释放` : "";
      errEl.textContent = `${(f && f.message) || "部署失败"}${suffix}`;
      setVis(errEl, true);
    } else if (m.phase === "releasing") {
      subEl.textContent = isCancellingRequest(m) ? CANCEL_REQUEST_TEXT : "正在断开转发并停止会话…";
      setVis(subEl, true);
    } else if (m.phase === "release_failed") {
      errEl.textContent = `释放失败：${m.release_error || "停止会话失败"}`;
      setVis(errEl, true);
    } else if (m.phase === "ended") {
      const parts = [m.ended ? enumLabel(ENDED_REASON_LABELS, m.ended.reason) : "会话已结束"];
      if (elapsed) parts.push(`${elapsed.prefix}${elapsed.text}`);
      if (m.spend != null) parts.push(`${m.spend.final ? "冻结花费" : "花费"} ${m.spend.value.toFixed(2)}`);
      subEl.textContent = parts.join(" · ");
      setVis(subEl, true);
      if (m.failure) {
        errEl.textContent = m.failure.message;
        setVis(errEl, true);
      }
    }

    const rowErr = ui.machineActionErrors.get(m.id) || ui.idleErrors.get(m.id) || "";
    showError(slot(row, "mr-action-error"), rowErr);

    // 2x2 Remaining Resources Grid
    patchMachineRowResources(row, m);

    // Actions
    const logBtn = slot(row, "mr-btn-log");
    logBtn.classList.toggle("btn-log-active", isSel);

    const isTerm = TERMINAL_PHASES.has(m.phase);
    const idleSel = slot(row, "mr-idle-sel");
    const showIdle = !isTerm && m.phase !== "allocating" && m.phase !== "releasing" && m.idle != null;
    setVis(idleSel, showIdle);
    if (showIdle) {
      patchIdleSelect(idleSel, m);
    }

    const stopBtn = slot(row, "mr-btn-stop");
    const relBtn = slot(row, "mr-btn-releasing");
    const stopBusy = ui.machineStopBusy.has(m.id);
    setVis(relBtn, m.phase === "releasing");
    const showStop = !isTerm && m.phase !== "releasing";
    setVis(stopBtn, showStop);
    if (showStop) {
      stopBtn.textContent =
        stopBusy ? "提交中…" : m.phase === "allocating" ? "取消" : m.phase === "release_failed" ? "重试" : "停止";
      stopBtn.disabled = stopBusy;
    }

    const switchReason = slot(row, "mr-switch-reason");
    switchReason.id = `mr-switch-reason-${m.id}`;
    patchSwitchAction(slot(row, "mr-btn-switch"), switchReason, m, (reason) => reason);
  }

  function patchMachineRowResources(row, m) {
    const grid = slot(row, "mr-res-grid");
    const empty = slot(row, "mr-res-empty");
    const r = m.resources;
    if (!r || TERMINAL_PHASES.has(m.phase)) {
      setVis(grid, false);
      setVis(empty, true);
      empty.textContent =
        m.phase === "ended"
          ? "会话已释放，无实时资源占用"
          : m.phase === "alloc_failed"
          ? "未分配运行时"
          : m.phase === "allocating"
          ? "等待分配 GPU…"
          : "等待资源采样…";
      return;
    }

    const stale = Boolean(m.alert && (m.alert.kind === "status_unknown" || m.alert.kind === "task_lost"));
    grid.classList.toggle("stale", stale);
    setVis(grid, true);
    setVis(empty, false);

    const setRemainItem = (valSlot, barSlot, fillSlot, used, total) => {
      const free = Math.max(0, total - used);
      const pct = total > 0 ? (used / total) * 100 : 0;
      const valEl = slot(row, valSlot);
      const tone = pctTone(pct);
      valEl.textContent = `剩 ${fmtNum(free)}/${fmtNum(total)}G`;
      valEl.className = tone ? `res-v ${tone}` : "res-v";
      setResBar(slot(row, barSlot), slot(row, fillSlot), pct, false);
    };

    setRemainItem("mr-vram-val", "mr-vram-bar", "mr-vram-fill", r.vram_used_gib, r.vram_total_gib);
    setRemainItem("mr-ram-val", "mr-ram-bar", "mr-ram-fill", r.ram_used_gib, r.ram_total_gib);
    setRemainItem("mr-disk-val", "mr-disk-bar", "mr-disk-fill", r.disk_used_gib, r.disk_total_gib);

    const cpuValEl = slot(row, "mr-cpu-val");
    const cpuBar = slot(row, "mr-cpu-bar");
    const cpuFill = slot(row, "mr-cpu-fill");
    const hasPct = r.cpu_percent != null && Number.isFinite(Number(r.cpu_percent));
    const hasCores = r.cpu_cores != null && Number.isFinite(Number(r.cpu_cores));
    if (hasPct && hasCores) {
      const pct = Number(r.cpu_percent);
      const tone = pctTone(pct);
      cpuValEl.textContent = `${fmtNum(pct)}% · ${r.cpu_cores}核`;
      cpuValEl.className = tone ? `res-v ${tone}` : "res-v";
      setResBar(cpuBar, cpuFill, pct, false);
    } else if (hasPct) {
      const pct = Number(r.cpu_percent);
      const tone = pctTone(pct);
      cpuValEl.textContent = `${fmtNum(pct)}%`;
      cpuValEl.className = tone ? `res-v ${tone}` : "res-v";
      setResBar(cpuBar, cpuFill, pct, false);
    } else if (hasCores) {
      cpuValEl.textContent = `— · ${r.cpu_cores}核`;
      cpuValEl.className = "res-v";
      setResBar(cpuBar, cpuFill, 0, false);
    } else {
      cpuValEl.textContent = "—";
      cpuValEl.className = "res-v";
      setResBar(cpuBar, cpuFill, 0, false);
    }
  }

  /* ---------- Right slide-out detail & live log drawer ---------- */

  function openDrawer(mid) {
    ui.drawerMachineId = mid;
    if (ui.state) rerenderRunning();
    pollMachineLog(mid);
  }

  function closeDrawer() {
    ui.drawerMachineId = null;
    if (ui.state) rerenderRunning();
  }

  function renderDrawer(state, accountMap, gpuMap) {
    const stage = slot(document, "running-stage");
    const drawer = slot(document, "log-drawer");
    const m = ui.drawerMachineId ? (state.machines || []).find((x) => x.id === ui.drawerMachineId) || null : null;

    if (!m) {
      stage.classList.remove("has-drawer");
      setVis(drawer, false);
      drawer.dataset.machineId = "";
      return;
    }

    stage.classList.add("has-drawer");
    setVis(drawer, true);
    drawer.dataset.machineId = m.id;

    const now = nowSec();
    const vramGib = machineVramGib(m, gpuMap);
    slot(drawer, "dr-title").textContent = `${m.preset_name} · ${m.gpu}${vramGib !== null ? ` ${fmtNum(vramGib)}G` : ""}`;

    const pMeta = machinePhaseMeta(m);
    setTag(slot(drawer, "dr-phase"), pMeta.text, pMeta.cls);

    const alertTag = slot(drawer, "dr-alert-tag");
    if (m.alert) {
      const aMeta = enumMeta(MACHINE_ALERT_META, m.alert.kind);
      setTag(alertTag, aMeta.text, aMeta.cls);
      setVis(alertTag, true);
    } else {
      setVis(alertTag, false);
    }

    slot(drawer, "dr-sub-base").textContent = `机器 ${m.index + 1} · ${maskedAccount(m.account, accountMap)}`;
    const elapsed = computeMachineElapsed(m, now);
    const elEl = slot(drawer, "dr-sub-elapsed");
    if (elapsed) {
      elEl.textContent = ` · ${elapsed.prefix}${elapsed.text}`;
      setVis(elEl, true);
    } else {
      setVis(elEl, false);
    }

    const spendWrap = slot(drawer, "dr-sub-spend-wrap");
    const spendEl = slot(drawer, "dr-sub-spend");
    const incTag = slot(drawer, "dr-spend-includes-others");
    if (m.phase === "allocating" || m.phase === "alloc_failed") {
      spendEl.textContent = m.phase === "allocating" ? "还没计费" : "未计费";
      setVis(incTag, false);
      setVis(spendWrap, true);
    } else if (m.spend != null) {
      spendEl.textContent = `本次花费 ${m.spend.value.toFixed(2)}`;
      setVis(incTag, Boolean(m.spend.includes_others));
      setVis(spendWrap, true);
    } else if (m.phase === "ended") {
      spendEl.textContent = "本次花费 待余额刷新";
      setVis(incTag, false);
      setVis(spendWrap, true);
    } else {
      setVis(spendWrap, false);
    }

    // Allocating / Alloc-failed
    const showAlloc = m.phase === "allocating" && Boolean(m.allocating);
    setVis(slot(drawer, "dr-alloc-box"), showAlloc);
    if (showAlloc) {
      const retry = m.allocating.next_retry_at != null ? `，下次重试 ${fmtMmSs(m.allocating.next_retry_at - now)} 后` : "";
      const a = m.allocating;
      slot(drawer, "dr-alloc-text").textContent =
        a.wait_reason != null
          ? `正在申请 ${m.gpu}：${enumLabel(ALLOCATION_WAIT_LABELS, a.wait_reason)}，每 3 分钟自动重试。已重试 第 ${a.attempt} 次${retry}（最多重试 2 小时）。`
          : `正在申请 ${m.gpu}：第 ${a.attempt} 次申请进行中（最多重试 2 小时）。`;
    }
    setVis(slot(drawer, "dr-alloc-failed-box"), m.phase === "alloc_failed");
    if (m.phase === "alloc_failed") {
      slot(drawer, "dr-alloc-failed-text").textContent = `申请失败：${(m.failure && m.failure.message) || "未能分配到 GPU"}`;
    }

    // Switch in progress: what it replaces, where it is, and that the machine stays (and bills)
    const sw = m.switching;
    setVis(slot(drawer, "dr-switch-note"), Boolean(sw));
    if (sw) {
      slot(drawer, "dr-switch-note").textContent =
        `更换为 ${sw.to_models.join("、")}（原为 ${sw.from_models.join("、")}）· ${enumLabel(SWITCH_STEP_LABELS, sw.step)} · ` +
        "机器保留，照常计费；想中止可「停止并释放」";
    }

    // Steps
    const stepsEl = slot(drawer, "dr-steps");
    const showSteps = Boolean(m.steps && m.steps.length > 0 && m.phase !== "allocating" && m.phase !== "alloc_failed" && m.phase !== "ended");
    setVis(stepsEl, showSteps);
    if (showSteps) {
      const frag = document.createDocumentFragment();
      for (let i = 0; i < m.steps.length; i += 1) {
        const s = m.steps[i];
        const li = cloneTemplate("tpl-drawer-step");
        const mark = s.state === "done" ? "✓ " : s.state === "current" ? "▸ " : s.state === "failed" ? "✗ " : "· ";
        li.className = s.state === "done" ? "done" : s.state === "current" ? "cur" : s.state === "failed" ? "failed" : "pending";
        slot(li, "step-label").textContent = `${mark}${i + 1}. ${s.label}`;
        const pSpan = slot(li, "step-progress");
        pSpan.textContent = s.progress || "";
        setVis(pSpan, Boolean(s.progress));
        frag.appendChild(li);
      }
      stepsEl.textContent = "";
      stepsEl.appendChild(frag);
    }

    // Alert / Releasing banner
    const alertBox = slot(drawer, "dr-alert-box");
    const alertReauth = slot(drawer, "dr-alert-reauth");
    if (m.alert) {
      const aMeta = enumMeta(MACHINE_ALERT_META, m.alert.kind);
      alertBox.className = aMeta.danger ? "alert alert-danger" : "alert";
      const timeNote = m.alert.kind === "status_unknown" && m.data_at != null ? `（最后数据时间 ${fmtClock(m.data_at)}）` : "";
      slot(drawer, "dr-alert-text").textContent = `${m.alert.message}${timeNote}`;
      setVis(alertReauth, m.alert.kind === "status_unknown");
      setVis(alertBox, true);
    } else if (m.phase === "releasing") {
      alertBox.className = "alert";
      slot(drawer, "dr-alert-text").textContent = isCancellingRequest(m)
        ? "正在取消申请：查看账号，如有本次申请已分配的机器则释放；同账号另一台机器正在申请时，需等它这次申请结束（最长约 17 分钟）。"
        : "正在停止并释放：断开转发 → 停止 Colab 会话。";
      setVis(alertReauth, false);
      setVis(alertBox, true);
    } else {
      setVis(alertBox, false);
    }

    // Failure / Release error / Ended
    const endedFailure = m.phase === "ended" && Boolean(m.failure);
    setVis(slot(drawer, "dr-failure-box"), m.phase === "failed" || endedFailure);
    if (endedFailure) {
      slot(drawer, "dr-failure-text").textContent = m.failure.message;
      setVis(slot(drawer, "dr-failure-policy"), false);
    }
    const switchFailed = isSwitchFailure(m);
    setVis(slot(drawer, "dr-switch-fail-actions"), switchFailed);
    if (m.phase === "failed") {
      const f = m.failure;
      slot(drawer, "dr-failure-text").textContent = switchFailed
        ? `更换失败：${f.message}`
        : `部署失败：${(f && f.message) || "部署未完成"}`;
      const policyEl = slot(drawer, "dr-failure-policy");
      if (switchFailed && f.kept_billing) {
        policyEl.textContent = ""; // the message ends with what happens to the machine now
      } else if (f && f.deterministic && f.auto_release_at != null) {
        const rem = f.auto_release_at - now;
        policyEl.textContent =
          rem > 0
            ? `属于确定性失败：约 ${fmtShortRemain(rem)}后自动释放以停止计费，也可立即手动停止并释放。`
            : "属于确定性失败：已到达自动释放时间，正在等待机器自动释放（也可手动停止）。";
      } else if (f && !f.deterministic && f.auto_release_at != null) {
        const rem = f.auto_release_at - now;
        policyEl.textContent =
          rem > 0
            ? `空闲自动释放已开启：若未恢复将在 ${fmtShortRemain(rem)}后自动释放，也可立即手动停止并释放。`
            : "空闲自动释放已开启：正在等待机器自动释放，也可立即手动停止并释放。";
      } else {
        policyEl.textContent = "空闲自动释放已设为关闭：部署失败后也不会自动释放，机器可能仍在计费，请手动停止并释放。";
      }
      setVis(policyEl, Boolean(policyEl.textContent));
    }

    setVis(slot(drawer, "dr-release-error-box"), m.phase === "release_failed");
    if (m.phase === "release_failed") {
      slot(drawer, "dr-release-error-text").textContent = `释放失败：${m.release_error || "停止 Colab 会话失败"}。机器可能仍在运行并计费。`;
    }

    setVis(slot(drawer, "dr-ended-box"), m.phase === "ended");
    if (m.phase === "ended") {
      const reasonTxt = m.ended ? enumLabel(ENDED_REASON_LABELS, m.ended.reason) : "已结束";
      let spendTxt = "本次花费待下次余额刷新后冻结";
      if (m.spend != null) {
        spendTxt = m.spend.final
          ? `本次花费 ${m.spend.value.toFixed(2)} 计算单元（按余额差冻结）`
          : `本次花费 ${m.spend.value.toFixed(2)} 计算单元`;
        if (m.spend.includes_others) spendTxt += "（含同账号其他机器）";
      }
      slot(drawer, "dr-ended-text").textContent = `会话已结束（${reasonTxt}）。${spendTxt}。`;
    }

    // Instances list inside drawer
    const instList = slot(drawer, "dr-instances-list");
    const showInst = m.phase !== "allocating" && m.phase !== "alloc_failed" && Boolean(m.instances && m.instances.length > 0);
    setVis(instList, showInst);
    if (showInst) {
      const stale = Boolean(m.alert && (m.alert.kind === "status_unknown" || m.alert.kind === "task_lost"));
      instList.classList.toggle("stale", stale);
      const frag = document.createDocumentFragment();
      for (const inst of m.instances) {
        const li = cloneTemplate("tpl-drawer-instance");
        slot(li, "inst-name").textContent = inst.name;
        slot(li, "inst-kind").textContent = enumLabel(MODEL_KIND_LABELS, inst.kind);
        slot(li, "inst-served").textContent = inst.served_name;
        const im = enumMeta(INSTANCE_STATE_META, inst.state);
        const stTxt = inst.error ? `${im.text}：${inst.error}` : inst.progress ? `${im.text} ${inst.progress}` : im.text;
        setTag(slot(li, "inst-state"), stTxt, im.cls);

        const bkEl = slot(li, "inst-backend");
        const cntEl = slot(li, "inst-images-done");
        const hasBk = Boolean(inst.compute_backend);
        const hasCnt = inst.images_done != null;
        if (hasBk) {
          const slow = inst.compute_backend !== "cuda";
          setMiniPill(bkEl, slow ? `计算后端 ${inst.compute_backend}（慢路径）` : `计算后端 ${inst.compute_backend}`, slow ? "tag-warn" : "");
        }
        setVis(bkEl, hasBk);
        if (hasCnt) cntEl.textContent = formatMediaDone(inst);
        setVis(cntEl, hasCnt);
        setVis(slot(li, "inst-meta"), hasBk || hasCnt);
        frag.appendChild(li);
      }
      instList.textContent = "";
      instList.appendChild(frag);
    }

    // Idle & Actions
    const isTerm = TERMINAL_PHASES.has(m.phase);
    const idleNote = slot(drawer, "dr-idle-note");
    const idleSel = slot(drawer, "dr-idle-sel");
    const idlePolicyNote = slot(drawer, "dr-idle-policy-note");
    const showIdle = !isTerm && m.phase !== "allocating" && m.phase !== "releasing" && m.idle != null;
    setVis(idleSel, showIdle);
    setVis(idlePolicyNote, showIdle && !m.switching && !switchFailed); // a deployment's rule; a switch's is in its note
    const keptAfterSwitch = switchFailed && m.failure.kept_billing;
    if (showIdle) {
      const idl = m.idle;
      if (keptAfterSwitch) idleNote.textContent = SWITCH_KEPT_TEXT;
      else if (m.switching) idleNote.textContent = SWITCHING_IDLE_TEXT;
      else if (idl.minutes === 0) idleNote.textContent = "空闲自动释放：已关闭";
      else if (idl.busy) idleNote.textContent = `有请求处理中（空闲 ${idl.minutes} 分钟释放）`;
      else if (idl.idle_seconds != null && idl.release_at != null) {
        const idleMin = Math.floor(idl.idle_seconds / 60);
        const rem = idl.release_at - now;
        idleNote.textContent =
          rem > 0 ? `已空闲 ${idleMin} 分钟，${fmtShortRemain(rem)}后释放` : `已空闲 ${idleMin} 分钟，即将释放`;
      } else {
        idleNote.textContent = `空闲 ${idl.minutes} 分钟自动释放`;
      }
      patchIdleSelect(idleSel, m);
    } else {
      if (isTerm) idleNote.textContent = "会话已终态，停止计费";
      else if (m.phase === "allocating") idleNote.textContent = "申请中尚未计费";
      else if (m.phase === "releasing") idleNote.textContent = isCancellingRequest(m) ? CANCEL_REQUEST_TEXT : "正在释放会话";
      else if (m.phase === "release_failed") idleNote.textContent = "释放失败，请重试释放或手动断开";
      else if (m.phase === "deploying") idleNote.textContent = m.switching ? SWITCHING_IDLE_TEXT : "部署完成后启用空闲自动释放";
      else if (m.phase === "failed") {
        idleNote.textContent = keptAfterSwitch
          ? SWITCH_KEPT_TEXT
          : switchFailed
          ? "更换失败，可重新选择模型或停止并释放"
          : "部署失败，可停止并释放会话";
      }
      else idleNote.textContent = "";
    }

    const stopBtn = slot(drawer, "dr-stop-btn");
    const relBtn = slot(drawer, "dr-releasing-btn");
    const colabBtn = slot(drawer, "dr-colab-web");
    const stopBusy = ui.machineStopBusy.has(m.id);
    setVis(relBtn, m.phase === "releasing");
    setVis(colabBtn, m.phase === "release_failed");
    const showStop = !isTerm && m.phase !== "releasing";
    setVis(stopBtn, showStop);
    if (showStop) {
      stopBtn.textContent =
        stopBusy ? "提交中…" : m.phase === "allocating" ? "取消申请" : m.phase === "release_failed" ? "重试释放" : "停止并释放";
      stopBtn.disabled = stopBusy;
    }
    patchSwitchAction(slot(drawer, "dr-switch-btn"), slot(drawer, "dr-switch-reason"), m, (reason) => `更换模型：${reason}`);
    slot(drawer, "dr-reselect-btn").disabled = !m.switch.allowed; // its reason is the one shown under the controls

    showError(slot(drawer, "dr-idle-error"), ui.idleErrors.get(m.id));
    showError(slot(drawer, "dr-action-error"), ui.machineActionErrors.get(m.id));

    for (const btn of drawer.querySelectorAll('[data-action="filter-log"]')) {
      btn.classList.toggle("is-active", btn.dataset.src === ui.logFilter);
    }
    renderDrawerLog(m.id);
  }

  function ensureLogState(mid) {
    let ls = ui.logs.get(mid);
    if (!ls) {
      ls = { next: 0, truncated: false, inFlight: false, lines: [], error: null };
      ui.logs.set(mid, ls);
    }
    return ls;
  }

  function renderDrawerLog(mid) {
    if (ui.drawerMachineId !== mid) return;
    const drawer = slot(document, "log-drawer");
    const ls = ensureLogState(mid);
    setVis(slot(drawer, "dr-log-truncated"), ls.truncated);
    showError(slot(drawer, "dr-log-error"), ls.error);

    const pre = slot(drawer, "dr-log-pre");
    const filtered = ui.logFilter === "all" ? ls.lines : ls.lines.filter((l) => l.src === ui.logFilter);
    pre.textContent = "";
    if (filtered.length === 0) {
      const span = document.createElement("span");
      span.className = "lt";
      span.textContent = ls.lines.length === 0 ? "暂无日志输出…" : "该来源筛选下暂无日志";
      pre.appendChild(span);
      return;
    }
    const frag = document.createDocumentFragment();
    for (const line of filtered) {
      const span = cloneTemplate("tpl-log-line");
      slot(span, "log-time").textContent = line.time;
      const srcEl = slot(span, "log-src");
      srcEl.textContent = formatLogSrc(line.src, line.tag);
      srcEl.className = LOG_SOURCE_CLS[line.src] || "ls-local";
      slot(span, "log-text").textContent = line.text;
      frag.appendChild(span);
    }
    pre.appendChild(frag);
  }

  async function pollMachineLog(mid) {
    if (!mid || ui.drawerMachineId !== mid) return;
    const ls = ensureLogState(mid);
    if (ls.inFlight) return;
    ls.inFlight = true;
    try {
      const data = await apiFetch("GET", `/api/machines/${encodeURIComponent(mid)}/log?after=${ls.next}`);
      ls.error = null;
      if (data.truncated) ls.truncated = true;
      const lines = data.lines || [];
      if (lines.length > 0) {
        for (const line of lines) ls.lines.push(line);
      }
      if (typeof data.next === "number" && data.next > ls.next) ls.next = data.next;
    } catch (err) {
      if (err.status === 404 && ui.drawerMachineId === mid) {
        ui.drawerMachineId = null;
        if (ui.state) rerenderRunning();
        return;
      }
      ls.error = err.message;
    } finally {
      ls.inFlight = false;
      renderDrawerLog(mid);
    }
  }

  /* ---------- Unmanaged machines ---------- */

  const unmanagedKey = (u) => `${u.account}\0${u.endpoint}`;

  function renderUnmanaged(unmanaged, accountMap) {
    const items = unmanaged || [];
    setVis(slot(document, "unmanaged-block"), items.length > 0);
    pruneMapKeys(ui.unmanagedErrors, new Set(items.map(unmanagedKey)));

    const listEl = slot(document, "unmanaged-list");
    const keys = items.map((u) => {
      const k = unmanagedKey(u);
      let row = ui.unmanagedNodes.get(k);
      if (!row) {
        row = cloneTemplate("tpl-unmanaged-row");
        ui.unmanagedNodes.set(k, row);
      }
      row.dataset.account = u.account;
      row.dataset.endpoint = u.endpoint;
      slot(row, "um-accelerator").textContent = u.accelerator;
      slot(row, "um-account").textContent = maskedAccount(u.account, accountMap);
      slot(row, "um-endpoint").textContent = u.endpoint;

      const busy = ui.unmanagedBusy.get(k); // undefined | "inspect" | "release"
      const btn = qs(row, '[data-action="release-unmanaged"]');
      btn.disabled = Boolean(busy);
      btn.textContent = busy === "release" ? "释放中…" : "释放";

      // `takeover` is absent on a manager that predates take-over: neither the button nor a reason shows.
      const offer = u.takeover;
      const takeBtn = slot(row, "um-takeover");
      setVis(takeBtn, Boolean(offer && offer.allowed));
      takeBtn.disabled = Boolean(busy);
      takeBtn.textContent = busy === "inspect" ? "检查中…" : "接管并部署";
      // The muted text beside the button: what the running inspection is doing, else why take-over is not offered.
      const inspecting = busy === "inspect";
      const refused = Boolean(offer && !offer.allowed);
      const reasonEl = slot(row, "um-takeover-reason");
      reasonEl.textContent = inspecting ? INSPECT_WAIT_TEXT : refused ? offer.reason : "";
      setVis(reasonEl, inspecting || refused);

      showError(slot(row, "um-error"), ui.unmanagedErrors.get(k));
      return k;
    });
    syncKeyedChildren(listEl, ui.unmanagedNodes, keys);
  }

  /* ---------- 2. Presets TAB (clean 6-column table) ---------- */

  function presetStatusBadge(preset) {
    if (preset.fit && !preset.fit.ok && preset.status === "undeployed") {
      return { text: "放不下", cls: "tag-danger" };
    }
    return enumMeta(PRESET_STATUS_META, preset.status);
  }

  function renderPresetsPage(state, accountMap, gpuMap, modelMap) {
    setVis(slot(document, "presets-loading"), false);
    const catErr = Boolean(state.catalog.error);
    setVis(slot(document, "presets-catalog-alert"), catErr);

    const canCreate = !catErr && state.accounts.length > 0 && state.catalog.models.length > 0;
    const createReason = catErr
      ? "模型目录读取失败"
      : state.accounts.length === 0
      ? "先在「账号」页添加账号。"
      : state.catalog.models.length === 0
      ? "模型目录为空"
      : "";

    for (const sName of ["btn-new-preset", "btn-empty-new-preset"]) {
      const b = slot(document, sName);
      b.disabled = !canCreate;
      b.title = createReason;
    }
    showError(slot(document, "presets-empty-hint"), createReason);
    setVis(slot(document, "btn-empty-goto-accounts"), state.accounts.length === 0);

    const presets = state.presets || [];
    pruneMapKeys(ui.presetErrors, new Set(presets.map((p) => p.id)));

    setVis(slot(document, "presets-empty"), presets.length === 0);
    setVis(slot(document, "presets-table-panel"), presets.length > 0);

    const tbody = slot(document, "presets-tbody");
    const keys = presets.map((preset) => {
      let row = ui.presetRowNodes.get(preset.id);
      if (!row) {
        row = cloneTemplate("tpl-preset-row");
        ui.presetRowNodes.set(preset.id, row);
      }
      patchPresetRow(row, preset, accountMap, gpuMap, modelMap, catErr);
      return preset.id;
    });
    syncKeyedChildren(tbody, ui.presetRowNodes, keys);
  }

  function patchPresetRow(row, preset, accountMap, gpuMap, modelMap, catErr) {
    row.dataset.presetId = preset.id;
    const busy = ui.presetBusy.has(preset.id);

    slot(row, "pr-name").textContent = preset.name;
    const badge = presetStatusBadge(preset);
    setTag(slot(row, "pr-status-tag"), badge.text, badge.cls);
    slot(row, "pr-idle").textContent =
      preset.idle_minutes === 0 ? "空闲关闭自动释放" : `空闲 ${preset.idle_minutes} 分钟自动释放`;
    showError(slot(row, "pr-error"), ui.presetErrors.get(preset.id));

    const pMachines = preset.machines || [];
    if (pMachines.length === 1) {
      const g = gpuMap.get(pMachines[0].gpu);
      slot(row, "pr-gpus").textContent = `1 台 · ${pMachines[0].gpu}${g ? ` ${fmtNum(g.vram_gib)}G` : ""}`;
    } else {
      slot(row, "pr-gpus").textContent = `${pMachines.length} 台 · ${pMachines.map((pm) => pm.gpu).join(" + ")}`;
    }

    const accts = Array.from(new Set(pMachines.map((pm) => maskedAccount(pm.account, accountMap)))).join("、");
    slot(row, "pr-accounts").textContent = accts;

    const modelsWrap = slot(row, "pr-models");
    modelsWrap.textContent = "";
    const seenModels = new Set();
    const frag = document.createDocumentFragment();
    for (const pm of pMachines) {
      for (const mid of pm.models || []) {
        if (seenModels.has(mid)) continue;
        seenModels.add(mid);
        const pill = cloneTemplate("tpl-preset-model-pill");
        const cm = modelMap.get(mid);
        slot(pill, "pm-name").textContent = cm ? cm.name : mid;
        frag.appendChild(pill);
      }
    }
    modelsWrap.appendChild(frag);

    // Backend placement fit verdict (zero frontend math)
    const fitTag = slot(row, "pr-fit-tag");
    const fit = preset.fit;
    if (fit && fit.ok) {
      const mf0 = fit.machines && fit.machines.length === 1 ? fit.machines[0] : null;
      const vSum = mf0 && mf0.vram && mf0.vram.have != null ? ` · ${fmtNum(mf0.vram.need)}/${fmtNum(mf0.vram.have)}G` : "";
      setTag(fitTag, `✓ 放得下${vSum}`, "tag-ok");
    } else if (fit) {
      const firstMsg = (fit.reasons && fit.reasons[0] && fit.reasons[0].message) || "核算未通过";
      setTag(fitTag, `✗ 放不下 · ${firstMsg}`, "tag-danger");
    } else {
      setTag(fitTag, "—", "tag-muted");
    }

    const deployBtn = slot(row, "pr-btn-deploy");
    deployBtn.disabled = busy || catErr;
    deployBtn.title = catErr ? "模型目录读取失败" : (preset.deploy && preset.deploy.reason) || "";
    deployBtn.textContent = preset.status === "partial" ? "补起" : "部署";

    const stopBtn = slot(row, "pr-btn-stop");
    setVis(stopBtn, preset.status !== "undeployed");
    stopBtn.disabled = busy;

    const editBtn = slot(row, "pr-btn-edit");
    editBtn.disabled = busy || catErr || !preset.edit.allowed;
    editBtn.title = catErr ? "模型目录读取失败" : preset.edit.reason || "";

    const delBtn = slot(row, "pr-btn-delete");
    setVis(delBtn, preset.status === "undeployed");
    delBtn.disabled = busy;
  }

  /* ---------- Unified Multi-Machine Modal (Deploy Mode & Preset Edit Mode) ---------- */

  function makeDefaultModalMachine() {
    const st = ui.state;
    const firstAcct = st && st.accounts[0];
    const account = firstAcct ? firstAcct.email : "";
    const elig = firstAcct && firstAcct.gpus && firstAcct.gpus.find((g) => g.eligible);
    const gpu = (elig && elig.id) || (st && st.catalog.gpus[0] && st.catalog.gpus[0].id) || "";
    return { account, gpu, highMem: false, models: defaultModalModels(), sourceMachineId: null };
  }

  // A new machine card starts with the catalog's first model checked.
  function defaultModalModels() {
    const st = ui.state;
    const firstModel = st && st.catalog.models[0] ? st.catalog.models[0].id : null;
    return firstModel ? [firstModel] : [];
  }

  function applySourcePresetToModal(presetId) {
    const presets = (ui.state && ui.state.presets) || [];
    const preset = presetId ? presets.find((p) => p.id === presetId) || null : null;
    ui.modal.presetId = preset ? preset.id : null;
    ui.modal.updatePreset = false;
    ui.modal.error = null;
    if (preset) {
      ui.modal.name = preset.name;
      ui.modal.idleMinutes = preset.idle_minutes;
      ui.modal.machines = preset.machines.map((pm) => ({
        account: pm.account,
        gpu: pm.gpu,
        highMem: Boolean(pm.high_mem),
        models: [...pm.models],
        sourceMachineId: pm.machine_id || null,
      }));
      ui.modal.fit = preset.fit || null;
    } else {
      const def = makeDefaultModalMachine();
      ui.modal.name = def.gpu ? `临时部署 · ${def.gpu}` : "临时部署";
      ui.modal.idleMinutes = BLANK_IDLE_MINUTES;
      ui.modal.machines = [def];
      ui.modal.fit = null;
    }
  }

  function openDeployModal(sourcePresetId) {
    if (!ui.state) return;
    clearTimeout(ui.modal.checkTimer);
    ui.modal.open = true;
    ui.modal.mode = "deploy";
    ui.modal.saving = false;
    ui.modal.checking = false;
    const initialId =
      sourcePresetId !== undefined
        ? sourcePresetId
        : ui.state.presets.length > 0
        ? ui.state.presets[0].id
        : null;
    applySourcePresetToModal(initialId);
    renderModal(true);
    scheduleModalCheck(true);
  }

  function openPresetEditModal(preset) {
    if (!ui.state) return;
    clearTimeout(ui.modal.checkTimer);
    ui.modal.open = true;
    ui.modal.mode = "edit";
    ui.modal.saving = false;
    ui.modal.checking = false;
    ui.modal.error = null;
    ui.modal.presetId = preset ? preset.id : null;
    ui.modal.updatePreset = false;
    ui.modal.name = preset ? preset.name : "";
    ui.modal.idleMinutes = preset ? preset.idle_minutes : BLANK_IDLE_MINUTES;
    ui.modal.machines = preset
      ? preset.machines.map((pm) => ({
          account: pm.account, gpu: pm.gpu, highMem: Boolean(pm.high_mem), models: [...pm.models], sourceMachineId: null,
        }))
      : [makeDefaultModalMachine()];
    ui.modal.fit = preset ? preset.fit || null : null;
    renderModal(true);
    scheduleModalCheck(true);
  }

  // Take-over mode: a one-off deployment of exactly the inspected machine. No preset, no account or GPU choice,
  // no added machine; `gpu` carries the accelerator the account list reports so the card counts as complete.
  function openTakeoverModal(inspection) {
    if (!ui.state) return;
    clearTimeout(ui.modal.checkTimer);
    ui.modal.open = true;
    ui.modal.mode = "takeover";
    ui.modal.saving = false;
    ui.modal.checking = false;
    ui.modal.error = null;
    ui.modal.presetId = null;
    ui.modal.updatePreset = false;
    ui.modal.inspection = inspection;
    ui.modal.name = `网页 ${inspection.accelerator}`;
    ui.modal.idleMinutes = BLANK_IDLE_MINUTES;
    ui.modal.machines = [
      { account: inspection.account, gpu: inspection.accelerator, highMem: false, models: defaultModalModels(), sourceMachineId: null },
    ];
    ui.modal.fit = null;
    renderModal(true);
    scheduleModalCheck(true);
  }

  // Switch mode: new models on one machine the manager keeps (MachineView.switch allowed it). The card is that
  // machine, fixed: no preset, account, GPU, or added machine; the checked models are all it will run afterwards.
  // It opens on the machine's current models, name and idle; after a failed switch, on the choice that switch was
  // made with (MachineView.switch_defaults).
  function openSwitchModal(mid) {
    const m = ui.state && ui.state.machines.find((x) => x.id === mid);
    if (!m) return;
    const retry = m.switch_defaults;
    clearTimeout(ui.modal.checkTimer);
    Object.assign(ui.modal, {
      open: true,
      mode: "switch",
      saving: false,
      checking: false,
      error: null,
      presetId: null,
      updatePreset: false,
      machine: m,
      name: retry ? retry.name : m.preset_name,
      idleMinutes: retry ? retry.idle_minutes : m.idle ? m.idle.minutes : BLANK_IDLE_MINUTES,
      machines: [
        {
          account: m.account, gpu: m.gpu, highMem: false, models: retry ? [...retry.models] : m.instances.map((i) => i.entry_id),
          sourceMachineId: null,
        },
      ],
      fit: null,
    });
    renderModal(true);
    scheduleModalCheck(true);
  }

  // A take-over answered `inspection_required`: the dialog closes and the row shows the manager's message, so
  // the user starts a new inspection; nothing is retried here.
  function returnTakeoverToInspection(message) {
    const key = unmanagedKey(ui.modal.inspection);
    closeModal();
    ui.unmanagedErrors.set(key, message);
    if (ui.state) rerenderRunning();
  }

  function closeModal() {
    clearTimeout(ui.modal.checkTimer);
    ui.modal.open = false;
    ui.modal.saving = false;
    ui.modal.error = null;
    ui.modal.fit = null;
    ui.modal.inspection = null;
    ui.modal.machine = null;
    setVis(slot(document, "deploy-modal"), false);
  }

  // The check runs while the name may still be blank or too long; it takes a stand-in so the fit still shows.
  function checkName() {
    return (ui.modal.name.trim() || "临时部署").slice(0, 40);
  }

  // TakeoverRequest: the body of both the take-over check and the take-over itself.
  function buildTakeoverPayload(name) {
    const insp = ui.modal.inspection;
    return {
      account: insp.account,
      endpoint: insp.endpoint,
      name,
      idle_minutes: Number(ui.modal.idleMinutes),
      models: [...ui.modal.machines[0].models],
    };
  }

  // MachineSwitchRequest: the body of both the switch check and the switch itself.
  function buildSwitchPayload(name) {
    return { name, idle_minutes: Number(ui.modal.idleMinutes), models: [...ui.modal.machines[0].models] };
  }

  const switchPath = (suffix) => `/api/machines/${encodeURIComponent(ui.modal.machine.id)}/switch${suffix}`;

  function modalCheckRequest() {
    if (ui.modal.mode === "takeover") return ["/api/unmanaged/takeover/check", buildTakeoverPayload(checkName())];
    if (ui.modal.mode === "switch") return [switchPath("/check"), buildSwitchPayload(checkName())];
    return ["/api/presets/check", buildModalCheckPayload()];
  }

  // PresetMachineDraft of each card: the body of the check, the deploy and a preset save.
  function machineDrafts() {
    return ui.modal.machines.map((m) => ({ account: m.account, gpu: m.gpu, models: [...m.models], high_mem: m.highMem }));
  }

  function buildModalCheckPayload() {
    return {
      name: checkName(),
      idle_minutes: Number(ui.modal.idleMinutes),
      machines: machineDrafts(),
      source_preset_id: ui.modal.mode === "deploy" ? ui.modal.presetId : null,
      update_preset: ui.modal.mode === "deploy" ? Boolean(ui.modal.updatePreset) : false,
    };
  }

  function scheduleModalCheck(immediate) {
    clearTimeout(ui.modal.checkTimer);
    const delay = immediate ? 0 : CHECK_DEBOUNCE_MS;
    const seq = ++ui.modal.checkSeq;
    ui.modal.checkTimer = setTimeout(async () => {
      if (!ui.modal.open) return;
      const incomplete = ui.modal.machines.some((m) => !m.account || !m.gpu || m.models.length === 0);
      if (incomplete) {
        ui.modal.fit = null;
        ui.modal.checking = false;
        renderModalFit();
        return;
      }
      ui.modal.checking = true;
      renderModalFit();
      try {
        const [checkPath, checkBody] = modalCheckRequest();
        const fit = await apiFetch("POST", checkPath, checkBody);
        if (seq !== ui.modal.checkSeq || !ui.modal.open) return;
        ui.modal.fit = fit;
        ui.modal.checking = false;
        renderModalFit();
      } catch (err) {
        if (seq !== ui.modal.checkSeq || !ui.modal.open) return;
        ui.modal.checking = false;
        if (err.code === "inspection_required" && ui.modal.mode === "takeover") {
          returnTakeoverToInspection(err.message);
          return;
        }
        if (err.status === 404 && ui.modal.mode === "deploy" && ui.modal.presetId) {
          ui.modal.presetId = null;
          ui.modal.updatePreset = false;
          ui.modal.error = "所选预设已不存在，已自动刷新预设清单，请确认配置后再部署。";
          await pollState(true);
          if (ui.modal.open) {
            renderModal(true);
            scheduleModalCheck(true);
          }
          return;
        }
        ui.modal.fit = null;
        ui.modal.error = err.message;
        renderModalFit();
      }
    }, delay);
  }

  function renderModal(rebuildMachines) {
    const backdrop = slot(document, "deploy-modal");
    if (!ui.modal.open || !ui.state) {
      setVis(backdrop, false);
      return;
    }
    setVis(backdrop, true);

    const isDeploy = ui.modal.mode === "deploy";
    const isTakeover = ui.modal.mode === "takeover";
    const isSwitch = ui.modal.mode === "switch";
    if (isSwitch) {
      // the machine as the latest state shows it (its jobs, its reason); the last one seen if it has left the state
      ui.modal.machine = ui.state.machines.find((x) => x.id === ui.modal.machine.id) || ui.modal.machine;
    }
    slot(backdrop, "dm-title").textContent = isDeploy
      ? "部署设备"
      : isTakeover
      ? "接管网页启动的机器"
      : isSwitch
      ? `更换模型 · ${ui.modal.machine.preset_name}`
      : ui.modal.presetId
      ? "编辑预设"
      : "新建预设";
    setVis(slot(backdrop, "dm-preset-wrap"), isDeploy);
    slot(backdrop, "dm-top-row").classList.toggle("is-single", !isDeploy);
    setVis(slot(backdrop, "dm-update-wrap"), isDeploy);
    setVis(slot(backdrop, "dm-add-machine"), !isTakeover && !isSwitch);
    setVis(slot(backdrop, "dm-idle-note"), !isTakeover && !isSwitch);
    setVis(slot(backdrop, "dm-idle-note-takeover"), isTakeover);
    setVis(slot(backdrop, "dm-idle-note-switch"), isSwitch);
    setVis(slot(backdrop, "dm-idle-hint"), !isSwitch);
    setVis(slot(backdrop, "dm-idle-hint-switch"), isSwitch);

    if (isDeploy) {
      const sel = slot(backdrop, "dm-preset-sel");
      if (rebuildMachines || document.activeElement !== sel) {
        const presets = ui.state.presets || [];
        sel.textContent = "";
        for (const p of presets) {
          const opt = document.createElement("option");
          opt.value = p.id;
          opt.textContent = `${p.name}（${p.machines.length} 台 · ${p.machines.map((x) => x.gpu).join("+")}）`;
          sel.appendChild(opt);
        }
        const blank = document.createElement("option");
        blank.value = "";
        blank.textContent = "— 空白自定义配置 —";
        sel.appendChild(blank);
        sel.value = ui.modal.presetId && presets.some((p) => p.id === ui.modal.presetId) ? ui.modal.presetId : "";
      }
    }

    const nameInput = slot(backdrop, "dm-name");
    if (document.activeElement !== nameInput) nameInput.value = ui.modal.name;

    const currentIdle = isSwitch && ui.modal.machine.idle ? ui.modal.machine.idle.minutes : null;
    for (const r of backdrop.querySelectorAll('input[name="dm-idle"]')) {
      r.checked = Number(r.value) === Number(ui.modal.idleMinutes);
      setVis(slot(r.closest(".choice"), "dm-idle-current"), Number(r.value) === currentIdle);
    }

    if (rebuildMachines) renderModalMachines();
    if (isSwitch) renderSwitchCurrent();
    renderModalFooterAndUpdateOption();
    renderModalFit();
  }

  // Switch mode: the gateway route of one of the machine's instances, as the gateway publishes it.
  function switchRouteOf(inst) {
    const routes = ui.state.gateway.routes;
    return routes.find((r) => r.machine_id === ui.modal.machine.id && r.served_name === inst.served_name) || null;
  }

  // Switch mode: the machine's current models with their jobs (refreshed with every state).
  function renderSwitchCurrent() {
    const card = qs(slot(document, "deploy-modal"), ".machine-edit");
    const insts = ui.modal.machine.instances;
    slot(card, "dmm-current-count").textContent = `（${insts.length} 个，更换时全部停止）`;
    slot(card, "dmm-current").replaceChildren(
      ...switchParts.currentItems(insts, {
        routeOf: switchRouteOf,
        kindLabel: (kind) => enumLabel(MODEL_KIND_LABELS, kind),
        stateMeta: (state) => enumMeta(INSTANCE_STATE_META, state),
        mediaDone: formatMediaDone,
      })
    );
  }

  function fillDmAccountSelect(acctSel, md, accounts) {
    const seenAccts = new Set();
    for (const a of accounts) {
      const opt = document.createElement("option");
      opt.value = a.email;
      opt.textContent = a.balance != null ? `${a.email_masked}（余 ${a.balance.toFixed(2)}）` : a.email_masked;
      acctSel.appendChild(opt);
      seenAccts.add(a.email);
    }
    if (md.account && !seenAccts.has(md.account)) {
      const opt = document.createElement("option");
      opt.value = md.account;
      opt.textContent = `${md.account}（已删除）`;
      acctSel.appendChild(opt);
    }
    acctSel.value = md.account;
  }

  function fillDmGpuChoices(gpuBox, md, idx, acct, catalogGpus, catGpuMap) {
    const acctGpus =
      acct && acct.gpus && acct.gpus.length > 0
        ? acct.gpus
        : catalogGpus.map((g) => ({ id: g.id, eligible: true, vram_gib: g.vram_gib }));
    const seenGpus = new Set();
    for (const ag of acctGpus) {
      seenGpus.add(ag.id);
      const catG = catGpuMap.get(ag.id);
      const vram = ag.vram_gib != null ? ag.vram_gib : catG ? catG.vram_gib : null;
      const lbl = cloneTemplate("tpl-dm-gpu");
      const radio = slot(lbl, "gpu-radio");
      radio.name = `dm-gpu-${idx}`;
      radio.value = ag.id;
      radio.checked = md.gpu === ag.id;
      if (!ag.eligible) {
        lbl.classList.add("is-disabled");
        if (md.gpu !== ag.id) radio.disabled = true;
      }
      slot(lbl, "gpu-text").textContent = ag.eligible
        ? vram != null
          ? `${ag.id} · ${fmtNum(vram)} GB`
          : ag.id
        : `${ag.id} · 无资格`;
      gpuBox.appendChild(lbl);
    }
    if (md.gpu && !seenGpus.has(md.gpu)) {
      const lbl = cloneTemplate("tpl-dm-gpu");
      const radio = slot(lbl, "gpu-radio");
      radio.name = `dm-gpu-${idx}`;
      radio.value = md.gpu;
      radio.checked = true;
      slot(lbl, "gpu-text").textContent = `${md.gpu}（不在目录中）`;
      gpuBox.appendChild(lbl);
    }
  }

  // 高内存 is offered for a GPU whose catalog entry offers its high-memory shape (GpuView.high_mem_offered). It also shows
  // while it is on: a preset may ask it of a GPU the catalog no longer offers it for, which the check refuses, and the
  // choice stays in sight to be taken off. Picking another GPU takes it off unless that GPU offers it too.
  function highMemOffered(gpu) {
    const g = (ui.state.catalog.gpus || []).find((x) => x.id === gpu);
    return Boolean(g && g.high_mem_offered);
  }

  function patchDmHighMem(card, md) {
    setVis(slot(card, "dmm-highmem-wrap"), md.highMem || highMemOffered(md.gpu));
    slot(card, "dmm-highmem").checked = md.highMem;
  }

  // The inspection's figures as one line; a figure the inspection could not measure (no GPU answered) is left out.
  function measuredHardwareLine(insp) {
    const parts = [insp.accelerator];
    if (insp.gpu_name !== null) parts.push(insp.gpu_name);
    if (insp.vram_total_gib !== null) parts.push(`显存 ${fmtNum(insp.vram_total_gib)} GB`);
    parts.push(`内存 ${fmtNum(insp.ram_total_gib)} GB`, `磁盘可用 ${fmtNum(insp.disk_free_gib)} GB`);
    return parts.join(" · ");
  }

  function renderModalMachines() {
    const backdrop = slot(document, "deploy-modal");
    const wrap = slot(backdrop, "dm-machines");
    wrap.textContent = "";

    const accounts = ui.state.accounts || [];
    const accountMap = new Map(accounts.map((a) => [a.email, a]));
    const catalogGpus = ui.state.catalog.gpus || [];
    const catGpuMap = new Map(catalogGpus.map((g) => [g.id, g]));
    const groupedModels = groupModelsByKind(ui.state.catalog.models || []);

    const isTakeover = ui.modal.mode === "takeover";
    const isSwitch = ui.modal.mode === "switch";
    const fixedMachine = isTakeover || isSwitch; // the card is one given machine: no account, GPU, or removal
    const current = new Set(isSwitch ? ui.modal.machine.instances.map((i) => i.entry_id) : []);
    ui.modal.machines.forEach((md, idx) => {
      const card = cloneTemplate("tpl-dm-machine");
      card.dataset.dmMachineIndex = String(idx);
      slot(card, "dmm-title").textContent = isSwitch ? ui.modal.machine.label : `机器 ${idx + 1}`;
      slot(card, "dmm-remove").disabled = ui.modal.machines.length <= 1;
      setVis(slot(card, "dmm-remove"), !fixedMachine);

      // B-5: Running machine slot hint when prefilled from partial/running preset in deploy mode without updatePreset
      const showRunHint = ui.modal.mode === "deploy" && Boolean(md.sourceMachineId) && !ui.modal.updatePreset;
      setVis(slot(card, "dmm-running-hint"), showRunHint);

      setVis(slot(card, "dmm-account"), !fixedMachine);
      setVis(slot(card, "dmm-account-text"), fixedMachine);
      setVis(slot(card, "dmm-gpu-wrap"), !fixedMachine);
      setVis(slot(card, "dmm-measured-wrap"), fixedMachine);
      setVis(slot(card, "dmm-current-wrap"), isSwitch);
      setVis(slot(card, "dmm-replace-all"), isSwitch);
      if (isTakeover) {
        slot(card, "dmm-account-text").textContent = maskedAccount(md.account, accountMap);
        slot(card, "dmm-measured").textContent = measuredHardwareLine(ui.modal.inspection);
      } else if (isSwitch) {
        const m = ui.modal.machine;
        const acct = accountMap.get(m.account);
        const balance = acct && acct.balance != null ? ` · 余 ${acct.balance.toFixed(2)}` : "";
        slot(card, "dmm-account-text").textContent = `${maskedAccount(m.account, accountMap)}${balance}`;
        setVis(slot(card, "dmm-takeover-tag"), Boolean(m.takeover));
        setVis(slot(card, "dmm-notebook-note"), Boolean(m.takeover));
        slot(card, "dmm-models-title").textContent = "更换为";
        slot(card, "dmm-models-hint").textContent = "（勾选的就是更换后这台机器上的全部模型；目录来自 models.json）";
      } else {
        fillDmAccountSelect(slot(card, "dmm-account"), md, accounts);
        fillDmGpuChoices(slot(card, "dmm-gpus"), md, idx, accountMap.get(md.account), catalogGpus, catGpuMap);
        patchDmHighMem(card, md);
      }

      const modelsBox = slot(card, "dmm-models");
      const selectedSet = new Set(md.models);
      for (const grp of groupedModels) {
        const gNode = cloneTemplate("tpl-dm-model-group");
        const eng = grp.models[0] ? enumLabel(ENGINE_LABELS, grp.models[0].engine) : "";
        const pref = grp.models[0] ? grp.models[0].route_prefix : "";
        slot(gNode, "group-title").textContent = `${enumLabel(MODEL_KIND_LABELS, grp.kind)} · ${eng} · 走 ${pref}`;
        const itemsEl = slot(gNode, "group-items");
        for (const cm of grp.models) {
          const row = cloneTemplate("tpl-dm-model");
          const cb = slot(row, "model-check");
          cb.value = cm.id;
          cb.checked = selectedSet.has(cm.id);
          slot(row, "model-name").textContent = cm.name;
          const noteEl = slot(row, "model-note");
          if (cm.note) {
            noteEl.textContent = `· ${cm.note}`;
            setVis(noteEl, true);
          }
          slot(row, "model-need").textContent = `显存 ${fmtNum(cm.vram_gib)} · 磁盘 ${fmtNum(cm.disk_gib)} GB`;
          if (isSwitch) {
            setVis(slot(row, "model-current"), current.has(cm.id));
            const route = { prefix: cm.route_prefix, served_name: cm.served_name, kind: cm.kind };
            slot(row, "model-route").replaceChildren("走 ", ...switchParts.routeNodes(route));
            setVis(slot(row, "model-route"), true);
          }
          itemsEl.appendChild(row);
        }
        modelsBox.appendChild(gNode);
      }

      // A model id no longer in the catalog stays as a checked row so the preset can be repaired by unchecking it
      // (same treatment as a deleted account or a GPU missing from the catalog above).
      const catalogIds = new Set((ui.state.catalog.models || []).map((cm) => cm.id));
      const missingIds = md.models.filter((mid) => !catalogIds.has(mid));
      if (missingIds.length > 0) {
        const gNode = cloneTemplate("tpl-dm-model-group");
        slot(gNode, "group-title").textContent = "不在目录中";
        const itemsEl = slot(gNode, "group-items");
        for (const mid of missingIds) {
          const row = cloneTemplate("tpl-dm-model");
          const cb = slot(row, "model-check");
          cb.value = mid;
          cb.checked = true;
          slot(row, "model-name").textContent = mid;
          const noteEl = slot(row, "model-note");
          noteEl.textContent = "· 已从模型目录删除，取消勾选即可移除";
          setVis(noteEl, true);
          itemsEl.appendChild(row);
        }
        modelsBox.appendChild(gNode);
      }

      wrap.appendChild(card);
    });
  }

  function renderModalFooterAndUpdateOption() {
    const backdrop = slot(document, "deploy-modal");
    if (ui.modal.mode !== "deploy") return;

    const presets = (ui.state && ui.state.presets) || [];
    const srcPreset = ui.modal.presetId ? presets.find((p) => p.id === ui.modal.presetId) || null : null;
    const cb = slot(backdrop, "dm-update-preset");
    const lblWrap = slot(backdrop, "dm-update-label-wrap");
    const lblText = slot(backdrop, "dm-update-label");
    const subText = slot(backdrop, "dm-update-sub");
    const disReason = slot(backdrop, "dm-update-disabled-reason");

    if (srcPreset) {
      lblText.textContent = `同时更新原预设「${srcPreset.name}」`;
      subText.textContent = "默认不勾选：本次微调仅对这次部署生效，不改动原预设模板";
      const canEdit = Boolean(srcPreset.edit && srcPreset.edit.allowed);
      if (!canEdit) {
        ui.modal.updatePreset = false;
        cb.checked = false;
        cb.disabled = true;
        lblWrap.classList.add("is-disabled");
        disReason.textContent = `当前不可更新原预设：${(srcPreset.edit && srcPreset.edit.reason) || "原预设存在未结束机器"}`;
        setVis(disReason, true);
      } else {
        cb.disabled = ui.modal.saving;
        cb.checked = Boolean(ui.modal.updatePreset);
        lblWrap.classList.remove("is-disabled");
        setVis(disReason, false);
      }
    } else {
      lblText.textContent = "同时保存为新预设";
      subText.textContent = "勾选后将当前配置保存至「预设」清单供后续复用";
      cb.disabled = ui.modal.saving;
      cb.checked = Boolean(ui.modal.updatePreset);
      lblWrap.classList.remove("is-disabled");
      setVis(disReason, false);
    }
  }

  // The catalog model a card's check named by its id, served under the name the check gave it (MachineFitView.served_names).
  function servedAs(mf, cm) {
    const name = mf && mf.served_names ? mf.served_names[cm.id] : undefined;
    return name ? { ...cm, served_name: name } : cm;
  }

  // The models of a card that will be served under a numbered name: another machine serves the catalog's name.
  function renderServedNames(list, mf) {
    const renamed = (ui.state.catalog.models || []).filter((cm) => servedAs(mf, cm).served_name !== cm.served_name);
    list.replaceChildren(
      ...renamed.map((cm) => {
        const li = cloneTemplate("tpl-dm-served");
        const as = servedAs(mf, cm);
        slot(li, "dms-model").textContent = cm.name;
        slot(li, "dms-name").textContent = as.served_name;
        slot(li, "dms-route").replaceChildren(...switchParts.routeNodes({ prefix: cm.route_prefix, served_name: as.served_name, kind: cm.kind }));
        slot(li, "dms-base").textContent = cm.served_name;
        return li;
      })
    );
    setVis(list, renamed.length > 0);
  }

  function renderModalFit() {
    const backdrop = slot(document, "deploy-modal");
    if (!ui.modal.open) return;

    showError(slot(backdrop, "dm-error"), ui.modal.error);

    const fit = ui.modal.fit;
    const cards = backdrop.querySelectorAll(".machine-edit");
    cards.forEach((card, idx) => {
      const mf = fit && fit.machines && fit.machines[idx];
      if (ui.modal.mode === "switch") slot(card, "dmm-measured").textContent = switchParts.hardwareLine(ui.modal.machine, mf, fmtNum);
      const vramText = slot(card, "dmm-vram-text");
      const vramBar = slot(card, "dmm-vram-bar");
      const vramFill = slot(card, "dmm-vram-fill");
      const diskText = slot(card, "dmm-disk-text");
      const diskBar = slot(card, "dmm-disk-bar");
      const diskFill = slot(card, "dmm-disk-fill");
      const diskEst = slot(card, "dmm-disk-estimated");
      const verdict = slot(card, "dmm-verdict");
      renderServedNames(slot(card, "dmm-served"), ui.modal.mode === "edit" ? null : mf);

      if (!mf) {
        card.classList.remove("is-refused");
        vramText.textContent = "—";
        vramText.className = "res-v num";
        setResBar(vramBar, vramFill, 0, false);
        diskText.textContent = "—";
        setResBar(diskBar, diskFill, 0, false);
        setVis(diskEst, false);
        setVis(verdict, false);
        return;
      }

      card.classList.toggle("is-refused", !mf.ok);
      const vOver = mf.vram.have != null && mf.vram.need > mf.vram.have;
      const vPct = mf.vram.have ? (mf.vram.need / mf.vram.have) * 100 : 0;
      vramText.textContent = mf.vram.have != null ? `${fmtNum(mf.vram.need)} / ${fmtNum(mf.vram.have)} GB` : `${fmtNum(mf.vram.need)} GB`;
      vramText.className = vOver ? "res-v num is-over" : pctTone(vPct) ? `res-v num ${pctTone(vPct)}` : "res-v num";
      setResBar(vramBar, vramFill, vPct, vOver);

      const dOver = mf.disk.have != null && mf.disk.need > mf.disk.have;
      const dPct = mf.disk.have ? (mf.disk.need / mf.disk.have) * 100 : 0;
      diskText.textContent = mf.disk.have != null ? `${fmtNum(mf.disk.need)} / ${fmtNum(mf.disk.have)} GB` : `${fmtNum(mf.disk.need)} GB`;
      setResBar(diskBar, diskFill, dPct, dOver);
      setVis(diskEst, Boolean(mf.disk.estimated));

      if (mf.ok) {
        verdict.textContent = "✓ 放得下";
        verdict.className = "verdict verdict-ok";
      } else {
        verdict.textContent = `✗ ${(mf.reasons || []).map((r) => r.message).join("；") || "放不下"}`;
        verdict.className = "verdict verdict-no";
      }
      setVis(verdict, true);
    });

    const fitBox = slot(backdrop, "dm-fit-box");
    const fitVerdict = slot(backdrop, "dm-fit-verdict");
    const fitReasonsEl = slot(backdrop, "dm-fit-reasons");
    fitReasonsEl.textContent = "";

    const texts = MODAL_MODE_TEXTS[ui.modal.mode];
    const incomplete = ui.modal.machines.some((m) => !m.account || !m.gpu || m.models.length === 0);
    if (incomplete) {
      fitBox.className = "fit-box";
      fitVerdict.className = "fit-verdict";
      fitVerdict.textContent = texts.incomplete;
      setVis(fitReasonsEl, false);
    } else if (ui.modal.checking && !fit) {
      fitBox.className = "fit-box";
      fitVerdict.className = "fit-verdict";
      fitVerdict.textContent = "正在调用后端核算显存、磁盘与账号资格…";
      setVis(fitReasonsEl, false);
    } else if (fit && fit.ok) {
      fitBox.className = "fit-box is-ok";
      fitVerdict.className = "fit-verdict is-ok";
      fitVerdict.textContent = texts.fitOk;
      setVis(fitReasonsEl, false);
    } else if (fit && !fit.ok) {
      fitBox.className = "fit-box is-no";
      fitVerdict.className = "fit-verdict is-no";
      fitVerdict.textContent = texts.fitNo;
      const reasons = fit.reasons || [];
      if (reasons.length > 0) {
        for (const r of reasons) {
          const li = document.createElement("li");
          li.textContent = r.message;
          fitReasonsEl.appendChild(li);
        }
        setVis(fitReasonsEl, true);
      } else {
        setVis(fitReasonsEl, false);
      }
    } else {
      fitBox.className = "fit-box";
      fitVerdict.className = "fit-verdict";
      fitVerdict.textContent = "放置核算由后端按模型目录和显卡表给出";
      setVis(fitReasonsEl, false);
    }

    const isSwitch = ui.modal.mode === "switch";
    const fitOk = !incomplete && Boolean(fit && fit.ok);
    setVis(slot(backdrop, "dm-impact"), isSwitch && fitOk);
    const interrupted = isSwitch && fitOk ? renderSwitchImpact(backdrop) : 0;
    const submitBtn = slot(backdrop, "dm-submit");
    submitBtn.textContent = ui.modal.saving
      ? texts.saving
      : interrupted > 0
      ? `${texts.submit}（中断 ${interrupted} 个任务）`
      : texts.submit;
    // Saving a preset may proceed with placement problems; starting machines needs a passing check.
    submitBtn.disabled =
      ui.modal.mode === "edit"
        ? ui.modal.saving || incomplete
        : ui.modal.saving || ui.modal.checking || incomplete || !fit || !fit.ok;
    slot(backdrop, "dm-cancel").disabled = ui.modal.saving;
  }

  // Switch mode, once the check passed: fills 更换影响 and returns the jobs the switch interrupts, which the submit
  // button then names.
  function renderSwitchImpact(backdrop) {
    const box = slot(backdrop, "dm-impact");
    const m = ui.modal.machine;
    const interrupted = switchParts.interruptedJobs(m.instances);
    const chosen = new Set(ui.modal.machines[0].models);
    box.classList.toggle("is-loss", interrupted > 0);
    slot(box, "dm-impact-list").replaceChildren(
      ...switchParts.impactItems({
        instances: m.instances,
        selected: ui.state.catalog.models.filter((cm) => chosen.has(cm.id)).map((cm) => servedAs(ui.modal.fit.machines[0], cm)),
        routeOf: switchRouteOf,
        presetName: m.preset_id != null ? m.preset_name : null,
      })
    );
    return interrupted;
  }

  // A deployment or a take-over was accepted: close the dialog and show its first machine on the running page.
  async function showStartedMachines(res) {
    const firstMid = res && res.machine_ids && res.machine_ids.length > 0 ? res.machine_ids[0] : null;
    closeModal();
    ui.runningSub = "active";
    if (firstMid) ui.drawerMachineId = firstMid;
    switchTab("running");
    await pollState(true);
  }

  // PresetDraft: what a preset save and a deployment send (a take-over sends TakeoverRequest instead).
  function buildPresetDraft(name) {
    return { name, idle_minutes: Number(ui.modal.idleMinutes), machines: machineDrafts() };
  }

  async function handleModalSubmit() {
    if (!ui.modal.open || ui.modal.saving) return;
    const name = ui.modal.name.trim();
    if (!name || name.length > 40) {
      ui.modal.error = "请填写名称（1–40 字）";
      renderModalFit();
      return;
    }
    if (ui.modal.machines.some((m) => !m.account || !m.gpu || m.models.length === 0)) {
      ui.modal.error = "每台机器都需要选择账号、GPU，并且至少选 1 个模型";
      renderModalFit();
      return;
    }

    ui.modal.saving = true;
    ui.modal.error = null;
    renderModalFooterAndUpdateOption();
    renderModalFit();

    try {
      if (ui.modal.mode === "edit") {
        const draft = buildPresetDraft(name);
        if (ui.modal.presetId) {
          await apiFetch("PUT", `/api/presets/${encodeURIComponent(ui.modal.presetId)}`, draft);
        } else {
          await apiFetch("POST", "/api/presets", draft);
        }
        closeModal();
        await pollState(true);
      } else if (ui.modal.mode === "takeover") {
        await showStartedMachines(await apiFetch("POST", "/api/unmanaged/takeover", buildTakeoverPayload(name)));
      } else if (ui.modal.mode === "switch") {
        await showStartedMachines(await apiFetch("POST", switchPath(""), buildSwitchPayload(name)));
      } else {
        const res = await apiFetch("POST", "/api/deploy", {
          draft: buildPresetDraft(name),
          source_preset_id: ui.modal.presetId,
          update_preset: Boolean(ui.modal.updatePreset),
        });
        await showStartedMachines(res);
      }
    } catch (err) {
      ui.modal.saving = false;
      if (err.code === "inspection_required" && ui.modal.mode === "takeover") {
        returnTakeoverToInspection(err.message);
        return;
      }
      if (err.status === 404 && ui.modal.mode === "deploy" && ui.modal.presetId) {
        ui.modal.presetId = null;
        ui.modal.updatePreset = false;
        ui.modal.error = "所选预设已不存在，已刷新预设清单，请重新确认后再部署。";
        await pollState(true);
        if (ui.modal.open) {
          renderModal(true);
          scheduleModalCheck(true);
        }
        return;
      }
      if (err.code === "deploy_refused" && err.details && typeof err.details === "object") {
        ui.modal.fit = err.details;
      }
      ui.modal.error = err.message;
      renderModalFooterAndUpdateOption();
      renderModalFit();
    }
  }

  /* ---------- 3. Accounts TAB ---------- */

  function renderAccounts(accounts) {
    setVis(slot(document, "accounts-loading"), false);
    const items = accounts || [];
    const has = items.length > 0;
    setVis(slot(document, "accounts-empty"), !has);
    setVis(slot(document, "accounts-table-wrap"), has);
    setVis(slot(document, "accounts-note"), has);
    pruneMapKeys(ui.accountErrors, new Set(items.map((a) => a.email)));

    const tbody = slot(document, "accounts-list");
    const keys = items.map((a) => {
      let row = ui.accountNodes.get(a.email);
      if (!row) {
        row = cloneTemplate("tpl-account-row");
        ui.accountNodes.set(a.email, row);
      }
      patchAccountRow(row, a);
      return a.email;
    });
    syncKeyedChildren(tbody, ui.accountNodes, keys);

    const alertsBox = slot(document, "accounts-alerts");
    const frag = document.createDocumentFragment();
    for (const a of items) {
      if (a.auth === "reauth_required") {
        const p = cloneTemplate("tpl-account-alert");
        p.classList.add("alert-danger");
        slot(p, "aa-text").textContent = `${a.email_masked} 授权已过期：余额、可申请 GPU 和机器状态暂时未知。`;
        const btn = slot(p, "aa-reauth");
        btn.dataset.accountEmail = a.email;
        btn.dataset.accountMasked = a.email_masked;
        setVis(btn, true);
        frag.appendChild(p);
      }
      if (a.below_threshold && a.balance != null) {
        const p = cloneTemplate("tpl-account-alert");
        const actTxt = a.action === "release" ? "自动释放机器" : "只提醒";
        slot(p, "aa-text").textContent = `${a.email_masked} 余额 ${a.balance.toFixed(2)} 低于阈值 ${fmtNum(a.threshold)}：已按设置${actTxt}。`;
        frag.appendChild(p);
      }
      const errMsg = ui.accountErrors.get(a.email);
      if (errMsg) {
        const p = document.createElement("p");
        p.className = "fail-line";
        p.setAttribute("role", "alert");
        p.textContent = `${a.email_masked}：${errMsg}`;
        frag.appendChild(p);
      }
    }
    alertsBox.textContent = "";
    alertsBox.appendChild(frag);
    setVis(alertsBox, alertsBox.childNodes.length > 0);
  }

  function accountAnchorId(email) {
    const local = String(email || "").split("@")[0];
    const safe = local.replace(/[^\p{L}\p{N}_-]/gu, "-");
    return `acct-${safe || "account"}`;
  }

  function patchAccountRow(row, a) {
    row.id = accountAnchorId(a.email);
    row.dataset.account = a.email;
    const busy = ui.accountBusy.has(a.email);

    slot(row, "email-masked").textContent = a.email_masked;
    const am = enumMeta(AUTH_META, a.auth);
    setTag(slot(row, "auth-tag"), am.text, am.cls);

    slot(row, "balance-text").textContent = a.balance != null ? a.balance.toFixed(2) : "—";
    const lowTag = slot(row, "below-threshold-tag");
    if (a.below_threshold) {
      setTag(lowTag, a.action === "release" ? "已触发释放" : "低余额", a.action === "release" ? "tag-danger" : "tag-warn");
      setVis(lowTag, true);
    } else {
      setVis(lowTag, false);
    }

    const rateEl = slot(row, "rate-text");
    if (a.rate_hourly == null) rateEl.textContent = "—";
    else if (a.rate_hourly === 0) rateEl.textContent = "未运行";
    else rateEl.textContent = `${a.rate_hourly.toFixed(2)} / 时`;

    slot(row, "hours-left-text").textContent = a.hours_left != null ? `${a.hours_left.toFixed(1)} 时` : "—";

    const thInput = slot(row, "threshold-input");
    if (document.activeElement !== thInput) thInput.value = fmtNum(a.threshold);
    thInput.disabled = busy;
    const thSel = slot(row, "threshold-action");
    if (document.activeElement !== thSel) thSel.value = a.action;
    thSel.disabled = busy;

    const capInput = slot(row, "max-machines-input");
    if (document.activeElement !== capInput) capInput.value = a.max_machines == null ? "" : String(a.max_machines);
    capInput.disabled = busy;

    const gpusBox = slot(row, "gpus");
    gpusBox.textContent = "";
    if (a.gpus && a.gpus.length > 0) {
      const frag = document.createDocumentFragment();
      for (const g of a.gpus) {
        const sp = cloneTemplate("tpl-account-gpu");
        sp.textContent = g.id;
        if (!g.eligible) sp.classList.add("is-no");
        frag.appendChild(sp);
      }
      gpusBox.appendChild(frag);
    } else {
      gpusBox.textContent = "—";
    }

    slot(row, "machines-count").textContent = String(a.machines_count);

    const reauthBtn = qs(row, '[data-action="reauth-account"]');
    setVis(reauthBtn, a.auth === "reauth_required");
    reauthBtn.disabled = busy;

    const delBtn = qs(row, '[data-action="delete-account"]');
    delBtn.disabled = busy || !a.deletable;
    delBtn.title = a.delete_reason || "";
  }

  /* ---------- OAuth drawer ---------- */

  async function startOAuthFlow(reauthEmail, reauthMasked) {
    ui.oauth.reauthEmail = reauthEmail || null;
    ui.oauth.reauthMasked = reauthMasked || null;
    ui.oauth.flowId = null;
    ui.oauth.url = null;
    ui.oauth.loading = true;

    const noteEl = slot(document, "oauth-reauth-note");
    if (reauthEmail) {
      noteEl.textContent = `正在为 ${reauthMasked || reauthEmail} 重新授权：请在 Google 页面选择同一账号。`;
      setVis(noteEl, true);
    } else {
      setVis(noteEl, false);
    }
    slot(document, "oauth-url").textContent = "正在获取授权网址…";
    qs(document, '[data-action="oauth-open"]').disabled = true;
    qs(document, '[data-action="oauth-copy"]').disabled = true;
    setVis(qs(document, '[data-action="oauth-refresh"]'), false);
    showError(slot(document, "oauth-error"), "");

    try {
      const body = reauthEmail ? { reauth_email: reauthEmail } : {};
      const data = await apiFetch("POST", "/api/oauth", body);
      ui.oauth.flowId = data.flow_id;
      ui.oauth.url = data.url;
      slot(document, "oauth-url").textContent = data.url;
      qs(document, '[data-action="oauth-open"]').disabled = false;
      qs(document, '[data-action="oauth-copy"]').disabled = false;
    } catch (err) {
      slot(document, "oauth-url").textContent = "获取失败";
      showError(slot(document, "oauth-error"), err.message);
      setVis(qs(document, '[data-action="oauth-refresh"]'), true);
    } finally {
      ui.oauth.loading = false;
    }
  }

  async function submitOAuthCode() {
    if (ui.oauth.submitting) return;
    const codeEl = slot(document, "oauth-code");
    const errEl = slot(document, "oauth-error");
    const code = codeEl.value.trim();
    if (!ui.oauth.flowId) {
      showError(errEl, "授权会话尚未就绪，请先点击「重新获取」。");
      setVis(qs(document, '[data-action="oauth-refresh"]'), true);
      return;
    }
    if (!code) {
      showError(errEl, "请先粘贴 Google 返回的授权码。");
      return;
    }

    ui.oauth.submitting = true;
    const submitBtn = qs(document, '[data-action="oauth-submit"]');
    submitBtn.disabled = true;
    submitBtn.textContent = "验证中…";
    showError(errEl, "");

    try {
      await apiFetch("POST", "/api/accounts", { flow_id: ui.oauth.flowId, code });
      resetOAuthDrawer();
      await pollState(true);
    } catch (err) {
      showError(errEl, err.message);
      if (err.code === "auth_flow_expired") {
        ui.oauth.flowId = null;
        setVis(qs(document, '[data-action="oauth-refresh"]'), true);
      }
    } finally {
      ui.oauth.submitting = false;
      submitBtn.disabled = false;
      submitBtn.textContent = "确认添加";
    }
  }

  function resetOAuthDrawer() {
    ui.oauth = { flowId: null, url: null, reauthEmail: null, reauthMasked: null, loading: false, submitting: false };
    slot(document, "oauth-code").value = "";
    slot(document, "oauth-url").textContent = "正在获取授权网址…";
    setVis(slot(document, "oauth-reauth-note"), false);
    showError(slot(document, "oauth-error"), "");
    slot(document, "oauth-details").open = false;
  }

  /* ---------- 4. Gateway TAB ---------- */

  function renderGateway(gw) {
    if (!gw) return;
    setVis(slot(document, "gw-lan-line"), Boolean(gw.lan_url));
    if (gw.lan_url) slot(document, "gw-lan-url").textContent = gw.lan_url;
    slot(document, "gw-local-url").textContent = gw.local_url;

    const keyEl = slot(document, "gw-key");
    const revealed = ui.gateway.revealedKey;
    keyEl.textContent = revealed || gw.key_masked;
    const toggleBtn = qs(document, '[data-action="toggle-gw-key"]');
    toggleBtn.textContent = revealed ? "隐藏" : "显示";
    toggleBtn.disabled = ui.gateway.busy;
    qs(document, '[data-action="copy-gw-key"]').disabled = ui.gateway.busy;
    qs(document, '[data-action="regen-gw-key"]').disabled = ui.gateway.busy;

    const buBody = slot(document, "gw-base-urls");
    buBody.textContent = "";
    const buFrag = document.createDocumentFragment();
    for (const kind of KIND_ORDER) {
      if (!gw.base_urls || !gw.base_urls[kind]) continue;
      const tr = cloneTemplate("tpl-base-url-row");
      slot(tr, "bu-label").textContent = enumLabel(BASE_URL_LABELS, kind);
      slot(tr, "bu-url").textContent = gw.base_urls[kind];
      qs(tr, '[data-action="copy-base-url"]').dataset.copyValue = gw.base_urls[kind];
      buFrag.appendChild(tr);
    }
    buBody.appendChild(buFrag);

    const routes = gw.routes || [];
    setVis(slot(document, "gw-routes-empty"), routes.length === 0);
    setVis(slot(document, "gw-routes-wrap"), routes.length > 0);
    const rtBody = slot(document, "gw-routes");
    rtBody.textContent = "";
    const rtFrag = document.createDocumentFragment();
    for (const r of routes) {
      const tr = cloneTemplate("tpl-route-row");
      tr.dataset.servedName = r.served_name;
      slot(tr, "route-prefix").textContent = `${r.prefix}/*`;
      slot(tr, "route-model").textContent = r.served_name;
      slot(tr, "route-target").textContent = r.machine_label || "—";
      const rm = enumMeta(ROUTE_STATE_META, r.state);
      const stTxt = r.detail ? `${rm.text} · ${r.detail}` : rm.text;
      setTag(slot(tr, "route-state"), stTxt, rm.cls);

      const testBtn = qs(tr, '[data-action="test-route"]');
      const testable = TESTABLE_ROUTE_KINDS.has(r.kind) && isRouteAvailable(r);
      setVis(testBtn, testable);
      if (testable) {
        const testingThis = ui.gateway.testingModel === r.served_name;
        testBtn.disabled = Boolean(ui.gateway.testingModel);
        testBtn.textContent = testingThis ? "测试中…" : "测试";
      }
      rtFrag.appendChild(tr);
    }
    rtBody.appendChild(rtFrag);
  }

  /* ---------- 5. Catalog TAB ---------- */

  function renderCatalog(cat) {
    setVis(slot(document, "catalog-loading"), false);
    if (!cat) return;
    slot(document, "catalog-path").textContent = cat.path || "models.json";

    const errBox = slot(document, "catalog-error-box");
    if (cat.error) {
      const reasons = cat.error.reasons;
      slot(document, "catalog-error-text").textContent = `models.json 读取失败（${reasons.length} 项）：`;
      slot(document, "catalog-error-reasons").replaceChildren(reasonList(reasons));
      setVis(errBox, true);
    } else {
      setVis(errBox, false);
    }

    const gpus = cat.gpus || [];
    setVis(slot(document, "catalog-gpus-card"), gpus.length > 0);
    const gpuBody = slot(document, "catalog-gpus");
    gpuBody.textContent = "";
    const gFrag = document.createDocumentFragment();
    for (const g of gpus) {
      const tr = cloneTemplate("tpl-catalog-gpu-row");
      slot(tr, "cg-id").textContent = g.id;
      slot(tr, "cg-vram").textContent = `${fmtNum(g.vram_gib)} GB`;
      slot(tr, "cg-disk").textContent = `${fmtNum(g.disk_gib)} GB`;
      setVis(slot(tr, "cg-disk-estimated"), Boolean(g.disk_estimated));
      gFrag.appendChild(tr);
    }
    gpuBody.appendChild(gFrag);

    window.ColabCatalogEdit.update(cat);
  }

  /* ---------- Polling ---------- */

  async function pollState(force) {
    if (ui.pollInFlight) {
      if (force) ui.pollPending = true;
      return;
    }
    ui.pollInFlight = true;
    ui.pollPending = false;
    const connErr = slot(document, "conn-error");
    let data = null;
    try {
      data = await apiFetch("GET", "/api/state");
      setVis(connErr, false);
    } catch (err) {
      showError(connErr, `无法连接管理器：${err.message}`);
      ui.pollInFlight = false;
      if (ui.pollPending) {
        ui.pollPending = false;
        await pollState(false);
      }
      return;
    }
    try {
      renderAll(data);
      if (ui.drawerMachineId) await pollMachineLog(ui.drawerMachineId);
    } finally {
      ui.pollInFlight = false;
      if (ui.pollPending) {
        ui.pollPending = false;
        await pollState(false);
      }
    }
  }

  /* ---------- Action handlers (zero optimistic state; await server truth) ---------- */

  async function runAccountMutation(acctRow, fn) {
    const email = acctRow.dataset.account;
    if (!email || ui.accountBusy.has(email)) return;
    ui.accountErrors.delete(email);
    ui.accountBusy.add(email);
    if (ui.state) renderAccounts(ui.state.accounts);
    try {
      await fn(email);
      ui.accountBusy.delete(email);
      await pollState(true);
    } catch (err) {
      ui.accountBusy.delete(email);
      ui.accountErrors.set(email, err.message);
      if (ui.state) renderAccounts(ui.state.accounts);
    }
  }

  function handleAccountThresholdSave(acctRow) {
    const rawVal = Number(slot(acctRow, "threshold-input").value);
    const action = slot(acctRow, "threshold-action").value;
    if (Number.isNaN(rawVal) || rawVal < 0) {
      ui.accountErrors.set(acctRow.dataset.account, "阈值必须是大于等于 0 的数字");
      if (ui.state) renderAccounts(ui.state.accounts);
      return;
    }
    runAccountMutation(acctRow, (email) =>
      apiFetch("PUT", `/api/accounts/${encodeURIComponent(email)}/threshold`, { threshold: rawVal, action })
    );
  }

  // 同时运行台数上限: empty is 不限 (null); the manager checks the number and states what it refuses.
  function handleAccountMaxMachinesSave(acctRow) {
    const raw = slot(acctRow, "max-machines-input").value.trim();
    const max_machines = raw === "" ? null : Number(raw);
    runAccountMutation(acctRow, (email) =>
      apiFetch("PUT", `/api/accounts/${encodeURIComponent(email)}/max-machines`, { max_machines })
    );
  }

  function handleAccountDelete(acctRow) {
    runAccountMutation(acctRow, (email) => apiFetch("DELETE", `/api/accounts/${encodeURIComponent(email)}`, {}));
  }

  async function handlePresetMutation(pid, action) {
    if (!pid || ui.presetBusy.has(pid)) return;
    ui.presetErrors.delete(pid);
    ui.presetBusy.add(pid);
    showError(slot(document, "presets-action-error"), "");
    if (ui.state) renderAll(ui.state);
    try {
      const enc = encodeURIComponent(pid);
      if (action === "stop-preset") await apiFetch("POST", `/api/presets/${enc}/stop`, {});
      else if (action === "delete-preset") await apiFetch("DELETE", `/api/presets/${enc}`, {});
      ui.presetBusy.delete(pid);
      await pollState(true);
    } catch (err) {
      ui.presetBusy.delete(pid);
      ui.presetErrors.set(pid, err.message);
      if (ui.state) renderAll(ui.state);
    }
  }

  async function handleMachineStop(mid) {
    if (!mid || ui.machineStopBusy.has(mid)) return;
    ui.machineActionErrors.delete(mid);
    ui.machineStopBusy.add(mid);
    if (ui.state) rerenderRunning();
    try {
      await apiFetch("POST", `/api/machines/${encodeURIComponent(mid)}/stop`, {});
      ui.machineStopBusy.delete(mid);
      await pollState(true);
    } catch (err) {
      ui.machineStopBusy.delete(mid);
      ui.machineActionErrors.set(mid, err.message);
      if (ui.state) rerenderRunning();
    }
  }

  async function handleMachineIdleChange(mid, sel) {
    if (!mid || ui.idleBusy.has(mid)) return;
    const minutes = Number(sel.value);
    ui.idleErrors.delete(mid);
    ui.idleBusy.add(mid);
    if (ui.state) rerenderRunning();
    try {
      await apiFetch("PUT", `/api/machines/${encodeURIComponent(mid)}/idle`, { idle_minutes: minutes });
      ui.idleBusy.delete(mid);
      await pollState(true);
    } catch (err) {
      ui.idleBusy.delete(mid);
      ui.idleErrors.set(mid, err.message);
      if (ui.state) rerenderRunning();
    }
  }

  async function handleClearEnded() {
    if (ui.clearEndedBusy) return;
    ui.clearEndedBusy = true;
    ui.clearEndedError = null;
    if (ui.state) rerenderRunning();
    try {
      await apiFetch("DELETE", "/api/machines/ended", {});
      ui.clearEndedBusy = false;
      await pollState(true);
    } catch (err) {
      ui.clearEndedBusy = false;
      ui.clearEndedError = err.message;
      if (ui.state) rerenderRunning();
    }
  }

  async function handleUnmanagedRelease(row) {
    const account = row.dataset.account;
    const endpoint = row.dataset.endpoint;
    const key = `${account}\0${endpoint}`;
    if (!account || !endpoint || ui.unmanagedBusy.has(key)) return;
    ui.unmanagedErrors.delete(key);
    ui.unmanagedBusy.set(key, "release");
    if (ui.state) rerenderRunning();
    try {
      await apiFetch("POST", "/api/unmanaged/release", { account, endpoint });
      ui.unmanagedBusy.delete(key);
      await pollState(true);
    } catch (err) {
      ui.unmanagedBusy.delete(key);
      ui.unmanagedErrors.set(key, err.message);
      if (ui.state) rerenderRunning();
    }
  }

  // The inspection connects to the machine and measures it; the manager answers only when it is done (usually
  // under a minute, a few minutes at most), so the row stays "检查中…" for the whole request and the request
  // carries no timeout of its own (apiFetch sets none). A refusal or an error is shown as given; a pass opens
  // the dialog unless another dialog is open, whose draft must survive: the row simply offers 接管并部署 again,
  // and the manager answers that second press at once from the inspection it keeps for 10 minutes.
  async function handleUnmanagedTakeover(row) {
    const account = row.dataset.account;
    const endpoint = row.dataset.endpoint;
    const key = `${account}\0${endpoint}`;
    if (!account || !endpoint || ui.unmanagedBusy.has(key)) return;
    ui.unmanagedErrors.delete(key);
    ui.unmanagedBusy.set(key, "inspect");
    if (ui.state) rerenderRunning();
    try {
      const inspection = await apiFetch("POST", "/api/unmanaged/inspect", { account, endpoint });
      ui.unmanagedBusy.delete(key);
      if (inspection.refusal !== null) ui.unmanagedErrors.set(key, inspection.refusal);
      else if (!document.querySelector(".modal-backdrop:not([hidden])")) openTakeoverModal(inspection);
    } catch (err) {
      ui.unmanagedBusy.delete(key);
      ui.unmanagedErrors.set(key, err.message);
    }
    if (ui.state) rerenderRunning();
  }

  async function handleGatewayKeyAction(action, btn) {
    if (ui.gateway.busy) return;
    showError(slot(document, "gw-key-error"), "");

    if (action === "toggle-gw-key" && ui.gateway.revealedKey) {
      ui.gateway.revealedKey = null;
      if (ui.state) renderGateway(ui.state.gateway);
      return;
    }
    if (action === "copy-gw-key" && ui.gateway.revealedKey) {
      await copyString(ui.gateway.revealedKey, btn);
      return;
    }

    ui.gateway.busy = true;
    if (ui.state) renderGateway(ui.state.gateway);
    try {
      if (action === "toggle-gw-key") {
        ui.gateway.revealedKey = (await apiFetch("GET", "/api/gateway/key")).key;
      } else if (action === "copy-gw-key") {
        await copyString((await apiFetch("GET", "/api/gateway/key")).key, btn);
      } else if (action === "regen-gw-key") {
        const res = await apiFetch("POST", "/api/gateway/key", {});
        if (ui.gateway.revealedKey) ui.gateway.revealedKey = res.key;
        await pollState(true);
      }
    } catch (err) {
      showError(slot(document, "gw-key-error"), err.message);
    } finally {
      ui.gateway.busy = false;
      if (ui.state) renderGateway(ui.state.gateway);
    }
  }

  async function handleGatewayTest(servedName) {
    if (!servedName || ui.gateway.testingModel) return;
    const resEl = slot(document, "gw-test-result");
    const errEl = slot(document, "gw-test-error");
    setVis(resEl, false);
    setVis(errEl, false);

    ui.gateway.testingModel = servedName;
    if (ui.state) renderGateway(ui.state.gateway);
    try {
      const res = await apiFetch("POST", "/api/gateway/test", { served_name: servedName });
      if (res && res.kind === "llm") {
        resEl.textContent = `测试 ${servedName}：${res.reply} · 首字 ${Number(res.ttft_s).toFixed(2)} s · 速度 ${Math.round(Number(res.tok_per_s))} tok/s`;
        setVis(resEl, true);
      } else if (res && res.kind === "image") {
        resEl.textContent = `测试 ${servedName}：出图正常 · ${res.width}×${res.height} · ${Number(res.elapsed_s).toFixed(2)} s`;
        setVis(resEl, true);
      } else if (res && res.kind === "video") {
        resEl.textContent = `测试 ${servedName}：测试通过（视频 ${res.width}×${res.height}，耗时 ${Number(res.elapsed_s).toFixed(2)}s）`;
        setVis(resEl, true);
      } else {
        showError(errEl, `测试 ${servedName} 返回未知结果类型：${res ? String(res.kind) : "空响应"}（期望 llm、image 或 video）`);
      }
    } catch (err) {
      showError(errEl, `测试 ${servedName} 失败：${err.message}`);
    } finally {
      ui.gateway.testingModel = null;
      if (ui.state) renderGateway(ui.state.gateway);
    }
  }

  async function handleReloadCatalog(btn) {
    btn.disabled = true;
    try {
      await apiFetch("POST", "/api/catalog/reload", {});
      await pollState(true);
    } catch (err) {
      setVis(slot(document, "catalog-error-box"), true);
      slot(document, "catalog-error-text").textContent = `重新读取失败：${err.message}`;
      slot(document, "catalog-error-reasons").replaceChildren();
    } finally {
      btn.disabled = false;
    }
  }

  /* ---------- Event delegation ---------- */

  function openReauth(email, masked) {
    switchTab("accounts");
    const oauthDetails = slot(document, "oauth-details");
    oauthDetails.open = true;
    startOAuthFlow(email, masked);
    oauthDetails.scrollIntoView({ block: "nearest" });
  }

  const CLICK_ACTIONS = {
    "select-tab": (btn) => switchTab(btn.dataset.tab),
    "goto-tab": (btn) => switchTab(btn.dataset.targetTab),
    "todo-jump": (btn, ev) => {
      ev.preventDefault();
      navigateToAnchor(btn.getAttribute("href"));
    },
    "select-running-sub": (btn) => {
      ui.runningSub = btn.dataset.sub === "history" ? "history" : "active";
      if (ui.state) rerenderRunning();
    },
    "clear-ended": () => handleClearEnded(),
    "open-deploy-modal": () => openDeployModal(undefined),
    "close-deploy-modal": () => closeModal(),
    "add-dm-machine": () => {
      if (!ui.modal.open) return;
      ui.modal.machines.push(makeDefaultModalMachine());
      renderModal(true);
      scheduleModalCheck(false);
    },
    "remove-dm-machine": (btn) => {
      if (!ui.modal.open || ui.modal.machines.length <= 1) return;
      const card = btn.closest(".machine-edit");
      if (!card) return;
      ui.modal.machines.splice(Number(card.dataset.dmMachineIndex), 1);
      renderModal(true);
      scheduleModalCheck(false);
    },
    "open-machine-log": (btn, ev) => {
      ev.stopPropagation();
      const row = btn.closest(".machine-row");
      if (row) openDrawer(row.dataset.machineId);
    },
    "close-drawer": () => closeDrawer(),
    "filter-log": (btn) => {
      ui.logFilter = btn.dataset.src || "all";
      const drawer = slot(document, "log-drawer");
      for (const b of drawer.querySelectorAll('[data-action="filter-log"]')) {
        b.classList.toggle("is-active", b.dataset.src === ui.logFilter);
      }
      if (ui.drawerMachineId) renderDrawerLog(ui.drawerMachineId);
    },
    "copy-drawer-log": (btn) => {
      const pre = slot(document, "dr-log-pre");
      if (pre) copyString(pre.textContent, btn);
    },
    "stop-machine": (btn, ev) => {
      ev.stopPropagation();
      const row = btn.closest(".machine-row");
      if (row) handleMachineStop(row.dataset.machineId);
    },
    "stop-drawer-machine": () => {
      if (ui.drawerMachineId) handleMachineStop(ui.drawerMachineId);
    },
    "switch-machine": (btn, ev) => {
      ev.stopPropagation();
      const row = btn.closest(".machine-row");
      if (row) openSwitchModal(row.dataset.machineId);
    },
    "switch-drawer-machine": () => {
      if (ui.drawerMachineId) openSwitchModal(ui.drawerMachineId);
    },
    // 全部替换: uncheck every model the machine runs now, keeping the other choices
    "switch-replace-all": () => {
      if (!ui.modal.open || ui.modal.mode !== "switch") return;
      const current = new Set(ui.modal.machine.instances.map((i) => i.entry_id));
      ui.modal.machines[0].models = ui.modal.machines[0].models.filter((id) => !current.has(id));
      renderModal(true);
      scheduleModalCheck(false);
    },
    "reauth-drawer-account": () => {
      if (!ui.state || !ui.drawerMachineId) return;
      const m = ui.state.machines.find((x) => x.id === ui.drawerMachineId);
      if (!m) return;
      const a = ui.state.accounts.find((x) => x.email === m.account);
      openReauth(m.account, a ? a.email_masked : m.account);
    },
    "onboarding-add-account": () => {
      switchTab("accounts");
      if (ui.state && ui.state.accounts.length === 0) {
        const oauthDetails = slot(document, "oauth-details");
        oauthDetails.open = true;
        if (!ui.oauth.flowId && !ui.oauth.loading) startOAuthFlow(null, null);
        oauthDetails.scrollIntoView({ block: "nearest" });
      }
    },
    "onboarding-new-preset": () => {
      switchTab("presets");
      openPresetEditModal(null);
    },
    "new-preset": () => openPresetEditModal(null),
    "deploy-preset": (btn) => {
      const row = btn.closest(".preset-row");
      if (row) openDeployModal(row.dataset.presetId);
    },
    "stop-preset": (btn) => {
      const row = btn.closest(".preset-row");
      if (row) handlePresetMutation(row.dataset.presetId, "stop-preset");
    },
    "edit-preset": (btn) => {
      const row = btn.closest(".preset-row");
      if (!row || !ui.state) return;
      const p = ui.state.presets.find((x) => x.id === row.dataset.presetId);
      if (p) openPresetEditModal(p);
    },
    "delete-preset": (btn) => {
      const row = btn.closest(".preset-row");
      if (row) handlePresetMutation(row.dataset.presetId, "delete-preset");
    },
    "release-unmanaged": (btn) => {
      const row = btn.closest(".unmanaged-row");
      if (row) handleUnmanagedRelease(row);
    },
    "takeover-unmanaged": (btn) => {
      const row = btn.closest(".unmanaged-row");
      if (row) handleUnmanagedTakeover(row);
    },
    "oauth-open": () => ui.oauth.url && window.open(ui.oauth.url, "_blank", "noopener,noreferrer"),
    "oauth-copy": (btn) => copyString(ui.oauth.url, btn),
    "oauth-refresh": () => startOAuthFlow(ui.oauth.reauthEmail, ui.oauth.reauthMasked),
    "oauth-submit": () => submitOAuthCode(),
    "oauth-cancel": () => resetOAuthDrawer(),
    "reauth-account": (btn) => {
      const row = btn.closest(".acct");
      if (row) openReauth(row.dataset.account, slot(row, "email-masked").textContent);
    },
    "reauth-alert-account": (btn) => openReauth(btn.dataset.accountEmail, btn.dataset.accountMasked),
    "delete-account": (btn) => {
      const row = btn.closest(".acct");
      if (row) handleAccountDelete(row);
    },
    "copy-text": (btn) => {
      const target = slot(document, btn.dataset.copyTarget);
      if (target) copyString(target.textContent, btn);
    },
    "copy-base-url": (btn) => copyString(btn.dataset.copyValue, btn),
    "toggle-gw-key": (btn) => handleGatewayKeyAction("toggle-gw-key", btn),
    "copy-gw-key": (btn) => handleGatewayKeyAction("copy-gw-key", btn),
    "regen-gw-key": (btn) => handleGatewayKeyAction("regen-gw-key", btn),
    "test-route": (btn) => {
      const tr = btn.closest("tr");
      if (tr) handleGatewayTest(tr.dataset.servedName);
    },
    "reload-catalog": (btn) => handleReloadCatalog(btn),
  };

  function bindEvents() {
    const oauthDetails = slot(document, "oauth-details");
    const modalBackdrop = slot(document, "deploy-modal");
    const modalForm = slot(document, "dm-form");

    window.addEventListener("hashchange", () => {
      const parsed = parseRouteHash(location.hash);
      if (parsed.anchor && parsed.anchor.startsWith("m-")) {
        focusMachineById(parsed.anchor.slice(2));
        return;
      }
      switchTab(parsed.tab, { skipHash: location.hash === `#tab=${parsed.tab}`, scrollId: parsed.anchor });
    });

    document.addEventListener("keydown", (ev) => {
      if (ev.key === "Escape" && ui.modal.open && !ui.modal.saving) closeModal();
    });

    modalBackdrop.addEventListener("click", (ev) => {
      if (ev.target === modalBackdrop && !ui.modal.saving) closeModal();
    });

    modalForm.addEventListener("submit", (ev) => {
      ev.preventDefault();
      handleModalSubmit();
    });

    oauthDetails.addEventListener("toggle", () => {
      if (oauthDetails.open && !ui.oauth.flowId && !ui.oauth.loading) {
        startOAuthFlow(ui.oauth.reauthEmail, ui.oauth.reauthMasked);
      } else if (!oauthDetails.open) {
        ui.oauth.reauthEmail = null;
        ui.oauth.reauthMasked = null;
      }
    });

    document.addEventListener("click", (ev) => {
      const el = ev.target.closest("[data-action]");
      if (el) {
        if (el.disabled) return;
        const fn = CLICK_ACTIONS[el.dataset.action];
        if (fn) fn(el, ev);
        return;
      }
      const row = ev.target.closest("#machines-table tbody tr.machine-row");
      if (row && !ev.target.closest("select,button,a")) {
        openDrawer(row.dataset.machineId);
      }
    });

    document.addEventListener("change", (ev) => {
      const target = ev.target;
      if (!target) return;

      if (target.matches('[data-slot="threshold-input"], [data-slot="threshold-action"]')) {
        const acctRow = target.closest(".acct");
        if (acctRow) handleAccountThresholdSave(acctRow);
        return;
      }
      if (target.matches('[data-slot="max-machines-input"]')) {
        const acctRow = target.closest(".acct");
        if (acctRow) handleAccountMaxMachinesSave(acctRow);
        return;
      }
      if (target.matches('[data-action="set-idle"]')) {
        const row = target.closest(".machine-row");
        if (row) handleMachineIdleChange(row.dataset.machineId, target);
        return;
      }
      if (target.matches('[data-action="set-drawer-idle"]')) {
        if (ui.drawerMachineId) handleMachineIdleChange(ui.drawerMachineId, target);
        return;
      }

      if (!ui.modal.open || !target.closest("#deploy-modal")) return;

      if (target.matches('[data-slot="dm-preset-sel"]')) {
        applySourcePresetToModal(target.value || null);
        renderModal(true);
        scheduleModalCheck(true);
        return;
      }
      if (target.matches('[data-slot="dm-update-preset"]')) {
        ui.modal.updatePreset = Boolean(target.checked);
        renderModal(true);
        scheduleModalCheck(true);
        return;
      }
      if (target.matches('input[name="dm-idle"]')) {
        ui.modal.idleMinutes = Number(target.value);
        scheduleModalCheck(false);
        return;
      }
      const mCard = target.closest(".machine-edit");
      const md = mCard && ui.modal.machines[Number(mCard.dataset.dmMachineIndex)];
      if (!md) return;
      if (target.matches('[data-slot="dmm-account"]')) {
        md.account = target.value;
        renderModal(true);
        scheduleModalCheck(false);
      } else if (target.matches('[data-slot="gpu-radio"]')) {
        md.gpu = target.value;
        md.highMem = md.highMem && highMemOffered(md.gpu);
        patchDmHighMem(mCard, md);
        scheduleModalCheck(false);
      } else if (target.matches('[data-slot="dmm-highmem"]')) {
        md.highMem = target.checked;
        scheduleModalCheck(false);
      } else if (target.matches('[data-slot="model-check"]')) {
        const set = new Set(md.models);
        if (target.checked) set.add(target.value);
        else set.delete(target.value);
        md.models = Array.from(set);
        scheduleModalCheck(false);
      }
    });

    document.addEventListener("input", (ev) => {
      const target = ev.target;
      if (target && target.matches('[data-slot="dm-name"]')) {
        ui.modal.name = target.value;
        if (ui.modal.error && ui.modal.name.trim()) {
          ui.modal.error = null;
          renderModalFit();
        }
      }
    });
  }

  /* ---------- Bootstrap ---------- */

  function init() {
    const initial = parseRouteHash(location.hash);
    ui.pendingScrollId = initial.anchor;
    switchTab(initial.tab, { skipHash: !location.hash || location.hash === `#tab=${initial.tab}` });
    bindEvents();
    window.ColabGenerate.mount(document.getElementById("generate"), {
      labels: { instanceState: INSTANCE_STATE_META, mediaDone: formatMediaDone, jobStatus: JOB_STATUS_META, mediaKind: MEDIA_KIND_LABELS, modelKind: MODEL_KIND_LABELS },
      fmt: { clock: fmtClock, duration: fmtDuration },
      terminalPhases: TERMINAL_PHASES,
      gotoTab: (tab) => switchTab(tab),
      openDeploy: () => openDeployModal(),
      refresh: () => pollState(true),
    });
    window.ColabPageAccess.mount(slot(document, "pa-row"), { slot, setVis, showError, refresh: () => pollState(true) });
    window.ColabCatalogEdit.mount(document.getElementById("catalog"), document.getElementById("catalog-modal"), {
      labels: { kind: MODEL_KIND_LABELS, engine: ENGINE_LABELS },
      fmtNum,
      groupModelsByKind,
      refresh: () => pollState(true),
    });
    pollState(true);
    ui.pollTimer = setInterval(() => pollState(false), POLL_MS);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
