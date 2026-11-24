/* Colab GPU Manager — frontend wiring (biz layer over manager/web/index.html).
 * Strictly consumes manager/contract.py (§4.1); holds no placement/lifecycle business rules.
 */
(() => {
  "use strict";

  const POLL_MS = 2000;
  const CHECK_DEBOUNCE_MS = 180;
  const KIND_ORDER = ["llm", "image", "video"];
  const TABS = ["deploy", "accounts", "gateway", "catalog"];
  const LEGACY_DEPLOY_TABS = new Set(["overview", "presets"]);
  const TERMINAL_PHASES = new Set(["alloc_failed", "ended"]);
  const AUTO_OPEN_LOG_PHASES = new Set(["allocating", "deploying", "failed", "releasing"]);
  const TESTABLE_ROUTE_KINDS = new Set(["llm", "image"]);

  /* ---------- Authoritative UI label maps (unknown keys pass through verbatim) ---------- */

  const MODEL_KIND_LABELS = { llm: "语言", image: "图像", video: "视频" };
  const BASE_URL_LABELS = { llm: "语言（OpenAI 兼容）", image: "图像", video: "视频" };
  const ENGINE_LABELS = { vllm: "vLLM", comfyui: "ComfyUI" };
  const LOG_SOURCE_LABELS = { local: "本机", agent: "部署", engine: "引擎", gateway: "网关" };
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
    allocating: { text: "申请中", cls: "" },
    deploying: { text: "部署中", cls: "" },
    running: { text: "运行中", cls: "tag-ok" },
    partial: { text: "部分运行", cls: "tag-warn" },
    releasing: { text: "释放中", cls: "tag-warn" },
    attention: { text: "需要关注", cls: "tag-danger" },
  };

  const MACHINE_PHASE_META = {
    allocating: { text: "申请中", cls: "" },
    alloc_failed: { text: "申请失败", cls: "tag-danger" },
    deploying: { text: "部署中", cls: "" },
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
  };

  const INSTANCE_STATE_META = {
    pending: { text: "等待启动", cls: "tag-muted" },
    downloading: { text: "下载中", cls: "" },
    starting: { text: "启动中", cls: "" },
    ready: { text: "运行中", cls: "tag-ok" },
    failed: { text: "失败", cls: "tag-danger" },
    stopped: { text: "已停止", cls: "tag-muted" },
    unknown: { text: "未知", cls: "tag-warn" },
  };

  const ROUTE_STATE_META = {
    available: { text: "可用", cls: "tag-ok" },
    available_unknown: { text: "可用 · 机器状态未知", cls: "tag-warn" },
    allocating: { text: "未就绪 · 申请中", cls: "" },
    deploying: { text: "未就绪 · 部署中", cls: "" },
    reconnecting: { text: "未就绪 · 转发重连中", cls: "tag-warn" },
    failed: { text: "不可用 · 部署失败", cls: "tag-danger" },
    releasing: { text: "释放中", cls: "tag-warn" },
    release_failed: { text: "不可用 · 释放失败", cls: "tag-danger" },
    not_running: { text: "未运行", cls: "tag-muted" },
  };

  const enumLabel = (t, k) => (Object.prototype.hasOwnProperty.call(t, k) ? t[k] : String(k));
  const enumMeta = (t, k) =>
    Object.prototype.hasOwnProperty.call(t, k) ? t[k] : { text: String(k), cls: "tag-muted", danger: false };

  /* ---------- DOM & formatting helpers ---------- */

  const qs = (root, sel) => root.querySelector(sel);
  const slot = (root, name) => root.querySelector(`[data-slot="${name}"]`);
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
  const nowSec = () => Date.now() / 1000;
  const isRouteAvailable = (r) => r.state === "available" || r.state === "available_unknown";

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

  function accountAnchorId(email) {
    const local = String(email || "").split("@", 1)[0];
    return `acct-${local.replace(/[^A-Za-z0-9_-]/g, "-") || "account"}`;
  }

  function maskedAccount(email, accountMap) {
    const acct = accountMap.get(email);
    return acct ? acct.email_masked : email;
  }

  function shortAccount(email, accountMap) {
    const masked = maskedAccount(email, accountMap);
    const at = masked.indexOf("@");
    return at > 0 ? masked.slice(0, at) : masked;
  }

  function formatLogSrc(src, tag) {
    return src === "engine" && tag ? `[${tag}]` : `[${enumLabel(LOG_SOURCE_LABELS, src)}]`;
  }

  function presetStatusBadge(preset) {
    if (preset.status === "undeployed" && preset.fit && !preset.fit.ok) {
      const hasOver = (preset.fit.reasons || []).some((r) => r.code === "vram_over" || r.code === "disk_over");
      return { text: hasOver ? "放不下" : "不能部署", cls: "tag-danger" };
    }
    return enumMeta(PRESET_STATUS_META, preset.status);
  }

  function applyMeter(barEl, fillEl, meterEl, used, total) {
    if (total == null || total <= 0) {
      fillEl.style.setProperty("--v", "0%");
      barEl.className = "bar";
      meterEl.className = "meter";
      return;
    }
    const pct = (used / total) * 100;
    fillEl.style.setProperty("--v", `${Math.max(0, Math.min(100, pct)).toFixed(1)}%`);
    const over = used > total;
    const high = !over && pct >= 85;
    barEl.className = over ? "bar is-over" : high ? "bar is-high" : "bar";
    meterEl.className = over ? "meter is-over" : "meter";
  }

  function pruneMapKeys(map, validSet) {
    for (const k of Array.from(map.keys())) {
      if (!validSet.has(k)) map.delete(k);
    }
  }

  function syncKeyedChildren(container, map, orderedKeys) {
    const keep = new Set(orderedKeys);
    for (const [k, el] of Array.from(map.entries())) {
      if (!keep.has(k)) {
        el.remove();
        map.delete(k);
      }
    }
    orderedKeys.forEach((k, idx) => {
      const el = map.get(k);
      if (container.children[idx] !== el) container.insertBefore(el, container.children[idx] || null);
    });
  }

  function groupModelsByKind(models) {
    const byKind = new Map();
    for (const m of models) {
      if (!byKind.has(m.kind)) byKind.set(m.kind, []);
      byKind.get(m.kind).push(m);
    }
    const ordered = [];
    for (const k of KIND_ORDER) {
      if (byKind.has(k)) {
        ordered.push({ kind: k, items: byKind.get(k) });
        byKind.delete(k);
      }
    }
    for (const [k, items] of byKind.entries()) ordered.push({ kind: k, items });
    return ordered;
  }

  async function copyString(text, btn) {
    if (!text || text === "—") return;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(text);
      } else {
        const ta = document.createElement("textarea");
        ta.value = text;
        ta.setAttribute("readonly", "");
        ta.style.cssText = "position:fixed;opacity:0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      if (btn) {
        // Two-CJK-char swap ("复制" -> "完成") preserves exact button width (zero layout shift).
        const orig = btn.dataset.origLabel || btn.textContent;
        btn.dataset.origLabel = orig;
        if (orig === "复制") {
          btn.textContent = "完成";
          clearTimeout(btn._copyTimer);
          btn._copyTimer = setTimeout(() => {
            btn.textContent = orig;
          }, 1200);
        }
      }
    } catch (_err) {
      // Clipboard may be unavailable in non-secure/headless contexts.
    }
  }

  /* ---------- Typed API client (all writes send Content-Type: application/json) ---------- */

  class ApiClientError extends Error {
    constructor(status, code, message, details) {
      super(message);
      this.name = "ApiClientError";
      this.status = status;
      this.code = code;
      this.details = details;
    }
  }

  async function apiFetch(method, path, payload) {
    const upper = method.toUpperCase();
    const isWrite = upper === "POST" || upper === "PUT" || upper === "PATCH" || upper === "DELETE";
    const opts = { method: upper, cache: "no-store", headers: { Accept: "application/json" } };
    if (isWrite) {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(payload === undefined ? {} : payload);
    }

    const resp = await fetch(path, opts);
    if (resp.status === 204) return null;

    const text = await resp.text();
    let data = null;
    if (text) {
      try {
        data = JSON.parse(text);
      } catch (_err) {
        data = null;
      }
    }
    if (!resp.ok) {
      const errObj = data && data.error ? data.error : null;
      throw new ApiClientError(
        resp.status,
        (errObj && errObj.code) || `http_${resp.status}`,
        (errObj && errObj.message) || `请求失败（HTTP ${resp.status}）`,
        errObj ? errObj.details : null
      );
    }
    return data;
  }

  /* ---------- Client UI state (non-business interaction state only) ---------- */

  const ui = {
    state: null,
    activeTab: "deploy",
    pendingScrollId: null,
    selectedPresetId: null,
    pendingSelectPresetId: null,
    pollInFlight: false,
    pollPending: false,
    pollTimer: null,
    accountNodes: new Map(),
    presetNodes: new Map(),
    machineNodes: new Map(),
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
    unmanagedBusy: new Set(),
    logs: new Map(),
    logPref: new Map(), // machineId -> "auto-open" | "user-open" | "user-closed"
    oauth: { flowId: null, url: null, reauthEmail: null, reauthMasked: null, loading: false, submitting: false },
    gateway: { revealedKey: null, busy: false, testingModel: null },
    editor: {
      open: false,
      presetId: null,
      name: "",
      idleMinutes: 30,
      machines: [],
      fit: null,
      checkTimer: null,
      checkSeq: 0,
      saving: false,
      error: null,
    },
  };

  /* ---------- Tab navigation & URL hash persistence ---------- */

  function parseRouteHash(hash) {
    const raw = String(hash || "").replace(/^#/, "");
    if (!raw) return { tab: "deploy", anchor: null };
    const m = /^tab=([a-z]+)(?:&|$)/.exec(raw);
    if (m) {
      if (TABS.includes(m[1])) return { tab: m[1], anchor: null };
      if (LEGACY_DEPLOY_TABS.has(m[1])) return { tab: "deploy", anchor: null };
    }
    if (TABS.includes(raw)) return { tab: raw, anchor: raw };
    if (raw === "overview") return { tab: "deploy", anchor: "deploy" };
    if (raw === "presets") return { tab: "deploy", anchor: "presets" };
    if (raw.startsWith("acct-")) return { tab: "accounts", anchor: raw };
    if (raw === "unmanaged" || raw.startsWith("m-")) return { tab: "deploy", anchor: raw };
    return { tab: "deploy", anchor: null };
  }

  function switchTab(tab, opts) {
    const o = opts || {};
    const next = TABS.includes(tab) ? tab : "deploy";
    ui.activeTab = next;

    for (const btn of document.querySelectorAll('.nav-item[data-tab]')) {
      const active = btn.dataset.tab === next;
      btn.classList.toggle("is-active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
    for (const view of document.querySelectorAll("section.view[data-view]")) {
      view.hidden = view.dataset.view !== next;
    }

    if (!o.skipHash) {
      const targetHash = `#tab=${next}`;
      if (location.hash !== targetHash) {
        history.replaceState(null, "", targetHash);
      }
    }

    if (o.scrollId) {
      const el = document.getElementById(o.scrollId);
      if (el) el.scrollIntoView({ block: "nearest" });
      else ui.pendingScrollId = o.scrollId;
    }
  }

  function navigateToAnchor(anchorHref) {
    const parsed = parseRouteHash(anchorHref);
    switchTab(parsed.tab, { scrollId: parsed.anchor });
  }

  /* ---------- Top-level render ---------- */

  function renderAll(state) {
    ui.state = state;
    document.getElementById("app").removeAttribute("aria-busy");

    const accountMap = new Map(state.accounts.map((a) => [a.email, a]));
    const gpuMap = new Map(state.catalog.gpus.map((g) => [g.id, g]));
    const modelMap = new Map(state.catalog.models.map((m) => [m.id, m]));

    renderNav(state);
    renderDeployPage(state, accountMap, gpuMap, modelMap);
    renderAccounts(state.accounts);
    renderGateway(state.gateway);
    renderCatalog(state.catalog);

    if (ui.pendingScrollId) {
      const el = document.getElementById(ui.pendingScrollId);
      if (el) {
        el.scrollIntoView({ block: "nearest" });
        ui.pendingScrollId = null;
      }
    }
  }

  /* ---------- Sidebar Navigation Badges (4 TABs) ---------- */

  function renderNav(state) {
    const gwUrl = state.gateway.lan_url || state.gateway.local_url || "—";
    slot(document, "nav-gateway-addr").textContent = gwUrl.replace(/^https?:\/\//, "");

    const runningCount = state.machines.filter((m) => m.phase === "running").length;
    const nonTermCount = state.machines.filter((m) => !TERMINAL_PHASES.has(m.phase)).length;
    const refusedCount = state.presets.filter((p) => p.fit && !p.fit.ok).length;
    const depBadge = slot(document, "nav-badge-deploy");
    if (state.todo.length > 0) {
      setTag(depBadge, `需处理 ${state.todo.length}`, "tag-warn num");
      setVis(depBadge, true);
    } else if (state.catalog.error) {
      setTag(depBadge, "目录出错", "tag-danger");
      setVis(depBadge, true);
    } else if (runningCount > 0) {
      setTag(depBadge, `${runningCount} 台`, "tag-ok num");
      setVis(depBadge, true);
    } else if (nonTermCount > 0) {
      setTag(depBadge, `${nonTermCount} 台`, "num");
      setVis(depBadge, true);
    } else if (refusedCount > 0) {
      setTag(depBadge, `放不下 ${refusedCount}`, "tag-danger num");
      setVis(depBadge, true);
    } else if (state.presets.length > 0) {
      setTag(depBadge, String(state.presets.length), "tag-muted num");
      setVis(depBadge, true);
    } else {
      setVis(depBadge, false);
    }

    const acBadge = slot(document, "nav-badge-accounts");
    const reauthCount = state.accounts.filter((a) => a.auth === "reauth_required").length;
    const lowCount = state.accounts.filter((a) => a.below_threshold).length;
    if (reauthCount > 0) {
      setTag(acBadge, `过期 ${reauthCount}`, "tag-danger num");
      setVis(acBadge, true);
    } else if (lowCount > 0) {
      setTag(acBadge, `低余额 ${lowCount}`, "tag-warn num");
      setVis(acBadge, true);
    } else if (state.accounts.length > 0) {
      setTag(acBadge, String(state.accounts.length), "tag-muted num");
      setVis(acBadge, true);
    } else {
      setVis(acBadge, false);
    }

    const routes = state.gateway.routes || [];
    const availRoutes = routes.filter(isRouteAvailable).length;
    const gwBadge = slot(document, "nav-badge-gateway");
    if (routes.length > 0) {
      setTag(gwBadge, `${availRoutes} / ${routes.length}`, "tag-muted num");
      setVis(gwBadge, true);
    } else {
      setVis(gwBadge, false);
    }

    const catBadge = slot(document, "nav-badge-catalog");
    if (state.catalog.error) {
      setTag(catBadge, "出错", "tag-danger");
      setVis(catBadge, true);
    } else {
      setTag(catBadge, String(state.catalog.models.length), "tag-muted num");
      setVis(catBadge, true);
    }
  }

  /* ---------- Deploy Page (unified presets + machines + live logs) ---------- */

  function renderDeployPage(state, accountMap, gpuMap, modelMap) {
    setVis(slot(document, "deploy-loading"), false);

    const noAccounts = state.accounts.length === 0;
    const pureEmpty = noAccounts && state.presets.length === 0 && state.machines.length === 0 && !ui.editor.open;
    const showOnboarding = !ui.editor.open && (noAccounts || (state.presets.length === 0 && state.machines.length === 0));

    setVis(slot(document, "deploy-summary"), !pureEmpty);
    if (!pureEmpty) renderDeploySummary(state);

    renderTodo(state.todo);

    setVis(slot(document, "onboarding-card"), showOnboarding);
    if (showOnboarding) renderOnboarding(state);

    setVis(slot(document, "presets-section"), !showOnboarding);
    renderPresets(state, accountMap, gpuMap, modelMap);

    const showMachinesSec = !showOnboarding || state.machines.length > 0;
    setVis(slot(document, "machines-section"), showMachinesSec);
    renderMachines(state.machines, accountMap, gpuMap);

    renderUnmanaged(state.unmanaged, accountMap);
  }

  function renderDeploySummary(state) {
    const runningCount = state.machines.filter((m) => m.phase === "running").length;
    slot(document, "sum-running").textContent = String(runningCount);

    const extraParts = [];
    for (const [phase, label] of [
      ["allocating", "申请中"],
      ["deploying", "部署中"],
      ["releasing", "释放中"],
      ["failed", "部署失败"],
      ["release_failed", "释放失败"],
    ]) {
      const n = state.machines.filter((m) => m.phase === phase).length;
      if (n > 0) extraParts.push(`${n} 台${label}`);
    }
    const extraEl = slot(document, "sum-running-extra");
    extraEl.textContent = extraParts.length ? `（${extraParts.join("、")}）` : "";
    setVis(extraEl, extraParts.length > 0);

    // Sum account-level burn rates only (never sum overlapping per-machine spends).
    const hasReauth = state.accounts.some((a) => a.auth === "reauth_required");
    const knownRates = state.accounts.filter((a) => a.auth !== "reauth_required" && a.rate_hourly != null);
    const rateEl = slot(document, "sum-rate");
    const totalRate = knownRates.reduce((acc, a) => acc + Number(a.rate_hourly), 0);
    if ((state.accounts.length > 0 && knownRates.length === 0) || (hasReauth && totalRate === 0)) {
      rateEl.textContent = "—";
      rateEl.title = hasReauth ? "存在授权过期账号，实际速率未知" : "";
    } else {
      rateEl.textContent = hasReauth ? `${totalRate.toFixed(2)}+` : totalRate.toFixed(2);
      rateEl.title = hasReauth ? "未计入授权过期账号的速率" : "";
    }

    const routes = state.gateway.routes || [];
    const availRoutes = routes.filter(isRouteAvailable).length;
    slot(document, "sum-routes").textContent = `${availRoutes} / ${routes.length}`;

    const todoEl = slot(document, "sum-todo");
    todoEl.textContent = String(state.todo.length);
    todoEl.classList.toggle("summary-warn", state.todo.length > 0);
  }

  function renderOnboarding(state) {
    const hasAccounts = state.accounts.length > 0;
    const hasPresets = state.presets.length > 0;
    const canCreatePreset = !state.catalog.error && hasAccounts && state.catalog.models.length > 0;

    const liAcct = slot(document, "step-add-account");
    const btnAcct = slot(document, "btn-step-account");
    liAcct.classList.toggle("is-done", hasAccounts);
    slot(document, "step-add-account-desc").textContent = hasAccounts
      ? `· 已添加 ${state.accounts.length} 个账号`
      : "· 至少一个开通付费套餐的 Google 账号";
    btnAcct.textContent = hasAccounts ? "查看账号" : "去添加";
    btnAcct.className = hasAccounts ? "btn btn-sm" : "btn btn-primary";

    const liPreset = slot(document, "step-create-preset");
    const btnPreset = slot(document, "btn-step-preset");
    liPreset.classList.toggle("is-done", hasPresets);
    btnPreset.disabled = !canCreatePreset;
    btnPreset.textContent = !hasAccounts
      ? "先添加账号"
      : state.catalog.error
      ? "目录出错"
      : "去建预设";
    btnPreset.className = hasAccounts && !hasPresets && canCreatePreset ? "btn btn-primary" : "btn";

    const btnDeploy = slot(document, "btn-step-deploy");
    btnDeploy.disabled = !hasPresets;
    btnDeploy.textContent = hasPresets ? "立即部署" : "先建预设";
    btnDeploy.className = hasPresets ? "btn btn-primary" : "btn";
  }

  function renderTodo(todos) {
    const box = slot(document, "todo-box");
    const list = slot(document, "todo-list");
    list.textContent = "";
    setVis(box, Boolean(todos && todos.length > 0));
    for (const item of todos || []) {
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
      list.appendChild(li);
    }
  }

  /* ---------- Machines (no per-machine burn rate; NB-1 frozen ended duration; auto-open logs) ---------- */

  function renderMachines(machines, accountMap, gpuMap) {
    setVis(slot(document, "machines-empty"), machines.length === 0);
    const listEl = slot(document, "machines-list");
    setVis(listEl, machines.length > 0);
    listEl.classList.toggle("is-single", machines.length === 1);

    const activeIds = new Set(machines.map((m) => m.id));
    pruneMapKeys(ui.machineActionErrors, activeIds);
    pruneMapKeys(ui.idleErrors, activeIds);
    pruneMapKeys(ui.logs, activeIds);
    pruneMapKeys(ui.logPref, activeIds);

    const keys = machines.map((m) => {
      let node = ui.machineNodes.get(m.id);
      if (!node) {
        node = cloneTemplate("tpl-machine");
        ui.machineNodes.set(m.id, node);
      }
      patchMachineNode(node, m, accountMap, gpuMap);
      return m.id;
    });
    syncKeyedChildren(listEl, ui.machineNodes, keys);
  }

  function syncMachineLogOpen(node, m) {
    const details = slot(node, "log-details");
    setVis(details, true);
    const pref = ui.logPref.get(m.id);
    if (pref === "user-closed") return;
    if (AUTO_OPEN_LOG_PHASES.has(m.phase) && !details.open) {
      ui.logPref.set(m.id, "auto-open");
      details.dataset.expectedOpen = "1";
      details.open = true;
    }
    // Never force-close an already open log drawer when transitioning into running/ended.
  }

  function patchMachineNode(node, m, accountMap, gpuMap) {
    node.id = `m-${m.id}`;
    node.dataset.machineId = m.id;
    const now = nowSec();
    patchMachineHeaderAndMeta(node, m, accountMap, gpuMap, now);
    patchMachineStatusBoxes(node, m, now);
    patchMachineRuntime(node, m, now);
    syncMachineLogOpen(node, m);
  }

  function patchMachineHeaderAndMeta(node, m, accountMap, gpuMap, now) {
    const gpuInfo = gpuMap.get(m.gpu);
    slot(node, "machine-title").textContent =
      `机器 ${m.index + 1} · ${m.gpu}${gpuInfo ? ` ${fmtNum(gpuInfo.vram_gib)} GB` : ""}`;

    const pMeta = enumMeta(MACHINE_PHASE_META, m.phase);
    setTag(slot(node, "phase-tag"), pMeta.text, pMeta.cls);

    const alertTag = slot(node, "alert-tag");
    setVis(alertTag, Boolean(m.alert));
    if (m.alert) {
      const aMeta = enumMeta(MACHINE_ALERT_META, m.alert.kind);
      setTag(alertTag, aMeta.text, aMeta.cls);
    }

    slot(node, "meta-base").textContent = `预设「${m.preset_name}」· ${maskedAccount(m.account, accountMap)}`;

    const elapsedEl = slot(node, "meta-elapsed");
    if (m.phase !== "allocating" && m.phase !== "alloc_failed" && m.started_at != null) {
      // NB-1: Freeze ended session duration at (data_at ?? now) - started_at across polls.
      const endTs = m.phase === "ended" ? (m.data_at ?? now) : now;
      const prefix = m.phase === "deploying" || m.phase === "failed" ? "已用 " : m.phase === "ended" ? "运行 " : "已运行 ";
      elapsedEl.textContent = ` · ${prefix}${fmtDuration(endTs - m.started_at)}`;
      setVis(elapsedEl, true);
    } else {
      setVis(elapsedEl, false);
    }

    const spendWrap = slot(node, "meta-spend-wrap");
    const spendEl = slot(node, "meta-spend");
    const incTag = slot(node, "spend-includes-others");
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
  }

  function patchMachineStatusBoxes(node, m, now) {
    const showAlloc = m.phase === "allocating" && Boolean(m.allocating);
    setVis(slot(node, "alloc-box"), showAlloc);
    if (showAlloc) {
      const retryStr =
        m.allocating.next_retry_at != null ? `，下次重试 ${fmtMmSs(m.allocating.next_retry_at - now)} 后` : "";
      slot(node, "alloc-text").textContent =
        `正在申请 ${m.gpu}：暂时没货，每 3 分钟自动重试。已重试 第 ${m.allocating.attempt} 次${retryStr}（最多重试 2 小时）。`;
    }

    setVis(slot(node, "alloc-failed-box"), m.phase === "alloc_failed");
    if (m.phase === "alloc_failed") {
      slot(node, "alloc-failed-text").textContent = `申请失败：${(m.failure && m.failure.message) || "未申请到可用 GPU"}`;
    }

    const showSteps = Boolean(m.steps && m.steps.length > 0 && (m.phase === "deploying" || m.phase === "failed"));
    setVis(slot(node, "steps-box"), showSteps);
    if (showSteps) {
      const ol = slot(node, "steps-list");
      ol.textContent = "";
      for (const st of m.steps) {
        const li = cloneTemplate("tpl-machine-step");
        const stepCls = st.state === "done" ? "done" : st.state === "current" ? "cur" : st.state === "failed" ? "failed" : "muted";
        const suffix = st.state === "done" ? " ✓" : st.state === "current" ? "…" : st.state === "failed" ? " ✗" : "";
        li.className = stepCls;
        slot(li, "step-label").textContent = `${st.label}${suffix}`;
        const progEl = slot(li, "step-progress");
        progEl.textContent = st.progress || "";
        setVis(progEl, Boolean(st.progress));
        ol.appendChild(li);
      }
    }

    const alertBox = slot(node, "machine-alert");
    const alertReauth = slot(node, "machine-alert-reauth");
    if (m.alert) {
      const aMeta = enumMeta(MACHINE_ALERT_META, m.alert.kind);
      alertBox.className = aMeta.danger ? "alert alert-danger" : "alert";
      const timeNote = m.alert.kind === "status_unknown" && m.data_at != null ? `（最后数据时间 ${fmtClock(m.data_at)}）` : "";
      slot(node, "machine-alert-text").textContent = `${m.alert.message}${timeNote}`;
      setVis(alertReauth, m.alert.kind === "status_unknown");
      setVis(alertBox, true);
    } else if (m.phase === "releasing") {
      alertBox.className = "alert";
      slot(node, "machine-alert-text").textContent = "正在停止并释放：断开转发 → 停止 Colab 会话。";
      setVis(alertReauth, false);
      setVis(alertBox, true);
    } else {
      setVis(alertBox, false);
    }

    setVis(slot(node, "failure-box"), m.phase === "failed");
    if (m.phase === "failed") {
      const f = m.failure;
      slot(node, "failure-text").textContent = `部署失败：${(f && f.message) || "部署未完成"}`;
      const policyEl = slot(node, "failure-policy");
      if (f && f.deterministic && f.auto_release_at != null) {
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
      setVis(policyEl, true);
    }

    setVis(slot(node, "release-error-box"), m.phase === "release_failed");
    if (m.phase === "release_failed") {
      slot(node, "release-error-text").textContent = `释放失败：${m.release_error || "停止 Colab 会话失败"}。机器可能仍在运行并计费。`;
    }

    setVis(slot(node, "ended-box"), m.phase === "ended");
    if (m.phase === "ended") {
      const reasonTxt = m.ended ? enumLabel(ENDED_REASON_LABELS, m.ended.reason) : "已结束";
      let spendTxt = "本次花费待下次余额刷新后冻结";
      if (m.spend != null) {
        spendTxt = m.spend.final
          ? `本次花费 ${m.spend.value.toFixed(2)} 计算单元（按余额差冻结）`
          : `本次花费 ${m.spend.value.toFixed(2)} 计算单元`;
        if (m.spend.includes_others) spendTxt += "（含同账号其他机器）";
      }
      slot(node, "ended-text").textContent = `会话已结束（${reasonTxt}）。${spendTxt}。`;
    }
  }

  function patchMachineRuntime(node, m, now) {
    const stale = Boolean(m.alert && (m.alert.kind === "status_unknown" || m.alert.kind === "task_lost"));
    const activeBody = m.phase !== "allocating" && m.phase !== "alloc_failed" && m.phase !== "ended";

    const instList = slot(node, "instances-list");
    const showInst =
      m.phase !== "allocating" && m.phase !== "alloc_failed" && Boolean(m.instances && m.instances.length > 0);
    setVis(instList, showInst);
    if (showInst) {
      instList.className = stale ? "mlist stale" : "mlist";
      instList.textContent = "";
      for (const inst of m.instances) {
        const li = cloneTemplate("tpl-machine-instance");
        slot(li, "inst-name").textContent = inst.name;
        slot(li, "inst-kind").textContent = `· ${enumLabel(MODEL_KIND_LABELS, inst.kind)}`;
        slot(li, "inst-served").textContent = inst.served_name;

        const hasBackend = typeof inst.compute_backend === "string" && inst.compute_backend.length > 0;
        const hasImagesDone = inst.images_done !== null && inst.images_done !== undefined;
        const backendEl = slot(li, "inst-backend");
        if (hasBackend) {
          if (inst.compute_backend === "cuda") {
            setTag(backendEl, "计算后端 cuda", "tag-muted");
          } else {
            setTag(backendEl, `计算后端 ${inst.compute_backend}（慢路径）`, "tag-warn");
          }
        }
        setVis(backendEl, hasBackend);
        const doneEl = slot(li, "inst-images-done");
        if (hasImagesDone) doneEl.textContent = `已出图 ${inst.images_done} 张`;
        setVis(doneEl, hasImagesDone);
        setVis(slot(li, "inst-meta"), hasBackend || hasImagesDone);

        const iMeta = enumMeta(INSTANCE_STATE_META, inst.state);
        const stTag = slot(li, "inst-state");
        setTag(stTag, inst.progress ? `${iMeta.text} ${inst.progress}` : iMeta.text, iMeta.cls);
        stTag.classList.add("inst-state");
        stTag.title = inst.error || "";
        instList.appendChild(li);
      }
    }

    const metersBox = slot(node, "meters-box");
    const showMeters = activeBody && m.resources != null;
    setVis(metersBox, showMeters);
    if (showMeters) {
      metersBox.className = stale ? "meters stale" : "meters";
      const r = m.resources;
      for (const [k, u, t] of [
        ["vram", r.vram_used_gib, r.vram_total_gib],
        ["ram", r.ram_used_gib, r.ram_total_gib],
        ["disk", r.disk_used_gib, r.disk_total_gib],
      ]) {
        applyMeter(slot(node, `${k}-bar`), slot(node, `${k}-fill`), slot(node, `meter-${k}`), u, t);
        slot(node, `${k}-text`).textContent = `${u.toFixed(1)} / ${fmtNum(t)} GB`;
      }
    }

    const idleBox = slot(node, "idle-box");
    const showIdle = m.idle != null && m.phase === "running" && !stale;
    setVis(idleBox, showIdle);
    if (showIdle) {
      const idleTxt = slot(node, "idle-text");
      if (m.idle.minutes === 0) {
        idleTxt.textContent = "空闲自动释放已关闭";
      } else if (m.idle.busy) {
        idleTxt.textContent = "正在处理请求，不算空闲";
      } else {
        const idleMin = m.idle.idle_seconds != null ? Math.floor(m.idle.idle_seconds / 60) : 0;
        const remSec =
          m.idle.release_at != null
            ? Math.max(0, m.idle.release_at - now)
            : Math.max(0, m.idle.minutes * 60 - (m.idle.idle_seconds || 0));
        idleTxt.textContent = `已空闲 ${idleMin} 分钟，${Math.ceil(remSec / 60)} 分钟后自动释放`;
      }
      const sel = qs(node, '[data-action="set-idle"]');
      const idleBusy = ui.idleBusy.has(m.id);
      sel.disabled = idleBusy;
      if (document.activeElement !== sel && !idleBusy) sel.value = String(m.idle.minutes);
      showError(slot(node, "idle-error"), ui.idleErrors.get(m.id));
    }

    const actionsEl = slot(node, "machine-actions");
    const btnStop = slot(node, "btn-stop");
    const btnReleasing = slot(node, "btn-releasing");
    const btnColab = slot(node, "btn-colab-web");
    const stopBusy = ui.machineStopBusy.has(m.id);

    if (m.phase === "ended" || m.phase === "alloc_failed") {
      setVis(actionsEl, false);
    } else if (m.phase === "releasing") {
      setVis(actionsEl, true);
      setVis(btnStop, false);
      setVis(btnReleasing, true);
      setVis(btnColab, false);
    } else {
      setVis(actionsEl, true);
      btnStop.textContent = m.phase === "release_failed" ? "重试释放" : m.phase === "allocating" ? "取消申请" : "停止并释放";
      btnStop.disabled = stopBusy;
      setVis(btnStop, true);
      setVis(btnReleasing, false);
      setVis(btnColab, m.phase === "release_failed");
    }
    showError(slot(node, "machine-action-error"), ui.machineActionErrors.get(m.id));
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

      const btn = qs(row, '[data-action="release-unmanaged"]');
      const busy = ui.unmanagedBusy.has(k);
      btn.disabled = busy;
      btn.textContent = busy ? "释放中…" : "释放";
      showError(slot(row, "um-error"), ui.unmanagedErrors.get(k));
      return k;
    });
    syncKeyedChildren(listEl, ui.unmanagedNodes, keys);
  }

  /* ---------- Presets (Template B split master-detail + editor) ---------- */

  function renderPresets(state, accountMap, gpuMap, modelMap) {
    const catErr = state.catalog.error;
    setVis(slot(document, "presets-catalog-alert"), Boolean(catErr));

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

    if (ui.pendingSelectPresetId && presets.some((p) => p.id === ui.pendingSelectPresetId)) {
      ui.selectedPresetId = ui.pendingSelectPresetId;
      ui.pendingSelectPresetId = null;
    }
    if (!presets.some((p) => p.id === ui.selectedPresetId)) {
      ui.selectedPresetId = presets.length > 0 ? presets[0].id : null;
    }

    const showSplit = presets.length > 0 || ui.editor.open;
    setVis(slot(document, "presets-empty"), !showSplit);
    const splitEl = slot(document, "presets-split");
    setVis(splitEl, showSplit);
    splitEl.classList.toggle("is-solo", presets.length === 0 && ui.editor.open);

    const listEl = slot(document, "presets-list");
    setVis(listEl, presets.length > 0);
    const keys = presets.map((preset) => {
      let node = ui.presetNodes.get(preset.id);
      if (!node) {
        node = cloneTemplate("tpl-preset-list-item");
        ui.presetNodes.set(preset.id, node);
      }
      patchPresetListItem(node, preset, accountMap);
      return preset.id;
    });
    syncKeyedChildren(listEl, ui.presetNodes, keys);

    const detailEl = slot(document, "preset-detail");
    const selectedPreset = presets.find((p) => p.id === ui.selectedPresetId) || null;
    const showDetail = !ui.editor.open && selectedPreset != null;
    setVis(detailEl, showDetail);
    if (showDetail) {
      renderPresetDetail(detailEl, selectedPreset, accountMap, gpuMap, modelMap);
    }
    setVis(slot(document, "preset-editor"), ui.editor.open);
  }

  function patchPresetListItem(node, preset, accountMap) {
    node.dataset.presetId = preset.id;
    const btn = qs(node, ".plist-btn");
    const isSel = ui.editor.open ? ui.editor.presetId === preset.id : ui.selectedPresetId === preset.id;
    btn.classList.toggle("is-sel", isSel);
    btn.setAttribute("aria-current", isSel ? "true" : "false");

    slot(node, "pl-name").textContent = preset.name;
    const badge = presetStatusBadge(preset);
    setTag(slot(node, "pl-status-tag"), badge.text, badge.cls);

    const accts = Array.from(new Set(preset.machines.map((m) => shortAccount(m.account, accountMap)))).join("、");
    const modelCount = preset.machines.reduce((acc, m) => acc + (m.models ? m.models.length : 0), 0);
    slot(node, "pl-sub").textContent = `${preset.machines.length} 台 · ${accts} · ${modelCount} 个模型`;
  }

  function renderPresetDetail(detailEl, preset, accountMap, gpuMap, modelMap) {
    detailEl.dataset.presetId = preset.id;
    const busy = ui.presetBusy.has(preset.id);

    slot(detailEl, "pd-name").textContent = preset.name;
    const badge = presetStatusBadge(preset);
    setTag(slot(detailEl, "pd-status-tag"), badge.text, badge.cls);

    const idleTxt = preset.idle_minutes === 0 ? "关闭空闲释放" : `空闲 ${preset.idle_minutes} 分钟释放`;
    slot(detailEl, "pd-meta").textContent = `${idleTxt} · 放置核算由后端按模型目录和显卡表给出`;

    const deployBtn = qs(detailEl, '[data-action="deploy-preset"]');
    const stopBtn = qs(detailEl, '[data-action="stop-preset"]');
    const editBtn = qs(detailEl, '[data-action="edit-preset"]');
    const delBtn = qs(detailEl, '[data-action="delete-preset"]');

    const showDeploy =
      preset.status === "undeployed" ||
      preset.status === "partial" ||
      Boolean(preset.deploy && preset.deploy.starts && preset.deploy.starts.length > 0);
    setVis(deployBtn, showDeploy);
    deployBtn.textContent = preset.status === "partial" ? "补起未运行" : "部署";
    deployBtn.disabled = busy || !preset.deploy.allowed;
    deployBtn.title = preset.deploy.reason || "";

    setVis(stopBtn, preset.status !== "undeployed");
    stopBtn.disabled = busy;

    editBtn.disabled = busy || !preset.edit.allowed;
    editBtn.title = preset.edit.reason || "";

    setVis(delBtn, preset.status === "undeployed");
    delBtn.disabled = busy;

    const reasons = preset.fit && !preset.fit.ok ? preset.fit.reasons || [] : [];
    showError(slot(detailEl, "pd-hint"), reasons.length ? `不能部署：${reasons.map((r) => r.message).join("；")}。` : "");
    showError(slot(detailEl, "pd-error"), ui.presetErrors.get(preset.id));

    const machinesWrap = slot(detailEl, "pd-machines");
    machinesWrap.textContent = "";
    const fitMachines = (preset.fit && preset.fit.machines) || [];

    preset.machines.forEach((pm, idx) => {
      const block = cloneTemplate("tpl-preset-detail-machine");
      const gpuInfo = gpuMap.get(pm.gpu);
      slot(block, "pdm-head").textContent =
        `机器 ${pm.index + 1} · ${pm.gpu}${gpuInfo ? ` ${fmtNum(gpuInfo.vram_gib)} GB` : ""} · ${shortAccount(pm.account, accountMap)}`;

      const mList = slot(block, "pdm-models");
      for (const mid of pm.models) {
        const li = cloneTemplate("tpl-preset-detail-model");
        const mInfo = modelMap.get(mid);
        slot(li, "pdmm-name").textContent = mInfo ? mInfo.name : mid;
        slot(li, "pdmm-need").textContent = mInfo ? `显存 ${fmtNum(mInfo.vram_gib)} · 磁盘 ${fmtNum(mInfo.disk_gib)} GB` : "";
        mList.appendChild(li);
      }

      const mf = fitMachines[idx];
      const verdictEl = slot(block, "pdm-verdict");
      if (mf) {
        applyMeter(slot(block, "pdm-vram-bar"), slot(block, "pdm-vram-fill"), slot(block, "pdm-vram-meter"), mf.vram.need, mf.vram.have);
        slot(block, "pdm-vram-text").textContent = `${fmtNum(mf.vram.need)} / ${fmtNum(mf.vram.have)} GB`;
        applyMeter(slot(block, "pdm-disk-bar"), slot(block, "pdm-disk-fill"), slot(block, "pdm-disk-meter"), mf.disk.need, mf.disk.have);
        slot(block, "pdm-disk-text").textContent = `${fmtNum(mf.disk.need)} / ${fmtNum(mf.disk.have)} GB`;
        setVis(slot(block, "pdm-disk-estimated"), Boolean(mf.disk.estimated));
        verdictEl.className = mf.ok ? "verdict verdict-ok" : "verdict verdict-no";
        verdictEl.textContent = mf.ok ? "✓ 放得下" : `✗ ${(mf.reasons || []).map((r) => r.message).join("；") || "检查未通过"}`;
        setVis(verdictEl, true);
      } else {
        setVis(slot(block, "pdm-meters"), false);
        setVis(verdictEl, false);
      }
      machinesWrap.appendChild(block);
    });
  }

  /* ---------- Accounts (Template B wide table + alerts + OAuth drawer) ---------- */

  function renderAccounts(accounts) {
    setVis(slot(document, "accounts-loading"), false);
    setVis(slot(document, "accounts-empty"), accounts.length === 0);
    setVis(slot(document, "accounts-table-wrap"), accounts.length > 0);
    setVis(slot(document, "accounts-note"), accounts.length > 0);
    pruneMapKeys(ui.accountErrors, new Set(accounts.map((a) => a.email)));

    const tbody = slot(document, "accounts-list");
    const keys = accounts.map((acct) => {
      let row = ui.accountNodes.get(acct.email);
      if (!row) {
        row = cloneTemplate("tpl-account-row");
        ui.accountNodes.set(acct.email, row);
      }
      patchAccountRow(row, acct);
      return acct.email;
    });
    syncKeyedChildren(tbody, ui.accountNodes, keys);
    renderAccountAlerts(accounts);
  }

  function patchAccountRow(row, acct) {
    row.id = accountAnchorId(acct.email);
    row.dataset.account = acct.email;
    const busy = ui.accountBusy.has(acct.email);

    slot(row, "email-masked").textContent = acct.email_masked;
    const authMeta = enumMeta(AUTH_META, acct.auth);
    setTag(slot(row, "auth-tag"), authMeta.text, authMeta.cls);

    const balEl = slot(row, "balance-text");
    const belowTag = slot(row, "below-threshold-tag");
    if (acct.balance == null) {
      balEl.textContent = "—";
      balEl.classList.add("muted");
      setVis(belowTag, false);
    } else {
      balEl.textContent = acct.balance.toFixed(2);
      balEl.classList.remove("muted");
      setVis(belowTag, Boolean(acct.below_threshold));
      if (acct.below_threshold) {
        setTag(belowTag, `低于 ${fmtNum(acct.threshold)}`, acct.action === "release" ? "tag-danger" : "tag-warn");
      }
    }

    const rateEl = slot(row, "rate-text");
    if (acct.auth === "reauth_required" || acct.rate_hourly == null) {
      rateEl.textContent = "—";
      rateEl.classList.add("muted");
    } else if (acct.rate_hourly > 0) {
      rateEl.textContent = `${acct.rate_hourly.toFixed(2)} / 时`;
      rateEl.classList.remove("muted");
    } else {
      rateEl.textContent = acct.machines_count > 0 ? "申请中" : "未运行";
      rateEl.classList.add("muted");
    }

    const hoursEl = slot(row, "hours-left-text");
    hoursEl.textContent = acct.hours_left != null ? `${acct.hours_left.toFixed(1)} 时` : "—";
    hoursEl.classList.toggle("muted", acct.hours_left == null);

    const thInput = slot(row, "threshold-input");
    const thSelect = slot(row, "threshold-action");
    thInput.disabled = busy;
    thSelect.disabled = busy;
    if (document.activeElement !== thInput && !busy) thInput.value = String(acct.threshold);
    if (document.activeElement !== thSelect && !busy) thSelect.value = acct.action;

    const gpusEl = slot(row, "gpus");
    gpusEl.textContent = "";
    if (!acct.gpus || acct.gpus.length === 0) {
      const span = document.createElement("span");
      span.className = "muted";
      span.textContent = "—";
      gpusEl.appendChild(span);
    } else {
      for (const g of acct.gpus) {
        const gNode = cloneTemplate("tpl-account-gpu");
        gNode.textContent = g.id;
        gNode.className = g.eligible ? "gpu" : "gpu is-no";
        gNode.title = g.eligible ? (g.vram_gib != null ? `${g.id} ${fmtNum(g.vram_gib)} GB` : g.id) : "此账号无资格";
        gpusEl.appendChild(gNode);
      }
    }

    slot(row, "machines-count").textContent = String(acct.machines_count);

    const reauthBtn = qs(row, '[data-action="reauth-account"]');
    const delBtn = qs(row, '[data-action="delete-account"]');
    setVis(reauthBtn, acct.auth === "reauth_required");
    reauthBtn.disabled = busy;
    delBtn.disabled = busy || !acct.deletable;
    delBtn.title = acct.delete_reason || "";
  }

  function renderAccountAlerts(accounts) {
    const wrap = slot(document, "accounts-alerts");
    wrap.textContent = "";
    let count = 0;

    for (const acct of accounts) {
      if (acct.auth === "reauth_required") {
        const p = cloneTemplate("tpl-account-alert");
        p.className = "alert alert-danger";
        slot(p, "aa-text").textContent =
          `${acct.email_masked} 授权已过期：读不到余额、可申请 GPU 和这个账号下的机器状态，机器可能仍在运行并计费。`;
        const btn = slot(p, "aa-reauth");
        btn.dataset.account = acct.email;
        btn.dataset.masked = acct.email_masked;
        btn.disabled = ui.accountBusy.has(acct.email);
        setVis(btn, true);
        wrap.appendChild(p);
        count += 1;
      } else if (acct.below_threshold && acct.balance != null) {
        const p = cloneTemplate("tpl-account-alert");
        p.className = "alert";
        const actText = acct.action === "release" ? "按设置自动释放这个账号的机器。" : "按设置只提醒，机器继续运行。";
        slot(p, "aa-text").textContent =
          `${acct.email_masked} 余额 ${acct.balance.toFixed(2)} 低于阈值 ${fmtNum(acct.threshold)}：${actText}`;
        setVis(slot(p, "aa-reauth"), false);
        wrap.appendChild(p);
        count += 1;
      }

      const err = ui.accountErrors.get(acct.email);
      if (err) {
        const p = document.createElement("p");
        p.className = "fail-line";
        p.setAttribute("role", "alert");
        p.textContent = `${acct.email_masked}：${err}`;
        wrap.appendChild(p);
        count += 1;
      }
    }
    setVis(wrap, count > 0);
  }

  /* ---------- Gateway & Catalog ---------- */

  function renderGateway(gw) {
    const lanEl = slot(document, "gw-lan-url");
    const lanBtn = qs(slot(document, "gw-lan-line"), '[data-action="copy-text"]');
    lanEl.textContent = gw.lan_url || "未检测到局域网地址";
    lanEl.classList.toggle("muted", !gw.lan_url);
    lanBtn.disabled = !gw.lan_url;
    slot(document, "gw-local-url").textContent = gw.local_url || "—";

    const toggleBtn = qs(document, '[data-action="toggle-gw-key"]');
    slot(document, "gw-key").textContent = ui.gateway.revealedKey || gw.key_masked || "—";
    toggleBtn.textContent = ui.gateway.revealedKey ? "隐藏" : "显示";
    toggleBtn.disabled = ui.gateway.busy;
    qs(document, '[data-action="copy-gw-key"]').disabled = ui.gateway.busy;
    qs(document, '[data-action="regen-gw-key"]').disabled = ui.gateway.busy;

    const buBody = slot(document, "gw-base-urls");
    buBody.textContent = "";
    for (const kind of KIND_ORDER) {
      const url = gw.base_urls && gw.base_urls[kind];
      if (!url) continue;
      const tr = cloneTemplate("tpl-base-url-row");
      slot(tr, "bu-label").textContent = enumLabel(BASE_URL_LABELS, kind);
      slot(tr, "bu-url").textContent = url;
      qs(tr, '[data-action="copy-base-url"]').dataset.copyValue = url;
      buBody.appendChild(tr);
    }

    const routes = gw.routes || [];
    setVis(slot(document, "gw-routes-empty"), routes.length === 0);
    setVis(slot(document, "gw-routes-wrap"), routes.length > 0);
    const rtBody = slot(document, "gw-routes");
    rtBody.textContent = "";
    for (const r of routes) {
      const tr = cloneTemplate("tpl-route-row");
      tr.dataset.servedName = r.served_name;
      slot(tr, "route-prefix").textContent = `${r.prefix}/*`;
      slot(tr, "route-model").textContent = r.served_name;
      const tgt = slot(tr, "route-target");
      tgt.textContent = r.machine_label || "—";
      tgt.classList.toggle("muted", !r.machine_label);

      const rMeta = enumMeta(ROUTE_STATE_META, r.state);
      const stTag = slot(tr, "route-state");
      setTag(stTag, rMeta.text, rMeta.cls);
      stTag.title = r.detail || "";

      const testBtn = qs(tr, '[data-action="test-route"]');
      const canTest = TESTABLE_ROUTE_KINDS.has(r.kind) && isRouteAvailable(r);
      setVis(testBtn, canTest);
      testBtn.disabled = !canTest || Boolean(ui.gateway.testingModel);
      rtBody.appendChild(tr);
    }
  }

  function renderCatalog(cat) {
    setVis(slot(document, "catalog-loading"), false);
    slot(document, "catalog-path").textContent = cat.path || "models.json";

    const errBox = slot(document, "catalog-error-box");
    setVis(errBox, Boolean(cat.error));
    if (cat.error) {
      const locParts = [];
      if (cat.error.line != null) locParts.push(`第 ${cat.error.line} 行`);
      if (cat.error.entry && !String(cat.error.message || "").includes(cat.error.entry)) {
        locParts.push(`条目 ${cat.error.entry}`);
      }
      const loc = locParts.length ? `${locParts.join("，")}，` : "";
      slot(document, "catalog-error-text").textContent =
        `models.json 读取失败：${loc}${cat.error.message}。改好后点「重新读取」。`;
    }

    const gpus = cat.gpus || [];
    setVis(slot(document, "catalog-gpus-card"), gpus.length > 0);
    if (gpus.length > 0) {
      slot(document, "catalog-concurrency").textContent = `单账号并发上限 ${cat.max_machines_per_account} 台`;
      const gBody = slot(document, "catalog-gpus");
      gBody.textContent = "";
      for (const g of gpus) {
        const tr = cloneTemplate("tpl-catalog-gpu-row");
        slot(tr, "cg-id").textContent = g.id;
        slot(tr, "cg-vram").textContent = `${fmtNum(g.vram_gib)} GB`;
        slot(tr, "cg-disk").textContent = `${fmtNum(g.disk_gib)} GB`;
        setVis(slot(tr, "cg-disk-estimated"), Boolean(g.disk_estimated));
        gBody.appendChild(tr);
      }
    }

    const models = cat.models || [];
    setVis(slot(document, "catalog-empty"), models.length === 0);
    setVis(slot(document, "catalog-table-wrap"), models.length > 0);
    const tbody = slot(document, "catalog-models");
    tbody.textContent = "";
    for (const { kind, items } of groupModelsByKind(models)) {
      const gRow = cloneTemplate("tpl-catalog-group");
      slot(gRow, "cg-group-title").textContent = `${enumLabel(MODEL_KIND_LABELS, kind)} · ${items[0].route_prefix}`;
      tbody.appendChild(gRow);

      for (const m of items) {
        const tr = cloneTemplate("tpl-catalog-model");
        slot(tr, "cm-name").textContent = m.name;
        const noteEl = slot(tr, "cm-note");
        noteEl.textContent = m.note ? `· ${m.note}` : "";
        setVis(noteEl, Boolean(m.note));
        slot(tr, "cm-engine").textContent = enumLabel(ENGINE_LABELS, m.engine);
        slot(tr, "cm-served").textContent = m.served_name;
        slot(tr, "cm-vram").textContent = `${fmtNum(m.vram_gib)} GB`;
        slot(tr, "cm-disk").textContent = `${fmtNum(m.disk_gib)} GB`;
        tbody.appendChild(tr);
      }
    }
  }

  /* ---------- Preset Editor (draft UI; fit strictly from POST /api/presets/check) ---------- */

  function makeDefaultEditorMachine() {
    const st = ui.state;
    const firstAcct = st && st.accounts[0];
    const account = firstAcct ? firstAcct.email : "";
    const elig = firstAcct && firstAcct.gpus && firstAcct.gpus.find((g) => g.eligible);
    const gpu = (elig && elig.id) || (st && st.catalog.gpus[0] && st.catalog.gpus[0].id) || "";
    const firstModel = st && st.catalog.models[0] ? st.catalog.models[0].id : null;
    return { account, gpu, models: firstModel ? [firstModel] : [] };
  }

  function rerenderDeploy() {
    if (!ui.state) return;
    renderDeployPage(
      ui.state,
      new Map(ui.state.accounts.map((a) => [a.email, a])),
      new Map(ui.state.catalog.gpus.map((g) => [g.id, g])),
      new Map(ui.state.catalog.models.map((m) => [m.id, m]))
    );
  }

  function openPresetEditor(preset) {
    if (!ui.state) return;
    clearTimeout(ui.editor.checkTimer);
    Object.assign(ui.editor, {
      open: true,
      saving: false,
      error: null,
      presetId: preset ? preset.id : null,
      name: preset ? preset.name : "",
      idleMinutes: preset ? preset.idle_minutes : 30,
      machines: preset
        ? preset.machines.map((m) => ({ account: m.account, gpu: m.gpu, models: [...m.models] }))
        : [makeDefaultEditorMachine()],
      fit: preset ? preset.fit || null : null,
    });
    if (preset) ui.selectedPresetId = preset.id;
    rerenderDeploy();
    renderEditor();
    scheduleEditorCheck(true);
  }

  function closePresetEditor() {
    clearTimeout(ui.editor.checkTimer);
    Object.assign(ui.editor, { open: false, presetId: null, fit: null, error: null });
    if (ui.state) rerenderDeploy();
    else setVis(slot(document, "preset-editor"), false);
  }

  function renderEditor() {
    const form = slot(document, "preset-editor");
    if (!ui.editor.open || !ui.state) {
      setVis(form, false);
      return;
    }
    setVis(form, true);
    slot(form, "editor-title").textContent = ui.editor.presetId ? "编辑预设" : "新建预设";
    const nameInput = slot(form, "editor-name");
    if (document.activeElement !== nameInput) nameInput.value = ui.editor.name;
    for (const r of form.querySelectorAll('input[name="editor-idle"]')) {
      r.checked = Number(r.value) === Number(ui.editor.idleMinutes);
    }

    const machinesWrap = slot(form, "editor-machines");
    machinesWrap.textContent = "";
    const accounts = ui.state.accounts || [];
    const accountMap = new Map(accounts.map((a) => [a.email, a]));
    const catalogGpus = ui.state.catalog.gpus || [];
    const catGpuMap = new Map(catalogGpus.map((g) => [g.id, g]));
    const groupedModels = groupModelsByKind(ui.state.catalog.models || []);

    ui.editor.machines.forEach((md, idx) => {
      const card = cloneTemplate("tpl-editor-machine");
      card.dataset.editorMachineIndex = String(idx);
      slot(card, "em-title").textContent = `机器 ${idx + 1}`;
      qs(card, '[data-action="remove-editor-machine"]').disabled = ui.editor.machines.length <= 1;

      const acctSel = slot(card, "em-account");
      const seenAccts = new Set();
      for (const a of accounts) {
        const opt = document.createElement("option");
        opt.value = a.email;
        opt.textContent = a.email_masked;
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

      const acct = accountMap.get(md.account);
      const acctGpuMap = new Map(((acct && acct.gpus) || []).map((g) => [g.id, g]));
      const gpusWrap = slot(card, "em-gpus");
      const gpuIds = catalogGpus.map((g) => g.id);
      if (md.gpu && !gpuIds.includes(md.gpu)) gpuIds.push(md.gpu);
      for (const gid of gpuIds) {
        const cg = catGpuMap.get(gid);
        const ag = acctGpuMap.get(gid);
        const ineligible = ag ? !ag.eligible : false;
        const choice = cloneTemplate("tpl-editor-gpu");
        const radio = slot(choice, "gpu-radio");
        radio.name = `editor-gpu-${idx}`;
        radio.value = gid;
        radio.checked = md.gpu === gid;
        radio.disabled = ineligible;
        if (ineligible) choice.classList.add("is-disabled");
        slot(choice, "gpu-text").textContent = ineligible
          ? `${gid} · 无资格`
          : `${gid}${cg ? ` · ${fmtNum(cg.vram_gib)} GB` : ""}`;
        gpusWrap.appendChild(choice);
      }

      const modelsWrap = slot(card, "em-models");
      const selected = new Set(md.models);
      for (const { kind, items } of groupedModels) {
        const grp = cloneTemplate("tpl-editor-model-group");
        const engSet = Array.from(new Set(items.map((x) => enumLabel(ENGINE_LABELS, x.engine)))).join(" / ");
        slot(grp, "group-title").textContent = `${enumLabel(MODEL_KIND_LABELS, kind)} · ${engSet} · 走 ${items[0].route_prefix}`;
        const grpItems = slot(grp, "group-items");
        for (const m of items) {
          const row = cloneTemplate("tpl-editor-model");
          const cb = slot(row, "model-check");
          cb.value = m.id;
          cb.checked = selected.has(m.id);
          slot(row, "model-name").textContent = m.name;
          const noteEl = slot(row, "model-note");
          noteEl.textContent = m.note ? `· ${m.note}` : "";
          setVis(noteEl, Boolean(m.note));
          slot(row, "model-need").textContent = `显存 ${fmtNum(m.vram_gib)} · 磁盘 ${fmtNum(m.disk_gib)} GB`;
          grpItems.appendChild(row);
        }
        modelsWrap.appendChild(grp);
      }

      machinesWrap.appendChild(card);
    });

    renderEditorFit();
  }

  function renderEditorFit() {
    const form = slot(document, "preset-editor");
    if (!ui.editor.open) return;

    const fit = ui.editor.fit;
    form.querySelectorAll(".machine-edit").forEach((card, idx) => {
      const mf = fit && fit.machines ? fit.machines[idx] : null;
      const verdictEl = slot(card, "em-verdict");
      if (!mf) {
        card.classList.remove("is-refused");
        applyMeter(slot(card, "em-vram-bar"), slot(card, "em-vram-fill"), slot(card, "em-vram-meter"), 0, null);
        applyMeter(slot(card, "em-disk-bar"), slot(card, "em-disk-fill"), slot(card, "em-disk-meter"), 0, null);
        slot(card, "em-vram-text").textContent = "—";
        slot(card, "em-disk-text").textContent = "—";
        setVis(slot(card, "em-disk-estimated"), false);
        setVis(verdictEl, false);
        return;
      }

      card.classList.toggle("is-refused", !mf.ok);
      applyMeter(slot(card, "em-vram-bar"), slot(card, "em-vram-fill"), slot(card, "em-vram-meter"), mf.vram.need, mf.vram.have);
      slot(card, "em-vram-text").textContent = `${fmtNum(mf.vram.need)} / ${fmtNum(mf.vram.have)} GB`;
      applyMeter(slot(card, "em-disk-bar"), slot(card, "em-disk-fill"), slot(card, "em-disk-meter"), mf.disk.need, mf.disk.have);
      slot(card, "em-disk-text").textContent = `${fmtNum(mf.disk.need)} / ${fmtNum(mf.disk.have)} GB`;
      setVis(slot(card, "em-disk-estimated"), Boolean(mf.disk.estimated));

      verdictEl.className = mf.ok ? "verdict verdict-ok" : "verdict verdict-no";
      verdictEl.textContent = mf.ok ? "✓ 放得下" : `✗ ${(mf.reasons || []).map((r) => r.message).join("；") || "检查未通过"}`;
      setVis(verdictEl, true);
    });

    showError(slot(form, "editor-error"), ui.editor.error);
    const incomplete = ui.editor.machines.some((m) => !m.account || !m.gpu || !m.models || m.models.length === 0);
    qs(form, '[data-action="save-preset"]').disabled = ui.editor.saving;
    qs(form, '[data-action="save-deploy-preset"]').disabled = ui.editor.saving || incomplete || !fit || !fit.ok;

    const hintMsg = incomplete
      ? "请为每台机器选择账号、GPU 和至少一个模型"
      : fit && !fit.ok && fit.reasons && fit.reasons.length
      ? `不能部署：${fit.reasons.map((r) => r.message).join("；")}`
      : "";
    showError(slot(form, "editor-fit-hint"), hintMsg);
  }

  function buildEditorDraft(forCheck) {
    const trimmed = ui.editor.name.trim();
    return {
      name: trimmed || (forCheck ? "_" : ""),
      idle_minutes: Number(ui.editor.idleMinutes),
      machines: ui.editor.machines.map((m) => ({ account: m.account, gpu: m.gpu, models: [...m.models] })),
    };
  }

  function scheduleEditorCheck(immediate) {
    clearTimeout(ui.editor.checkTimer);
    if (!ui.editor.open) return;
    if (ui.editor.machines.some((m) => !m.account || !m.gpu || !m.models || m.models.length === 0)) {
      ui.editor.fit = null;
      renderEditorFit();
      return;
    }
    const run = async () => {
      const seq = ++ui.editor.checkSeq;
      try {
        const fit = await apiFetch("POST", "/api/presets/check", buildEditorDraft(true));
        if (seq !== ui.editor.checkSeq || !ui.editor.open) return;
        ui.editor.fit = fit;
        ui.editor.error = null;
        renderEditorFit();
      } catch (err) {
        if (seq !== ui.editor.checkSeq || !ui.editor.open) return;
        ui.editor.error = err.message;
        renderEditorFit();
      }
    };
    if (immediate) run();
    else ui.editor.checkTimer = setTimeout(run, CHECK_DEBOUNCE_MS);
  }

  async function submitPresetEditor(andDeploy) {
    if (ui.editor.saving) return;
    const draft = buildEditorDraft(false);
    if (!draft.name) {
      ui.editor.error = "请填写预设名称（1–40 个字符）";
      renderEditorFit();
      slot(document, "editor-name").focus();
      return;
    }
    if (draft.machines.some((m) => !m.account || !m.gpu || m.models.length === 0)) {
      ui.editor.error = "请为每台机器选择账号、GPU 和至少一个模型";
      renderEditorFit();
      return;
    }

    ui.editor.saving = true;
    ui.editor.error = null;
    renderEditorFit();
    try {
      let presetId = ui.editor.presetId;
      if (presetId) {
        await apiFetch("PUT", `/api/presets/${encodeURIComponent(presetId)}`, draft);
      } else {
        const created = await apiFetch("POST", "/api/presets", draft);
        presetId = created.id;
        ui.editor.presetId = presetId;
      }
      ui.pendingSelectPresetId = presetId;
      if (andDeploy) {
        await apiFetch("POST", `/api/presets/${encodeURIComponent(presetId)}/deploy`, {});
      }
      ui.editor.saving = false;
      clearTimeout(ui.editor.checkTimer);
      Object.assign(ui.editor, { open: false, presetId: null, fit: null, error: null });
      await pollState(true);
    } catch (err) {
      ui.editor.saving = false;
      if (err instanceof ApiClientError && err.code === "deploy_refused" && err.details) {
        ui.editor.fit = err.details;
      }
      ui.editor.error = err.message;
      renderEditorFit();
      await pollState(true);
    }
  }

  /* ---------- OAuth Add / Reauth ---------- */

  function renderOAuthState() {
    const details = slot(document, "oauth-details");
    const note = slot(details, "oauth-reauth-note");
    const submitBtn = qs(details, '[data-action="oauth-submit"]');
    const openBtn = qs(details, '[data-action="oauth-open"]');
    const copyBtn = qs(details, '[data-action="oauth-copy"]');
    const refreshBtn = qs(details, '[data-action="oauth-refresh"]');

    if (ui.oauth.reauthEmail) {
      note.textContent = `正在为 ${ui.oauth.reauthMasked || ui.oauth.reauthEmail} 重新授权`;
      setVis(note, true);
      submitBtn.textContent = "确认重新授权";
    } else {
      setVis(note, false);
      submitBtn.textContent = "确认添加";
    }

    slot(details, "oauth-url").textContent = ui.oauth.loading
      ? "正在获取授权网址…"
      : ui.oauth.url || "未获取授权网址";
    openBtn.disabled = ui.oauth.loading || !ui.oauth.url;
    copyBtn.disabled = ui.oauth.loading || !ui.oauth.url;
    setVis(refreshBtn, !ui.oauth.loading);
    submitBtn.disabled = ui.oauth.submitting || ui.oauth.loading || !ui.oauth.flowId;
  }

  async function startOAuthFlow(reauthEmail, reauthMasked) {
    const details = slot(document, "oauth-details");
    showError(slot(details, "oauth-error"), "");
    Object.assign(ui.oauth, {
      reauthEmail: reauthEmail || null,
      reauthMasked: reauthMasked || null,
      flowId: null,
      url: null,
      loading: true,
    });
    renderOAuthState();
    try {
      const payload = ui.oauth.reauthEmail ? { reauth_email: ui.oauth.reauthEmail } : {};
      const res = await apiFetch("POST", "/api/oauth", payload);
      ui.oauth.flowId = res.flow_id;
      ui.oauth.url = res.url;
    } catch (err) {
      showError(slot(details, "oauth-error"), err.message);
    } finally {
      ui.oauth.loading = false;
      renderOAuthState();
    }
  }

  function resetOAuthDrawer() {
    const details = slot(document, "oauth-details");
    Object.assign(ui.oauth, { flowId: null, url: null, reauthEmail: null, reauthMasked: null, loading: false, submitting: false });
    slot(details, "oauth-code").value = "";
    showError(slot(details, "oauth-error"), "");
    details.open = false;
    renderOAuthState();
  }

  async function submitOAuthCode() {
    if (ui.oauth.submitting || !ui.oauth.flowId) return;
    const details = slot(document, "oauth-details");
    const codeInput = slot(details, "oauth-code");
    const code = codeInput.value.trim();
    if (!code) {
      showError(slot(details, "oauth-error"), "请先粘贴授权码");
      codeInput.focus();
      return;
    }
    showError(slot(details, "oauth-error"), "");
    ui.oauth.submitting = true;
    renderOAuthState();
    try {
      await apiFetch("POST", "/api/accounts", { flow_id: ui.oauth.flowId, code });
      resetOAuthDrawer();
      await pollState(true);
    } catch (err) {
      showError(slot(details, "oauth-error"), err.message);
      if (err instanceof ApiClientError && err.code === "auth_flow_expired") {
        ui.oauth.flowId = null;
        ui.oauth.url = null;
      }
    } finally {
      ui.oauth.submitting = false;
      renderOAuthState();
    }
  }

  /* ---------- Polling (2s /api/state + on-demand open machine logs) ---------- */

  async function pollMachineLog(machineId) {
    const node = ui.machineNodes.get(machineId);
    const details = node && slot(node, "log-details");
    if (!details || !details.open) return;

    let ls = ui.logs.get(machineId);
    if (!ls) {
      ls = { next: 0, inFlight: false, seenSeq: new Set() };
      ui.logs.set(machineId, ls);
    }
    if (ls.inFlight) return;
    ls.inFlight = true;
    try {
      const data = await apiFetch("GET", `/api/machines/${encodeURIComponent(machineId)}/log?after=${ls.next}`);
      if (!data) return;
      showError(slot(node, "log-error"), "");
      if (data.truncated) setVis(slot(node, "log-truncated"), true);
      const frag = document.createDocumentFragment();
      for (const line of data.lines || []) {
        if (ls.seenSeq.has(line.seq)) continue;
        ls.seenSeq.add(line.seq);
        const span = cloneTemplate("tpl-log-line");
        slot(span, "log-time").textContent = line.time;
        slot(span, "log-src").textContent = formatLogSrc(line.src, line.tag);
        slot(span, "log-text").textContent = line.text;
        frag.appendChild(span);
      }
      if (frag.childNodes.length > 0) slot(node, "log-pre").appendChild(frag);
      if (typeof data.next === "number" && data.next > ls.next) ls.next = data.next;
    } catch (err) {
      showError(slot(node, "log-error"), err.message);
    } finally {
      ls.inFlight = false;
    }
  }

  async function pollOpenLogs() {
    const tasks = [];
    for (const [mid, node] of ui.machineNodes.entries()) {
      const details = slot(node, "log-details");
      if (details && details.open) tasks.push(pollMachineLog(mid));
    }
    if (tasks.length > 0) await Promise.allSettled(tasks);
  }

  async function pollState(force) {
    if (ui.pollInFlight) {
      if (force) ui.pollPending = true;
      return;
    }
    ui.pollInFlight = true;
    ui.pollPending = false;
    const connErr = slot(document, "conn-error");
    try {
      const data = await apiFetch("GET", "/api/state");
      setVis(connErr, false);
      renderAll(data);
      await pollOpenLogs();
    } catch (err) {
      showError(connErr, `无法连接本机管理器：${err.message}`);
    } finally {
      ui.pollInFlight = false;
      if (ui.pollPending) {
        ui.pollPending = false;
        await pollState(false);
      }
    }
  }

  /* ---------- Action handlers (no optimistic state; await server truth) ---------- */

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

  function handleAccountDelete(acctRow) {
    runAccountMutation(acctRow, (email) => apiFetch("DELETE", `/api/accounts/${encodeURIComponent(email)}`, {}));
  }

  async function handlePresetAction(pid, action) {
    if (!pid || ui.presetBusy.has(pid)) return;
    ui.presetErrors.delete(pid);
    ui.presetBusy.add(pid);
    if (ui.state) renderAll(ui.state);
    try {
      const enc = encodeURIComponent(pid);
      if (action === "deploy-preset") await apiFetch("POST", `/api/presets/${enc}/deploy`, {});
      else if (action === "stop-preset") await apiFetch("POST", `/api/presets/${enc}/stop`, {});
      else if (action === "delete-preset") await apiFetch("DELETE", `/api/presets/${enc}`, {});
      ui.presetBusy.delete(pid);
      await pollState(true);
    } catch (err) {
      ui.presetBusy.delete(pid);
      ui.presetErrors.set(pid, err.message);
      if (ui.state) renderAll(ui.state);
    }
  }

  async function handleMachineStop(machineNode) {
    const mid = machineNode.dataset.machineId;
    if (!mid || ui.machineStopBusy.has(mid)) return;
    ui.machineActionErrors.delete(mid);
    ui.machineStopBusy.add(mid);
    if (ui.state) renderAll(ui.state);
    try {
      await apiFetch("POST", `/api/machines/${encodeURIComponent(mid)}/stop`, {});
      ui.machineStopBusy.delete(mid);
      await pollState(true);
    } catch (err) {
      ui.machineStopBusy.delete(mid);
      ui.machineActionErrors.set(mid, err.message);
      if (ui.state) renderAll(ui.state);
    }
  }

  async function handleMachineIdleChange(machineNode, sel) {
    const mid = machineNode.dataset.machineId;
    if (!mid || ui.idleBusy.has(mid)) return;
    const minutes = Number(sel.value);
    ui.idleErrors.delete(mid);
    ui.idleBusy.add(mid);
    sel.disabled = true;
    try {
      await apiFetch("PUT", `/api/machines/${encodeURIComponent(mid)}/idle`, { idle_minutes: minutes });
      ui.idleBusy.delete(mid);
      await pollState(true);
    } catch (err) {
      ui.idleBusy.delete(mid);
      ui.idleErrors.set(mid, err.message);
      const m = ui.state && ui.state.machines.find((x) => x.id === mid);
      if (m && m.idle) sel.value = String(m.idle.minutes);
      sel.disabled = false;
      showError(slot(machineNode, "idle-error"), err.message);
    }
  }

  async function handleUnmanagedRelease(row) {
    const account = row.dataset.account;
    const endpoint = row.dataset.endpoint;
    if (!account || !endpoint) return;
    const key = `${account}\0${endpoint}`;
    if (ui.unmanagedBusy.has(key)) return;

    const rerender = () => {
      if (ui.state) renderUnmanaged(ui.state.unmanaged, new Map(ui.state.accounts.map((a) => [a.email, a])));
    };
    ui.unmanagedErrors.delete(key);
    ui.unmanagedBusy.add(key);
    rerender();
    try {
      await apiFetch("POST", "/api/unmanaged/release", { account, endpoint });
      ui.unmanagedBusy.delete(key);
      ui.unmanagedErrors.delete(key);
      await pollState(true);
    } catch (err) {
      ui.unmanagedBusy.delete(key);
      ui.unmanagedErrors.set(key, err.message);
      rerender();
    }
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
        resEl.textContent =
          `测试 ${servedName}：${res.reply} · 首字 ${Number(res.ttft_s).toFixed(2)} s · 速度 ${Math.round(Number(res.tok_per_s))} tok/s`;
        setVis(resEl, true);
      } else if (res && res.kind === "image") {
        resEl.textContent =
          `测试 ${servedName}：出图正常 · ${res.width}×${res.height} · ${Number(res.elapsed_s).toFixed(2)} s`;
        setVis(resEl, true);
      } else {
        showError(errEl, `测试 ${servedName} 返回未知结果类型：${res ? String(res.kind) : "空响应"}（期望 llm 或 image）`);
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

  function currentDetailPresetId() {
    const detailEl = slot(document, "preset-detail");
    return (detailEl && detailEl.dataset.presetId) || ui.selectedPresetId;
  }

  const CLICK_ACTIONS = {
    "select-tab": (btn) => switchTab(btn.dataset.tab),
    "goto-tab": (btn) => switchTab(btn.dataset.targetTab),
    "todo-jump": (btn, ev) => {
      ev.preventDefault();
      navigateToAnchor(btn.getAttribute("href"));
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
      switchTab("deploy");
      openPresetEditor(null);
    },
    "focus-presets": () => {
      switchTab("deploy", { scrollId: "presets" });
    },
    "select-preset": (btn) => {
      const li = btn.closest(".plist-item");
      if (!li) return;
      ui.pendingSelectPresetId = null;
      ui.selectedPresetId = li.dataset.presetId;
      if (ui.editor.open) closePresetEditor();
      else rerenderDeploy();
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
    "reauth-alert-account": (btn) => {
      if (btn.dataset.account) openReauth(btn.dataset.account, btn.dataset.masked || btn.dataset.account);
    },
    "reauth-machine-account": (btn) => {
      const n = btn.closest(".machine");
      const m = n && ui.state && ui.state.machines.find((x) => x.id === n.dataset.machineId);
      if (!m) return;
      const acct = ui.state.accounts.find((a) => a.email === m.account);
      openReauth(m.account, acct ? acct.email_masked : m.account);
    },
    "delete-account": (btn) => btn.closest(".acct") && handleAccountDelete(btn.closest(".acct")),
    "new-preset": () => openPresetEditor(null),
    "edit-preset": () => {
      const pid = currentDetailPresetId();
      const p = pid && ui.state && ui.state.presets.find((x) => x.id === pid);
      if (p) openPresetEditor(p);
    },
    "deploy-preset": () => handlePresetAction(currentDetailPresetId(), "deploy-preset"),
    "stop-preset": () => handlePresetAction(currentDetailPresetId(), "stop-preset"),
    "delete-preset": () => handlePresetAction(currentDetailPresetId(), "delete-preset"),
    "add-editor-machine": () => {
      ui.editor.machines.push(makeDefaultEditorMachine());
      renderEditor();
      scheduleEditorCheck(false);
    },
    "remove-editor-machine": (btn) => {
      const card = btn.closest(".machine-edit");
      if (!card || ui.editor.machines.length <= 1) return;
      ui.editor.machines.splice(Number(card.dataset.editorMachineIndex), 1);
      renderEditor();
      scheduleEditorCheck(false);
    },
    "save-preset": () => submitPresetEditor(false),
    "save-deploy-preset": () => submitPresetEditor(true),
    "cancel-editor": () => closePresetEditor(),
    "stop-machine": (btn) => btn.closest(".machine") && handleMachineStop(btn.closest(".machine")),
    "release-unmanaged": (btn) => btn.closest(".unmanaged-row") && handleUnmanagedRelease(btn.closest(".unmanaged-row")),
    "copy-text": (btn) => {
      const target = slot(document, btn.dataset.copyTarget);
      if (target) copyString(target.textContent, btn);
    },
    "copy-base-url": (btn) => copyString(btn.dataset.copyValue, btn),
    "toggle-gw-key": (btn) => handleGatewayKeyAction("toggle-gw-key", btn),
    "copy-gw-key": (btn) => handleGatewayKeyAction("copy-gw-key", btn),
    "regen-gw-key": (btn) => handleGatewayKeyAction("regen-gw-key", btn),
    "test-route": (btn) => btn.closest("tr") && handleGatewayTest(btn.closest("tr").dataset.servedName),
    "reload-catalog": (btn) => handleReloadCatalog(btn),
  };

  function bindEvents() {
    const appEl = document.getElementById("app");
    const oauthDetails = slot(document, "oauth-details");

    window.addEventListener("hashchange", () => {
      const parsed = parseRouteHash(location.hash);
      switchTab(parsed.tab, { skipHash: location.hash === `#tab=${parsed.tab}`, scrollId: parsed.anchor });
    });

    oauthDetails.addEventListener("toggle", () => {
      if (oauthDetails.open && !ui.oauth.flowId && !ui.oauth.loading) {
        startOAuthFlow(ui.oauth.reauthEmail, ui.oauth.reauthMasked);
      } else if (!oauthDetails.open) {
        ui.oauth.reauthEmail = null;
        ui.oauth.reauthMasked = null;
      }
    });

    appEl.addEventListener(
      "toggle",
      (ev) => {
        const t = ev.target;
        if (!t || !t.matches || !t.matches('details[data-slot="log-details"]')) return;
        const mNode = t.closest(".machine");
        if (!mNode) return;
        const mid = mNode.dataset.machineId;
        const expected = t.dataset.expectedOpen === "1";
        delete t.dataset.expectedOpen;
        if (t.open && expected) {
          pollMachineLog(mid);
          return;
        }
        ui.logPref.set(mid, t.open ? "user-open" : "user-closed");
        if (t.open) pollMachineLog(mid);
      },
      true
    );

    appEl.addEventListener("click", (ev) => {
      const el = ev.target.closest("[data-action]");
      if (!el || el.disabled) return;
      const fn = CLICK_ACTIONS[el.dataset.action];
      if (fn) fn(el, ev);
    });

    appEl.addEventListener("change", (ev) => {
      const target = ev.target;
      if (!target) return;
      if (target.matches('[data-slot="threshold-input"], [data-slot="threshold-action"]')) {
        const acctRow = target.closest(".acct");
        if (acctRow) handleAccountThresholdSave(acctRow);
        return;
      }
      if (target.matches('[data-action="set-idle"]')) {
        const mNode = target.closest(".machine");
        if (mNode) handleMachineIdleChange(mNode, target);
        return;
      }
      if (!ui.editor.open || !target.closest("#preset-editor")) return;
      if (target.matches('input[name="editor-idle"]')) {
        ui.editor.idleMinutes = Number(target.value);
        scheduleEditorCheck(false);
        return;
      }
      const mCard = target.closest(".machine-edit");
      const md = mCard && ui.editor.machines[Number(mCard.dataset.editorMachineIndex)];
      if (!md) return;
      if (target.matches('[data-slot="em-account"]')) {
        md.account = target.value;
        renderEditor();
        scheduleEditorCheck(false);
      } else if (target.matches('[data-slot="gpu-radio"]')) {
        md.gpu = target.value;
        scheduleEditorCheck(false);
      } else if (target.matches('[data-slot="model-check"]')) {
        const set = new Set(md.models);
        if (target.checked) set.add(target.value);
        else set.delete(target.value);
        md.models = Array.from(set);
        scheduleEditorCheck(false);
      }
    });

    appEl.addEventListener("input", (ev) => {
      const target = ev.target;
      if (target && target.matches('[data-slot="editor-name"]')) {
        ui.editor.name = target.value;
        if (ui.editor.error && ui.editor.name.trim()) {
          ui.editor.error = null;
          renderEditorFit();
        }
      }
    });

    slot(document, "preset-editor").addEventListener("submit", (ev) => ev.preventDefault());
  }

  /* ---------- Bootstrap ---------- */

  function init() {
    const initial = parseRouteHash(location.hash);
    ui.pendingScrollId = initial.anchor;
    switchTab(initial.tab, { skipHash: !location.hash || location.hash === `#tab=${initial.tab}` });
    bindEvents();
    pollState(true);
    ui.pollTimer = setInterval(() => pollState(false), POLL_MS);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
