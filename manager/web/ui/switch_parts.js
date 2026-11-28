/* Colab GPU Manager — 更换模型 dialog pieces (pure UI; classic script, namespace window.ColabUI.switchParts).
 * UI standard: design/ui-v6-a-switch-modal.html. From the MachineView being switched, the switch check's answer and the
 * catalog models checked in the dialog it builds the machine's hardware line, its current-model list, the count of jobs
 * a switch interrupts, and the 更换影响 list. Decides nothing: whether the machine may switch, the figure it is fitted on
 * and whether the new set fits come from the manager (MachineView.switch, the check's FitView); the 更换影响 lines state
 * what a switch does as the manager does it (every current instance stops, the VM and its billing stay, a failed switch
 * keeps the machine).
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;

  // when a switched machine may be released for idleness (the manager's rule, stated in the dialog)
  const IDLE_AFTER_SWITCH = "新模型全部就绪前不自动释放；就绪后由机器上的代理按所选时间空闲释放（关闭管理器也生效）";

  /** Jobs running or queued on the instances; an instance without counts (vLLM) adds none. */
  function interruptedJobs(instances) {
    return instances.reduce((n, i) => n + (i.running || 0) + (i.pending || 0), 0);
  }

  /** The machine's GPU and, once the switch check answered, the figure it fitted on (its MachineFitView's `have`). */
  function hardwareLine(m, fit, fmtNum) {
    const figure = [];
    if (fit && fit.vram.have != null) figure.push(`显存 ${fmtNum(fit.vram.have)} GB`);
    if (fit && fit.disk.have != null) figure.push(`磁盘可用 ${fmtNum(fit.disk.have)} GB${fit.disk.estimated ? "（估算）" : ""}`);
    if (figure.length) figure.push("按这台机器的实测值核算");
    return [m.gpu, m.takeover ? m.takeover.gpu_name : null, ...figure].filter(Boolean).join(" · ");
  }

  /** A gateway route ({prefix, served_name, kind}): the model name under /v1, the path under /image and /video. */
  function routeNodes(route) {
    if (route.kind === "llm") return [h("code", { text: route.prefix }), " 模型名 ", h("code", { text: route.served_name })];
    return [h("code", { text: `${route.prefix}/${route.served_name}` })];
  }

  // sep: a text, or a function making a new separator node for each gap (a node can stand in one place only)
  function joined(parts, sep) {
    return parts.flatMap((p, i) => (i === 0 ? [p] : [typeof sep === "function" ? sep() : sep, p]));
  }

  const metaSep = () => h("span", { class: "summary-sep", "aria-hidden": "true", text: "|" });

  /**
   * The current-model list's items. d: {routeOf(inst) → RouteView | null, kindLabel(kind), stateMeta(state) → {text, cls},
   * mediaDone(inst) → text}.
   */
  function currentItems(instances, d) {
    return instances.map((inst) => {
      const meta = [];
      if (inst.running != null || inst.pending != null) {
        meta.push(h("span", { class: "num", text: `执行中 ${inst.running || 0} · 排队 ${inst.pending || 0}` }));
      } else if (inst.kind === "llm") {
        meta.push(h("span", { text: "对话请求由网关转发，无排队计数" }));
      }
      if (inst.images_done != null) meta.push(h("span", { class: "num", text: d.mediaDone(inst) }));
      const route = d.routeOf(inst);
      if (route) meta.push(h("span", null, "路由 ", routeNodes(route)));
      const st = d.stateMeta(inst.state);
      return h(
        "li",
        { class: "cur-item" },
        h(
          "span",
          { class: "cur-main" },
          h("span", { class: "cur-name" }, inst.name, " ", h("span", { class: "muted", text: d.kindLabel(inst.kind) }), " ", h("code", { text: inst.served_name })),
          meta.length ? h("span", { class: "cur-meta" }, joined(meta, metaSep)) : null
        ),
        h("span", { class: "cur-side" }, h("span", { class: `tag ${st.cls}`, text: st.text }))
      );
    });
  }

  const item = (cls, key, ...body) => h("li", null, h("span", { class: `tag ${cls}`, text: key }), h("span", null, body));
  const modelRef = (name, served) => [name, " ", h("code", { text: served })];

  function stopEffect(inst) {
    if (inst.kind === "llm") return "正在处理的对话请求会中断";
    if (inst.running || inst.pending) {
      return h("span", { class: "impact-loss", text: `执行中 ${inst.running || 0} 个、排队 ${inst.pending || 0} 个任务将中断并丢失` });
    }
    return "当前没有任务";
  }

  /**
   * The 更换影响 list. p: {instances: the machine's InstanceView list, selected: the checked CatalogModelView list,
   * routeOf(inst) → its RouteView | null, presetName: the preset the machine belongs to, or null}.
   */
  function impactItems(p) {
    const rows = [];
    for (const inst of p.instances) rows.push(item("tag-danger", "停止", modelRef(inst.name, inst.served_name), " · ", stopEffect(inst)));
    for (const cm of p.selected) rows.push(item("tag-info", "部署", modelRef(cm.name, cm.served_name), " · 部署完成后可用"));
    rows.push(h("li", { class: "impact-sep-li", "aria-hidden": "true" }, h("hr", { class: "impact-sep" })));

    const gateway = [];
    const oldRoutes = p.instances.map(p.routeOf).filter(Boolean);
    if (oldRoutes.length) gateway.push([joined(oldRoutes.map(routeNodes), "、"), " 立即停止转发，调用方收到 503"]);
    const newRoutes = p.selected.map((cm) => ({ prefix: cm.route_prefix, served_name: cm.served_name, kind: cm.kind }));
    gateway.push([joined(newRoutes.map(routeNodes), "、"), " 在新模型就绪后出现"]);
    rows.push(item("tag-muted", "网关", joined(gateway, "；")));

    const comfy = p.instances.filter((i) => i.comfy_ui != null);
    if (comfy.length) {
      rows.push(item("tag-muted", "输出", "这台机器上 ComfyUI 的输出与历史记录在更换时删除"));
      // a model's 生成 entry and 「打开 ComfyUI」 page follow its served name: one the new set serves again comes back
      const served = new Set(p.selected.map((cm) => cm.served_name));
      const gone = comfy.filter((i) => !served.has(i.served_name)).map((i) => i.name);
      const back = comfy.filter((i) => served.has(i.served_name)).map((i) => i.name);
      const page = [];
      if (gone.length) page.push(`不再列出 ${gone.join("、")}，它的「打开 ComfyUI」页面随之关闭`);
      if (back.length) page.push(`${back.join("、")} 在重新部署期间不可用（「打开 ComfyUI」返回 503），就绪后恢复`);
      rows.push(item("tag-muted", "生成页", page.join("；")));
    }
    if (p.presetName != null) rows.push(item("tag-muted", "预设", `更换后这台机器不再属于预设「${p.presetName}」，预设本身不变`));
    rows.push(item("tag-muted", "计费", `这台机器不释放，更换期间照常计费；${IDLE_AFTER_SWITCH}`));
    rows.push(
      item(
        "tag-danger",
        "失败时",
        h("span", { class: "impact-loss", text: "机器保留，仍在计费" }),
        "（账号设为低余额自动释放时仍会释放），直到重新选择模型或停止"
      )
    );
    return rows;
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.switchParts = Object.freeze({ interruptedJobs, hardwareLine, routeNodes, currentItems, impactItems });
})();
