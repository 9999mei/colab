/* Colab GPU Manager — 模型目录 detail view (pure UI; classic script, namespace window.ColabUI.catalogDetail).
 * UI standard: design/ui-v3-a-modal.html. Read-only detail of one model from CatalogModelView + GET /api/catalog/models/{id} + catalog options
 * (RuntimeView, workflow entry marks). Enum labels come from the caller (`labels.kind`, `labels.engine`).
 * Decides nothing the backend decides: no validation rules, no derived sizes or paths.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { code, kv, conversionList, shortRev, gb } = window.ColabUI.catalogCommon;

  function workflowLine(name, options) {
    const wf = (options.workflows || []).find((w) => w.name === name);
    return h("span", null, code(name), wf && wf.entry_class ? h("span", { class: "muted", text: ` · 入口节点 ${wf.entry_class}，「生成」页用它` }) : null);
  }

  /**
   * Read-only detail of one model. model: CatalogModelView; entry: GET /api/catalog/models/{id} response
   * ({id, draft, files, convert, locked_file_indexes}); options: GET /api/catalog/options response.
   */
  function renderDetail(container, { model, entry, options, labels }) {
    container.textContent = "";
    const d = entry.draft;
    const sections = [];
    const usageParts = [];
    if (model.usage.machines.length) usageParts.push(`运行中：${model.usage.machines.join("、")}`);
    if (model.usage.presets.length) usageParts.push(`引用它的预设：${model.usage.presets.map((x) => x.name).join("、")}`);
    const blocked = [...new Set([model.edit, model.delete].filter((a) => !a.allowed && a.reason).map((a) => a.reason))];
    const usageText = [usageParts.join(" · "), ...blocked].filter(Boolean).join("。");
    sections.push(
      h(
        "div",
        { class: "form-sec" },
        kv([
          ["类型 / 引擎", `${labels.kind[d.kind] || d.kind} · ${labels.engine[d.engine] || d.engine}`],
          ["API 模型名", h("span", null, code(d.served_name), ` · 网关路由 `, code(`${model.route_prefix}/${d.served_name}`))],
          ["显存 / 磁盘", `${d.vram_gib} GB / ${d.disk_gib} GB`],
          ["部署超时", d.deploy_deadline_minutes != null ? `${d.deploy_deadline_minutes} 分钟` : "不设"],
          d.note ? ["备注", d.note] : null,
        ]),
        usageText ? h("div", { class: "alert alert-muted", text: usageText }) : null
      )
    );
    if (d.vllm) {
      const env = Object.entries(d.vllm.env || {});
      sections.push(
        h(
          "div",
          { class: "form-sec" },
          h("h3", { text: "vLLM 参数" }),
          kv([
            ["仓库", h("span", null, d.vllm.repo, h("span", { class: "muted", text: ` @${shortRev(d.vllm.revision)}` }))],
            ["最大上下文", String(d.vllm.max_model_len)],
            ["环境变量", env.length ? code(env.map(([k, v]) => `${k}=${v}`).join(" "), "wrap-code") : h("span", { class: "muted", text: "无" })],
            ["额外参数", (d.vllm.extra_args || []).length ? code(d.vllm.extra_args.join(" "), "wrap-code") : h("span", { class: "muted", text: "无" })],
          ])
        )
      );
    }
    if (d.comfyui) {
      const c = { ...d.comfyui, files: d.comfyui.files || [], custom_nodes: d.comfyui.custom_nodes || [], workflows: d.comfyui.workflows || [], smoke: d.comfyui.smoke || { timeout_s: null, graph: {} } };
      const locked = new Set(entry.locked_file_indexes || []);
      const resolved = new Map((entry.files || []).map((r) => [r.index, r]));
      const rows = c.files.map((f, i) => {
        const r = resolved.get(i);
        return h(
          "tr",
          null,
          h("td", null, code(f.role), locked.has(i) ? h("div", { class: "status-sub", text: "格式转换源文件" }) : null),
          h("td", null, r ? code(r.target, "wrap-code") : h("span", null, code(f.folder), h("span", { class: "muted", text: "（未解析）" })), h("div", { class: "status-sub", text: `${f.repo} / ${f.path}${r ? ` @${shortRev(r.revision)}` : ""}` })),
          h("td", { class: "col-num num", text: r ? gb(r.bytes) : "—" })
        );
      });
      const allResolved = c.files.length > 0 && c.files.every((_f, i) => resolved.has(i));
      const rt = (options.runtimes || []).find((x) => x.name === c.runtime);
      sections.push(
        h(
          "div",
          { class: "form-sec" },
          h("div", { class: "sec-title" }, h("h3", { text: "ComfyUI 运行时" }), code(c.runtime)),
          rt
            ? kv([
                ["ComfyUI", `${rt.repo} @${shortRev(rt.ref)}`],
                ["Python", rt.python],
                ["PyTorch", h("span", null, rt.torch_packages.join(" · "), h("div", { class: "status-sub", text: `索引 ${rt.torch_index}` }))],
                ["额外包", rt.extra_packages.length ? rt.extra_packages.join(" · ") : h("span", { class: "muted", text: "无" })],
                ["使用它的模型", `${rt.used_by.length} 个`],
              ])
            : h("p", { class: "hint", text: "这个运行时不在当前目录的运行时列表中" }),
          kv([
            ["单任务最长", `${c.max_run_minutes} 分钟`],
            ["上传上限", c.max_upload_mb != null ? `${c.max_upload_mb} MB` : "不设"],
          ])
        ),
        h(
          "div",
          { class: "form-sec" },
          h("div", { class: "sec-title" }, h("h3", null, "权重文件 ", h("span", { class: "muted", text: `（${c.files.length}）` })), allResolved ? h("span", { class: "muted num", text: `合计 ${gb(c.files.reduce((s, _f, i) => s + resolved.get(i).bytes, 0))}` }) : null),
          h("div", { class: "tbl-wrap" }, h("table", { class: "tbl modal-tbl" }, h("thead", null, h("tr", null, h("th", { text: "角色" }), h("th", { text: "放到（来源仓库 / 文件路径 @ 提交）" }), h("th", { class: "col-num", text: "大小" }))), h("tbody", null, rows)))
        ),
        h(
          "div",
          { class: "form-sec" },
          h("h3", { text: "格式转换、节点与工作流" }),
          kv([
            ["格式转换", entry.convert && entry.convert.length ? conversionList(entry.convert, c.files) : h("span", { class: "muted", text: "无" })],
            ["自定义节点", c.custom_nodes.length ? h("span", null, c.custom_nodes.map((n, i) => [i ? "、" : null, code(n)])) : h("span", { class: "muted", text: "无" })],
            ["工作流", c.workflows.length ? h("span", null, c.workflows.map((w, i) => [i ? "；" : null, workflowLine(w, options)])) : h("span", { class: "muted", text: "无" })],
          ])
        ),
        h(
          "div",
          { class: "form-sec" },
          h("h3", { text: "冒烟测试" }),
          h("p", { class: "note", text: `${Object.keys(c.smoke.graph || {}).length} 个节点 · 超时 ${c.smoke.timeout_s} 秒` }),
          h("details", { class: "add" }, h("summary", { text: "查看测试图 JSON" }), h("pre", { class: "term-pre json-pre", text: JSON.stringify(c.smoke.graph, null, 2) }))
        )
      );
    }
    container.append(...sections);
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.catalogDetail = Object.freeze({ render: renderDetail });
})();
