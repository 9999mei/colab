/* Colab GPU Manager — 模型目录 add / edit form (pure UI; classic script, namespace window.ColabUI.catalogForm).
 * UI standard: design/ui-v3-a-modal.html. The form serializes inputs into CatalogEntryDraft, shows per-row check results (FileResolutionView /
 * reasons with file_index), the backend reasons box and the edit-state preset hint, and reports edits through callbacks.
 * Enum labels come from the caller (`labels.kind`, `labels.engine`); their keys are the choices offered.
 * Decides nothing the backend decides: no validation rules, no derived sizes or paths.
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;
  const { code, conversionList, reasonList, shortRev, gb, quoteNames } = window.ColabUI.catalogCommon;

  let idSeq = 0;
  const uid = (name) => `cm-${name}-${++idSeq}`;

  function labeledField(labelText, hint, control) {
    const id = control.id || uid("f");
    control.id = id;
    return h("div", null, h("label", { class: "flabel", for: id }, labelText, hint ? " " : null, hint ? h("span", { class: "muted", text: hint }) : null), control);
  }

  function choiceGroup(name, entries, selected, multi, disabled) {
    return h(
      "div",
      { class: "choices" },
      entries.map(({ value, label, extra }) =>
        h(
          "label",
          { class: disabled ? "choice is-disabled" : "choice" },
          h("input", { type: multi ? "checkbox" : "radio", name, value, checked: multi ? selected.includes(value) : selected === value, disabled }),
          ` ${label}`,
          extra || null
        )
      )
    );
  }

  /** Edit-state hint from CatalogModelView.usage: presets that will deploy the edited entry next time. */
  function presetHint(usage) {
    const names = usage.presets.map((x) => x.name);
    return names.length ? `预设${quoteNames(names)}引用此模型：保存后，下次部署按新配置生效。` : null;
  }

  /**
   * Fills `container` with the fit-box pattern of the deploy dialog (index.html `dm-fit-box`).
   * state: "idle" (nothing checked yet) | "checking" | "result"; result: {ok, reasons: [CatalogReasonView]}.
   * hint: optional text shown in the box regardless of the verdict (presetHint for the edit state).
   */
  function renderReasons(container, state, result, hint) {
    const hintEl = hint ? h("p", { class: "hint", text: hint }) : null;
    if (state !== "result" || !result) {
      const text = state === "checking" ? "后端正在校验…" : "填写后由后端校验，所有问题会一次列出";
      container.replaceChildren(h("div", { class: "fit-box" }, h("div", { class: "fit-verdict", text }), hintEl));
      return;
    }
    if (result.ok) {
      container.replaceChildren(h("div", { class: "fit-box is-ok" }, h("div", { class: "fit-verdict is-ok", text: "后端校验通过 · 保存后写入 models.json 并重新读取目录" }), hintEl));
      return;
    }
    container.replaceChildren(
      h(
        "div",
        { class: "fit-box is-no" },
        h("div", { class: "fit-verdict is-no", text: `后端校验：${result.reasons.length} 项未通过` }),
        reasonList(result.reasons),
        hintEl
      )
    );
  }

  /** One-line verdict for the modal footer, so the reasons below the fold are not missed. */
  function reasonsSummary(state, result) {
    if (state === "checking") return h("span", { class: "foot-note", text: "后端正在校验…" });
    if (state !== "result" || !result) return h("span", { class: "foot-note", text: "保存后写入 models.json，运行中的机器不受影响" });
    if (result.ok) return h("span", { class: "verdict verdict-ok", text: "后端校验通过" });
    return h("span", { class: "verdict verdict-no", text: `后端校验 ${result.reasons.length} 项未通过，原因见表单底部` });
  }

  /**
   * Builds the add / edit form inside `container` and returns its controller.
   * init: {mode: "new" | "edit", draft (CatalogEntryDraft, null for new), options, convert: [ConversionView],
   *        lockedFileIndexes: [int], files: [FileResolutionView] (stored rows, edit only), labels: {kind, engine}}
   * cb:   {onChange()} — fired on every edit; the caller decides when to ask the backend to check.
   * controller: getDraft() → {draft, problems}; setFileResults(checking, reasons, files, sentFiles);
   *             setVllmRevision(RevisionView, sentRevision); setTotalBytes(n); setError(text)
   * A row resolved by check is pinned to the returned commit (so save carries it); editing its repo or path drops the pin.
   * A result applies only to rows whose repo and path still equal what the checked draft carried (sentFiles /
   * sentRevision = the values of the draft that was sent), so a reply to an older draft never pins an edited row.
   */
  function createForm(container, init, cb) {
    const d = init.draft || null;
    const isEdit = init.mode === "edit";
    const options = init.options;
    const lockedIdx = new Set(init.lockedFileIndexes || []);
    const kindName = uid("kind");
    const engineName = uid("engine");
    const runtime = d && d.comfyui ? d.comfyui.runtime : null;
    let pinnedVllm = null; // {typed, revision}: the typed vLLM revision that check resolved, and its commit

    const field = (name, props) => h("input", { class: props && props.num ? "input num" : "input", type: props && props.num ? "number" : "text", dataset: { field: name }, value: props && props.value != null ? String(props.value) : "", placeholder: (props && props.placeholder) || null, disabled: (props && props.disabled) || false, step: props && props.num ? "any" : null });

    const errorLine = h("p", { class: "fail-line", role: "alert" });
    const diskHint = h("span", { class: "muted" });
    const vllmRevHint = h("p", { class: "note", hidden: true });

    // 基本信息
    const basic = h(
      "div",
      { class: "form-sec" },
      h("h3", { text: "基本信息" }),
      h("div", { class: "field-row" }, labeledField("显示名称", null, field("name", { value: d && d.name })), labeledField("模型 ID", "（保存后不能改）", field("id", { value: d && d.id, disabled: isEdit }))),
      h(
        "div",
        { class: "field-row" },
        h("div", null, h("div", { class: "flabel", text: "类型" }), choiceGroup(kindName, Object.entries(init.labels.kind).map(([value, label]) => ({ value, label })), d ? d.kind : null, false, false)),
        h("div", null, h("div", { class: "flabel", text: "引擎" }), choiceGroup(engineName, Object.entries(init.labels.engine).map(([value, label]) => ({ value, label })), d ? d.engine : null, false, false))
      ),
      h("div", { class: "field-row" }, labeledField("API 模型名", "（网关路由用的模型名）", field("served_name", { value: d && d.served_name })), labeledField("备注", null, field("note", { value: d && d.note }))),
      h("div", { class: "field-row" }, labeledField("显存 GB", null, field("vram_gib", { num: true, value: d && d.vram_gib })), h("div", null, h("label", { class: "flabel" }, "磁盘 GB ", diskHint), field("disk_gib", { num: true, value: d && d.disk_gib }))),
      h("div", { class: "field-row" }, labeledField("部署超时（分钟）", "可空", field("deploy_deadline_minutes", { num: true, value: d && d.deploy_deadline_minutes, placeholder: "不设" })), h("div"))
    );

    // vLLM 段
    const v = d && d.vllm ? d.vllm : null;
    const envList = h("div", { class: "env-list" });
    const addEnvRow = (k, val) => {
      envList.appendChild(h("div", { class: "env-row" }, h("input", { class: "input", dataset: { env: "key" }, value: k || "", placeholder: "名称，例如 VLLM_ALLOW_LONG_MAX_MODEL_LEN", "aria-label": "变量名" }), h("input", { class: "input", dataset: { env: "value" }, value: val || "", placeholder: "值", "aria-label": "变量值" }), h("button", { type: "button", class: "btn btn-sm btn-danger-ghost", dataset: { act: "remove-env" }, text: "移除" })));
    };
    for (const [k, val] of Object.entries((v && v.env) || {})) addEnvRow(k, val);
    const envProblem = h("p", { class: "fail-line", hidden: true });
    const vllmSecs = [h(
      "div",
      { class: "form-sec" },
      h("h3", { text: "vLLM 参数" }),
      h("div", { class: "field-row" }, labeledField("HuggingFace 仓库", null, field("vllm.repo", { value: v && v.repo })), h("div", null, labeledField("提交（revision）", "可填分支或标签，后端解析为提交", field("vllm.revision", { value: v && v.revision })), vllmRevHint)),
      h("div", { class: "field-row" }, labeledField("最大上下文（token）", null, field("vllm.max_model_len", { num: true, value: v && v.max_model_len })), h("div")),
      h("div", null, h("div", { class: "flabel", text: "环境变量" }), envList, envProblem, h("div", { class: "actions" }, h("button", { type: "button", class: "btn btn-sm", dataset: { act: "add-env" }, text: "+ 添加环境变量" }))),
      labeledField("额外参数", "（每行一项，对应 extra_args 数组）", h("textarea", { rows: "6", spellcheck: "false", dataset: { field: "vllm.extra_args" }, value: v ? (v.extra_args || []).join("\n") : "" }))
    )];

    // ComfyUI 段
    const c = d && d.comfyui ? d.comfyui : null;
    const fileList = h("div", { class: "file-list" });
    // A stored folder missing from the offered list stays selectable (not silently replaced); a new row starts unset.
    const folderSelect = (selected, disabled) => {
      const folders = selected && !options.target_folders.includes(selected) ? [...options.target_folders, selected] : options.target_folders;
      return h(
        "select",
        { class: "select", dataset: { file: "folder" }, "aria-label": "目标目录", disabled },
        selected ? null : h("option", { value: "", text: "— 选择目标目录 —", selected: true }),
        folders.map((f) => h("option", { value: f, text: options.target_folders.includes(f) ? f : `${f}（不在列表中）`, selected: f === selected ? true : null }))
      );
    };
    const addFileRow = (f, locked) => {
      const row = h(
        "div",
        { class: locked ? "file-row is-locked" : "file-row", dataset: { revision: f && f.revision ? f.revision : null, locked: locked ? "1" : null } },
        h(
          "div",
          { class: "file-row-head" },
          h("input", { class: "input", dataset: { file: "role" }, value: (f && f.role) || "", placeholder: "角色，例如 vae", "aria-label": "角色", disabled: locked }),
          folderSelect(f ? f.folder : "", locked),
          h("span", { class: "tag", dataset: { file: "status" }, hidden: true }),
          h("button", { type: "button", class: "btn btn-sm btn-danger-ghost", dataset: { act: "remove-file" }, text: "移除", disabled: locked, title: locked ? "被格式转换用作源文件，不能移除" : null })
        ),
        h("div", { class: "field-row" }, labeledField("HuggingFace 仓库", null, h("input", { class: "input", dataset: { file: "repo" }, value: (f && f.repo) || "", disabled: locked })), labeledField("文件路径", null, h("input", { class: "input", dataset: { file: "path" }, value: (f && f.path) || "", disabled: locked }))),
        locked ? h("p", { class: "file-meta", text: "被下面的格式转换用作源文件，不能修改或移除" }) : null,
        h("div", { dataset: { file: "result" } })
      );
      fileList.appendChild(row);
    };
    ((c && c.files) || []).forEach((f, i) => addFileRow(f, lockedIdx.has(i)));
    const convert = init.convert || [];
    const smokeProblem = h("p", { class: "fail-line", hidden: true });
    const nodesBox = choiceGroup(uid("nodes"), options.custom_nodes.map((n) => ({ value: n, label: n })), (c && c.custom_nodes) || [], true, false);
    const workflowsBox = choiceGroup(uid("workflows"), options.workflows.map((w) => ({ value: w.name, label: w.name, extra: w.entry_class ? h("span", { class: "mini-pill tag-info", text: `入口 ${w.entry_class}` }) : null })), (c && c.workflows) || [], true, false);
    const runtimes = options.runtimes || [];
    const runtimeNote = h("p", { class: "note" });
    const runtimeSelect = h(
      "select",
      { class: "select", "aria-label": "ComfyUI 运行时" },
      runtime ? null : h("option", { value: "", text: "— 选择运行时 —", selected: true }),
      runtimes.map((r) => h("option", { value: r.name, text: `${r.name} · ComfyUI ${shortRev(r.ref)} · Python ${r.python}（${r.used_by.length} 个模型在用）`, selected: r.name === runtime ? true : null })),
      runtime && !runtimes.some((r) => r.name === runtime) ? h("option", { value: runtime, text: `${runtime}（不在运行时列表中）`, selected: true }) : null
    );
    const syncRuntimeNote = () => {
      const r = runtimes.find((x) => x.name === runtimeSelect.value);
      runtimeNote.textContent = r ? `${r.torch_packages.join(" · ")}（索引 ${r.torch_index}） · 额外包 ${r.extra_packages.length ? r.extra_packages.join(" · ") : "无"}` : "";
      runtimeNote.hidden = !r;
    };
    syncRuntimeNote();
    runtimeSelect.addEventListener("change", syncRuntimeNote);
    const comfySecs = [
      h("div", { class: "form-sec" }, h("div", { class: "sec-title" }, h("h3", { text: "ComfyUI 运行时" }), h("span", { class: "muted", text: "共享定义，选一个即可" })), runtimeSelect, runtimeNote),
      h(
        "div",
        { class: "form-sec" },
        h("div", { class: "sec-title" }, h("h3", null, "权重文件"), h("span", { class: "muted", text: "提交、大小、sha256 由后端从 HuggingFace 自动解析" })),
        fileList,
        h("div", null, h("button", { type: "button", class: "btn btn-sm", dataset: { act: "add-file" }, text: "+ 添加文件" }))
      ),
      convert.length
        ? h("div", { class: "form-sec" }, h("h3", null, "格式转换 ", h("span", { class: "muted", text: "（只读，表单不新增或修改）" })), conversionList(convert, (c && c.files) || []))
        : null,
      h(
        "div",
        { class: "form-sec" },
        h("h3", null, "自定义节点与工作流 ", h("span", { class: "muted", text: "（仓库 comfy_assets/ 内置）" })),
        h("div", null, h("div", { class: "flabel", text: "自定义节点" }), nodesBox),
        h("div", null, h("div", { class: "flabel" }, "工作流 ", h("span", { class: "muted", text: "（标「入口」的可用于「生成」页）" })), workflowsBox)
      ),
      h(
        "div",
        { class: "form-sec" },
        h("h3", { text: "冒烟测试与运行限制" }),
        h("div", null, labeledField("测试图", "（ComfyUI API 格式 JSON，部署就绪前跑一次）", h("textarea", { rows: "7", spellcheck: "false", dataset: { field: "comfyui.smoke.graph" }, value: c && c.smoke && c.smoke.graph ? JSON.stringify(c.smoke.graph, null, 2) : "" })), smokeProblem),
        h("div", { class: "field-row" }, labeledField("冒烟超时（秒）", null, field("comfyui.smoke.timeout_s", { num: true, value: c && c.smoke && c.smoke.timeout_s })), labeledField("单任务最长（分钟）", null, field("comfyui.max_run_minutes", { num: true, value: c && c.max_run_minutes }))),
        h("div", { class: "field-row" }, labeledField("上传上限（MB）", "可空，不填用 ComfyUI 自己的默认值", field("comfyui.max_upload_mb", { num: true, value: c && c.max_upload_mb, placeholder: "不设" })), h("div"))
      ),
    ].filter(Boolean);

    // The form owns one root; engine sections are attached / detached (not hidden) so styled sections never
    // fight the page's [hidden] rule, and the error line is inserted only while there is an error.
    const root = h("div", { class: "cm-form" }, basic);
    container.replaceChildren(root);

    const selectedEngine = () => {
      const r = basic.querySelector(`input[name="${engineName}"]:checked`);
      return r ? r.value : null;
    };
    const syncEngineSections = () => {
      const engine = selectedEngine();
      for (const sec of [...vllmSecs, ...comfySecs]) sec.remove();
      root.append(...(engine === "vllm" ? vllmSecs : engine === "comfyui" ? comfySecs : []));
    };
    syncEngineSections();

    function showProblem(el, text) {
      el.textContent = text || "";
      el.hidden = !text;
    }

    const allSecs = [basic, ...vllmSecs, ...comfySecs];
    const fieldEl = (name) => allSecs.map((s) => s.querySelector(`[data-field="${name}"]`)).find(Boolean);

    function readNumber(name) {
      const el = fieldEl(name);
      return el.value === "" ? null : Number(el.value);
    }

    function readEnv(problems) {
      const env = {};
      for (const row of envList.children) {
        const key = row.querySelector('[data-env="key"]').value.trim();
        const val = row.querySelector('[data-env="value"]').value;
        if (!key && !val) continue;
        if (Object.prototype.hasOwnProperty.call(env, key)) problems.push(`环境变量名重复：${key}`);
        env[key] = val;
      }
      return env;
    }

    function readFiles() {
      return Array.from(fileList.children).map((row) => {
        const f = {
          role: row.querySelector('[data-file="role"]').value.trim(),
          repo: row.querySelector('[data-file="repo"]').value.trim(),
          path: row.querySelector('[data-file="path"]').value.trim(),
          folder: row.querySelector('[data-file="folder"]').value,
        };
        if (row.dataset.revision) f.revision = row.dataset.revision;
        return f;
      });
    }

    function readGraph(problems) {
      const text = fieldEl("comfyui.smoke.graph").value;
      if (!text.trim()) return null; // empty: sent as null so the backend lists it with the other reasons
      try {
        return JSON.parse(text);
      } catch (err) {
        problems.push(`测试图不是合法 JSON：${err.message}`);
        return null;
      }
    }

    /** Serializes the inputs into a CatalogEntryDraft; problems = inputs that cannot be expressed in the draft. */
    function getDraft() {
      const problems = [];
      const text = (name) => fieldEl(name).value.trim();
      const kind = basic.querySelector(`input[name="${kindName}"]:checked`);
      const engine = selectedEngine();
      const draft = {
        id: text("id"),
        name: text("name"),
        kind: kind ? kind.value : null,
        engine,
        served_name: text("served_name"),
        vram_gib: readNumber("vram_gib"),
        disk_gib: readNumber("disk_gib"),
      };
      if (text("note")) draft.note = text("note");
      const deadline = readNumber("deploy_deadline_minutes");
      if (deadline !== null) draft.deploy_deadline_minutes = deadline;
      if (engine === "vllm") {
        const envProblems = [];
        draft.vllm = {
          repo: text("vllm.repo"),
          revision: pinnedVllm && pinnedVllm.typed === text("vllm.revision") ? pinnedVllm.revision : text("vllm.revision"),
          max_model_len: readNumber("vllm.max_model_len"),
          env: readEnv(envProblems),
          extra_args: fieldEl("vllm.extra_args").value.split("\n").map((s) => s.trim()).filter(Boolean),
        };
        showProblem(envProblem, envProblems.join("；"));
        problems.push(...envProblems);
      }
      if (engine === "comfyui") {
        const graphProblems = [];
        const checked = (box) => Array.from(box.querySelectorAll("input:checked")).map((i) => i.value);
        draft.comfyui = {
          runtime: runtimeSelect.value || null,
          max_run_minutes: readNumber("comfyui.max_run_minutes"),
          files: readFiles(),
          custom_nodes: checked(nodesBox),
          workflows: checked(workflowsBox),
          smoke: { timeout_s: readNumber("comfyui.smoke.timeout_s"), graph: readGraph(graphProblems) },
        };
        const upload = readNumber("comfyui.max_upload_mb");
        if (upload !== null) draft.comfyui.max_upload_mb = upload;
        showProblem(smokeProblem, graphProblems.join("；"));
        problems.push(...graphProblems);
      }
      return { draft: problems.length ? null : draft, problems };
    }

    function showRow(row, kind, payload) {
      const status = row.querySelector('[data-file="status"]');
      const result = row.querySelector('[data-file="result"]');
      row.classList.toggle("is-failed", kind === "failed");
      result.textContent = "";
      status.hidden = kind === "none";
      if (kind === "checking") {
        status.className = "tag tag-info";
        status.textContent = "解析中…";
        result.appendChild(h("p", { class: "file-meta" }, h("span", { class: "muted", text: "正在向 HuggingFace 查询提交、大小与 sha256…" })));
      } else if (kind === "resolved") {
        status.className = "tag tag-ok";
        status.textContent = `已解析 · ${gb(payload.bytes)}`;
        result.appendChild(h("p", { class: "file-meta" }, "提交 ", code(shortRev(payload.revision)), " · sha256 ", code(`${payload.sha256.slice(0, 8)}…`), " · 放到 ", code(payload.target, "wrap-code")));
      } else if (kind === "failed") {
        status.className = "tag tag-danger";
        status.textContent = "解析失败";
        for (const r of payload) result.appendChild(h("p", { class: "fail-line", text: r.retryable ? `${r.message}（可重试）` : r.message }));
      }
    }

    /**
     * Per-row check feedback. checking: every row shows 解析中. Otherwise, by row index of the checked draft:
     * a FileResolutionView marks the row resolved and pins its commit; reasons with file_index mark it failed.
     */
    function setFileResults(checking, reasons, files, sentFiles) {
      if (checking) {
        for (const row of fileList.children) showRow(row, "checking");
        return;
      }
      const failures = new Map();
      for (const r of reasons || []) {
        if (r.file_index == null) continue;
        if (!failures.has(r.file_index)) failures.set(r.file_index, []);
        failures.get(r.file_index).push(r);
      }
      const resolutions = new Map((files || []).map((f) => [f.index, f]));
      for (const row of fileList.children) showRow(row, "none");
      const rows = Array.from(fileList.children);
      (sentFiles || []).forEach((sent, i) => {
        const row = rows[i];
        const unchanged = row && row.querySelector('[data-file="repo"]').value.trim() === sent.repo && row.querySelector('[data-file="path"]').value.trim() === sent.path;
        if (!unchanged) return;
        const res = resolutions.get(i);
        if (res) {
          row.dataset.revision = res.revision;
          showRow(row, "resolved", res);
        } else if (failures.has(i)) {
          showRow(row, "failed", failures.get(i));
        }
      });
    }

    /** view: RevisionView {revision} or null; sentRevision: the vllm.revision of the checked draft. */
    function setVllmRevision(view, sentRevision) {
      pinnedVllm = view ? { typed: sentRevision, revision: view.revision } : null;
      vllmRevHint.hidden = !view;
      vllmRevHint.textContent = view ? `已解析为提交 ${view.revision}` : "";
    }

    function setTotalBytes(bytes) {
      diskHint.textContent = bytes != null ? `（已解析文件合计 ${(bytes / 2 ** 30).toFixed(2)} GB）` : "";
    }

    function setError(text) {
      errorLine.textContent = text || "";
      if (text) root.prepend(errorLine);
      else errorLine.remove();
    }

    root.addEventListener("click", (ev) => {
      const btn = ev.target.closest("[data-act]");
      if (!btn) return;
      const act = btn.dataset.act;
      if (act === "add-file") addFileRow(null, false);
      else if (act === "remove-file") btn.closest(".file-row").remove();
      else if (act === "add-env") addEnvRow("", "");
      else if (act === "remove-env") btn.closest(".env-row").remove();
      cb.onChange();
    });

    root.addEventListener("input", (ev) => {
      const t = ev.target;
      if (t.dataset.file === "repo" || t.dataset.file === "path") delete t.closest(".file-row").dataset.revision;
      if (t.name === engineName) syncEngineSections();
      cb.onChange();
    });

    // Edit: stored rows arrive already resolved (GET /api/catalog/models/{id} files).
    if (init.files && init.files.length && c) setFileResults(false, [], init.files, c.files || []);

    return { getDraft, setFileResults, setVllmRevision, setTotalBytes, setError };
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.catalogForm = Object.freeze({ create: createForm, renderReasons, reasonsSummary, presetHint });
})();
