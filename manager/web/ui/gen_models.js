/* Colab GPU Manager — 生成 model panel (pure UI; classic script, namespace window.ColabUI.genModels).
 * UI standard: design/ui-v3-b-workbench.html (model panel) + mapping §4.5 #1–#2. Lists every image / video
 * instance (InstanceView), shows why one is not offered for 生成 (`generate.reason`), and offers 打开 ComfyUI for
 * the selected instance from `comfy_ui` (the backend gives the port; the caller gives the page's own protocol and hostname).
 * Label tables and formatters come from the caller: labels.instanceState (INSTANCE_STATE_META), labels.mediaDone
 * (formatMediaDone).
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;

  const EXT_ICON =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M14 4h6v6M20 4l-9 9M18 14v5a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V7a1 1 0 0 1 1-1h5"/></svg>';

  // logic 4.5: what the user must know before editing in the native interface.
  const COMFY_NOTE =
    "在 ComfyUI 里保存的工作流存在这台 VM 上，机器释放后一并删除；空闲计时只算排队和执行中的任务，只在界面里编辑不算在用；" +
    "改内置工作流请另存为新名字：API 客户端从同一个工作流库读取内置工作流，覆盖后会读到改过的版本，直到重新部署（「生成」页不受影响）。";

  const keyOf = (item) => `${item.machine_id}/${item.instance.entry_id}`;

  /** 打开 ComfyUI for one instance: a link while the listener forwards, otherwise disabled with the backend reason. */
  function comfyEntry(comfy, page) {
    if (comfy.allowed && comfy.port != null) {
      const a = h("a", { class: "btn btn-sm", href: `${page.protocol}//${page.hostname}:${comfy.port}/`, target: "_blank", rel: "noopener noreferrer" }, "打开 ComfyUI ");
      a.insertAdjacentHTML("beforeend", EXT_ICON);
      return a;
    }
    return h(
      "span",
      { class: "ext-entry" },
      h("button", { type: "button", class: "btn btn-sm", disabled: true, title: comfy.reason || null, text: "打开 ComfyUI" }),
      comfy.reason ? h("span", { class: "ext-reason", text: comfy.reason }) : null
    );
  }

  function instanceRow(item, selected, radioName, labels) {
    const inst = item.instance;
    const meta = labels.instanceState[inst.state] || { text: String(inst.state), cls: "tag-muted" };
    const stateText = inst.progress ? `${meta.text} ${inst.progress}` : meta.text;
    const offered = inst.generate.allowed;
    const queue = inst.running != null && inst.pending != null ? h("span", { class: "num", text: `执行 ${inst.running} · 排队 ${inst.pending}` }) : null;
    const sub = [item.machine_label, inst.images_done != null ? labels.mediaDone(inst) : null].filter(Boolean).join(" · ");
    return h(
      "label",
      { class: offered ? "model-pick" : "model-pick is-off" },
      h(
        "span",
        { class: "model-pick-left" },
        h("input", { type: "radio", name: radioName, value: keyOf(item), checked: selected }),
        h(
          "span",
          null,
          h("strong", { text: inst.name }),
          " ",
          h("code", { text: inst.served_name }),
          sub ? h("span", { class: "status-sub", text: sub }) : null,
          !offered && inst.generate.reason ? h("span", { class: "status-sub", text: inst.generate.reason }) : null
        )
      ),
      h("span", { class: "inst-pick-side" }, h("span", { class: `tag ${meta.cls}` }, h("i", { class: "dot" }), stateText), queue)
    );
  }

  let radioSeq = 0;

  /**
   * Renders the 模型 panel into `container`.
   * data: {items: [{machine_id, machine_label, instance: InstanceView}], selectedKey: "machine/entry" | null,
   *        page: {protocol, hostname} of the manager page itself, labels}
   * cb:   {onSelect(key)}
   */
  function renderPanel(container, data, cb) {
    const radioName = `gen-inst-${++radioSeq}`;
    const selected = data.items.find((it) => keyOf(it) === data.selectedKey) || null;
    const list = h("div", { class: "model-pick-list" }, data.items.map((it) => instanceRow(it, it === selected, radioName, data.labels)));
    list.addEventListener("change", (ev) => {
      if (ev.target.name === radioName) cb.onSelect(ev.target.value);
    });
    const panel = h(
      "div",
      { class: "panel" },
      h("div", { class: "panel-head" }, h("h2", { text: "模型" }), selected ? comfyEntry(selected.instance.comfy_ui, data.page) : null),
      h("div", { class: "panel-pad" }, selected ? h("p", { class: "note gen-comfy-note", text: COMFY_NOTE }) : null, list)
    );
    container.replaceChildren(panel);
  }

  /** The page state with no image / video instance at all. cb: {onDeploy(), onPresets()} */
  function renderEmpty(container, cb) {
    const deploy = h("button", { type: "button", class: "btn btn-primary btn-sm", text: "部署设备" });
    const presets = h("button", { type: "button", class: "btn btn-sm", text: "去预设" });
    deploy.addEventListener("click", () => cb.onDeploy());
    presets.addEventListener("click", () => cb.onPresets());
    container.replaceChildren(
      h(
        "div",
        { class: "panel empty-box" },
        h("p", null, h("strong", { text: "没有可用的图像 / 视频模型。" })),
        h("p", { text: "部署一台带图像或视频模型的机器，就绪后在这里直接生成。" }),
        h("div", { class: "actions actions-center" }, deploy, presets)
      )
    );
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genModels = Object.freeze({ renderPanel, renderEmpty, keyOf });
})();
