/* Colab GPU Manager — 生成 result area and recent results (pure UI; classic script, namespace window.ColabUI.genResult).
 * UI standard: design/ui-v3-b-workbench.html (结果 / 最近结果 panels). Renders one GenerateJobView (mapping §4.0)
 * plus the step progress the caller read from the event stream, and the job list's finished media. Media is shown
 * with native <img> / <video controls> / <audio controls> at the ready `media.url`; any other kind is a download.
 * Label tables and formatters come from the caller: labels.jobStatus ({status: {text, cls}}), labels.mediaKind,
 * fmt.clock(unixSeconds), fmt.duration(seconds).
 */
(() => {
  "use strict";

  const { h } = window.ColabDom;

  function panel(title, meta, ...body) {
    return h("div", { class: "panel" }, h("div", { class: "panel-head" }, h("h2", { text: title }), meta ? h("span", { class: "muted", text: meta }) : null), h("div", { class: "panel-pad" }, ...body));
  }

  function statusTag(status, labels) {
    const meta = labels.jobStatus[status] || { text: String(status), cls: "tag-muted" };
    return h("span", { class: `tag ${meta.cls}` }, h("i", { class: "dot" }), meta.text);
  }

  function mediaFrame(media, thumb) {
    if (media.kind === "image") return h("span", { class: "result-frame" }, h("img", { src: media.url, alt: "生成结果", loading: thumb ? "lazy" : null }));
    if (media.kind === "video") return h("span", { class: "result-frame is-video" }, h("video", { src: media.url, controls: !thumb, muted: thumb, preload: "metadata", playsinline: true }));
    if (media.kind === "audio") return thumb ? null : h("audio", { src: media.url, controls: true, preload: "metadata" });
    return null;
  }

  function stageList(stages, current, step) {
    return h(
      "ol",
      { class: "drawer-steps" },
      stages.map((label, i) => {
        const cls = i < current ? "done" : i === current ? "cur" : "pending";
        const prog = i < current ? "完成" : i === current && step ? `第 ${step.value}/${step.max} 步` : null;
        return h("li", { class: cls }, h("span", { text: `${i + 1}. ${label}` }), prog ? h("span", { class: "progress num", text: prog }) : null);
      })
    );
  }

  /** Body of the 结果 panel for one job. */
  function jobBody(view, ctx) {
    const { job } = view;
    const { labels, fmt } = ctx;
    if (view.lostReason) {
      return [
        h("div", { class: "job-head" }, h("span", { class: "tag tag-danger" }, h("i", { class: "dot" }), "已中断"), job && job.create_time != null ? h("span", { class: "muted", text: `提交于 ${fmt.clock(job.create_time)}` }) : null),
        h("p", { class: "fail-line", text: `任务进行中模型变为不可用：${view.lostReason}。这次任务没有结果。` }),
      ];
    }
    if (!job) return [h("div", { class: "result-empty", text: "填好参数后点「生成」，进度和结果显示在这里。" })];
    const head = (...extra) => h("div", { class: "job-head" }, statusTag(job.status, labels), ...extra);
    if (job.status === "pending") {
      return [
        head(job.ahead != null ? h("span", null, "前面还有 ", h("strong", { class: "num", text: String(job.ahead) }), " 个任务") : null),
        h("p", { class: "note", text: `${job.create_time != null ? `提交于 ${fmt.clock(job.create_time)} · ` : ""}同一模型的任务按提交顺序执行，网关调用方的任务也在同一队列里。` }),
      ];
    }
    if (job.status === "in_progress") {
      const elapsed = job.start_time != null ? `已用 ${fmt.duration(ctx.now - job.start_time)}` : null;
      const p = view.progress;
      if (!p || p.stage == null) {
        return [head(elapsed ? h("span", { class: "muted num", text: elapsed }) : null), view.foreign ? h("p", { class: "note", text: "这个任务不是本页提交的，只显示状态，没有步骤详情。" }) : null];
      }
      const step = p.value != null && p.max ? { value: p.value, max: p.max } : null;
      const stageLabel = view.stages[p.stage];
      const meta = [step ? `第 ${step.value}/${step.max} 步` : null, `阶段 ${p.stage + 1}/${view.stages.length}`, elapsed].filter(Boolean).join(" · ");
      return [
        head(h("strong", { text: stageLabel }), h("span", { class: "muted num", text: meta })),
        step ? h("div", { class: "inline-prog is-wide", style: `--v:${Math.round((step.value / step.max) * 100)}%` }, h("i")) : null,
        stageList(view.stages, p.stage, step),
      ];
    }
    if (job.status === "completed") {
      const when = job.end_time != null ? h("span", { class: "muted", text: fmt.clock(job.end_time) }) : null;
      if (!job.media) return [head(when)];
      const frame = mediaFrame(job.media, false);
      return [
        head(when),
        frame,
        h(
          "div",
          { class: "actions" },
          h("a", { class: "btn btn-sm", href: job.media.url, download: "", text: "下载" }),
          frame ? h("a", { class: "btn btn-sm btn-link", href: job.media.url, target: "_blank", rel: "noopener noreferrer", text: "新标签打开" }) : null
        ),
      ];
    }
    if (job.status === "failed") {
      return [head(job.end_time != null ? h("span", { class: "muted", text: fmt.clock(job.end_time) }) : null), job.error ? h("p", { class: "fail-line", text: job.error }) : null, h("p", { class: "note", text: "参数已保留，改好后直接再点「生成」。" })];
    }
    return [head(job.end_time != null ? h("span", { class: "muted", text: fmt.clock(job.end_time) }) : null)];
  }

  /**
   * Renders the 结果 panel.
   * view: {job: GenerateJobView | null, stages: [str], progress: {stage: int | null, value: int | null, max: int | null} | null,
   *        foreign: bool (the job was not submitted by this page), lostReason: str | null}
   * ctx:  {labels, fmt, now: unix seconds}
   */
  function renderResult(container, view, ctx) {
    container.replaceChildren(panel("结果", null, ...jobBody(view, ctx)));
  }

  /**
   * Renders the 最近结果 panel from the instance's job list (newest first): finished jobs that have media.
   * errorText: the job list could not be read (shown instead of the grid). cb: {onSelect(jobId)}
   */
  function renderRecent(container, jobs, selectedId, ctx, cb, errorText) {
    const done = jobs.filter((j) => j.status === "completed" && j.media);
    const grid = errorText
      ? h("p", { class: "fail-line", text: errorText })
      : done.length
      ? h(
          "div",
          { class: "recent-grid" },
          done.map((j) => {
            const frame = mediaFrame(j.media, true);
            const when = j.end_time != null ? j.end_time : j.create_time;
            return h(
              "button",
              { type: "button", class: j.id === selectedId ? "recent-item is-selected" : "recent-item", dataset: { job: j.id } },
              frame || h("span", { class: "result-frame" }, h("span", { class: "result-empty", text: ctx.labels.mediaKind[j.media.kind] || j.media.kind })),
              when != null ? h("span", { class: "recent-cap num", text: ctx.fmt.clock(when) }) : null
            );
          })
        )
      : h("p", { class: "note", text: "还没有结果。" });
    if (!errorText && done.length) grid.addEventListener("click", (ev) => {
      const item = ev.target.closest("[data-job]");
      if (item) cb.onSelect(item.dataset.job);
    });
    container.replaceChildren(panel("最近结果", "不含网关自测图", grid));
  }

  /** Page-level notice when the selected model leaves the available state mid-job. cb: {onGotoRunning(), onDeploy()} */
  function lostNotice(modelName, reason, cb) {
    const goto = h("button", { type: "button", class: "btn btn-sm btn-link", text: "去运行中查看" });
    const deploy = h("button", { type: "button", class: "btn btn-sm", text: "部署设备" });
    goto.addEventListener("click", () => cb.onGotoRunning());
    deploy.addEventListener("click", () => cb.onDeploy());
    return h("div", { class: "notice-bar is-danger" }, h("span", null, h("strong", { text: `${modelName} 已不可用：` }), `${reason}。正在生成的任务已中断。`), h("span", { class: "subbar-right" }, goto, deploy));
  }

  const UI = (window.ColabUI = window.ColabUI || {});
  UI.genResult = Object.freeze({ renderResult, renderRecent, lostNotice });
})();
