/* Colab GPU Manager — 生成 page: how the page words the local connection's GPU (business; classic script, namespace
 * window.ColabGenerateGpu). Its name and total (the model menu, 测试连接) and its memory (the 显存 chip of the
 * connection pill, the 显存 row of 本机设置). Every figure is the manager's (LocalComfyView, GiB, one decimal): this
 * only words it, says what it covers, and marks a card above HIGH_USE in use as nearly full. Must load before
 * generate_view.js and generate.js.
 */
(() => {
  "use strict";

  const HIGH_USE = 0.85; // above this share of the card in use, the chip and the meter turn amber
  const gib = (v) => (Number.isInteger(v) ? String(v) : v.toFixed(1));
  const gpuText = (gpu, vram) => `${gpu}${vram != null ? ` ${gib(vram)} GB` : ""}`;

  /** The local connection's GPU memory as the page shows it, or null while the manager has no figures:
   *  {chip, tip, value, note (what the figures cover, or null), used, total, share, high}. */
  function vramData(L) {
    if (L.vram_used_gib == null) return null;
    const used = L.vram_used_gib;
    const total = L.vram_gib;
    const value = `${used.toFixed(1)} / ${gib(total)} GB`;
    let note = null;
    if (L.vram_source === "comfyui") note = `读数来自 ${L.url} 上的 ComfyUI`;
    else if (L.comfy_vram_gib != null) note = `其中本机 ComfyUI ${L.comfy_vram_gib.toFixed(1)} GB`;
    else if (!L.runtime.running && L.status !== "connected") note = "本机 ComfyUI 已关闭";
    const share = used / total;
    return { chip: `显存 ${used.toFixed(1)}/${gib(total)} GB`, tip: `显卡已用 ${value}${note ? ` · ${note}` : ""}`, value, note, used, total, share, high: share > HIGH_USE };
  }

  window.ColabGenerateGpu = Object.freeze({ gpuText, vramData });
})();
