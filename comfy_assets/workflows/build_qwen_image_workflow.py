"""Generate qwen_image_auto_api.json, the unified Qwen-Image 2.1 API workflow.

The graph follows the official templates pinned by ComfyUI da8bd08e (requirements.txt:2 ->
comfyui-workflow-templates-json==0.1.143): `image_qwen_image_2_1_t2i.json`,
`image_qwen_image_2_1_image_edit.json`, and `utility_seedvr2_3b_int8_upscale_image.json`, with
node inputs as defined at that commit:
  TextEncodeQwenImage21, QwenImage21Cache        comfy_extras/nodes_qwen.py:111-209
  TextGenerateV2 (TextGenerate is deprecated)     comfy_extras/nodes_textgen.py:6-46, :100-118
  SeedVR2Preprocess/Conditioning/PostProcessing   comfy_extras/nodes_seedvr.py
  ResizeImageMaskNode                             comfy_extras/nodes_post_processing.py:436-470

  router (QwenImageRouter, entry) -> prompt enhancer (TextGenerateV2 pe_t2i | pe_i2i, only when on)
  -> TextEncodeQwenImage21 (reference images, if any) -> latent (EmptyLatentImage | encoder latent)
  -> KSampler (euler / simple, cfg 1) -> VAEDecode -> SeedVR2 2x (only when on) -> SaveImage

- The router's values here are the node's own defaults (read from INPUT_TYPES, never repeated).
- Weight file names come from the `qwen-image-2.1-uc` catalog entry by role (catalog_weights.py).
- The enhancer system prompts are the templates' own texts, kept verbatim in qwen_image_pe/.
- Every node names its progress stage; `render()` is the exact file text.

Usage:
    python3 comfy_assets/workflows/build_qwen_image_workflow.py [out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from comfy_assets.custom_nodes.colab_routers.nodes_qwen_image import (  # noqa: E402
    OUTPUT_INDEX,
    QwenImageRouter,
)
from comfy_assets.custom_nodes.colab_routers.qwen_image import EDIT_RESOLUTION, MAX_IMAGES  # noqa: E402
from comfy_assets.workflows.catalog_weights import weight_names  # noqa: E402
from comfy_assets.workflows.workflow_format import mark_entry, set_stage  # noqa: E402

MODEL_ID = "qwen-image-2.1-uc"
WORKFLOW_PATH = Path(__file__).resolve().with_name("qwen_image_auto_api.json")
PE_DIR = Path(__file__).resolve().with_name("qwen_image_pe")

# Progress stages, in the order they run (uploads are a page-side stage).
ST_MEDIA = "读取参考图"
ST_ENHANCE = "提示词增强"
ST_ENCODE = "编码提示词"
ST_SAMPLE = "采样"
ST_DECODE = "解码"
ST_UPSCALE = "4K 放大"
ST_SAVE = "保存 PNG"

# Prompt-enhancer sampling of the official templates (TextGenerate widgets: max_length 4096,
# temperature 1, top_k 20, top_p 0.95, min_p 0, repetition_penalty 1; presence_penalty 1.5 for
# text-to-image and 0 for edit). Thinking is on: the template notes say the enhancer checkpoint
# loses quality without its reasoning block.
PE_MAX_LENGTH = 4096
PE_SAMPLING = {
    "sampling_mode": "on",
    "sampling_mode.temperature": 1.0,
    "sampling_mode.top_k": 20,
    "sampling_mode.top_p": 0.95,
    "sampling_mode.min_p": 0.0,
    "sampling_mode.repetition_penalty": 1.0,
}
PE_PRESENCE_PENALTY = {"t2i": 1.5, "i2i": 0.0}
# The pe_t2i template loads its enhancer as "stable_diffusion", the pe_i2i template as "qwen_image".
PE_CLIP_TYPE = {"t2i": "stable_diffusion", "i2i": "qwen_image"}
UPSCALE_FACTOR = 2.0  # native 2K -> about 4K


def R(name: str) -> list[Any]:
    return ["router", OUTPUT_INDEX[name]]


def router_defaults() -> dict[str, Any]:
    """The entry node's inputs at their defaults, from the node definition itself."""
    return {name: spec[1]["default"] for name, spec in QwenImageRouter.INPUT_TYPES()["required"].items()}


def build() -> dict[str, Any]:
    wf: dict[str, Any] = {}
    weights = weight_names(MODEL_ID)
    stage = ST_MEDIA

    def node(nid: str, cls: str, title: str, **inputs: Any) -> None:
        wf[nid] = set_stage({"class_type": cls, "_meta": {"title": title}, "inputs": inputs}, stage)

    node("router", "QwenImageRouter", "Qwen-Image 路由（入口：所有参数都在这里）", **router_defaults())
    mark_entry(wf["router"])

    # Prompt enhancer: one per mode, run only when enhance is on (lazy switches).
    stage = ST_ENHANCE
    images_v2 = {f"images.image{i}": R(f"image_{i}") for i in range(1, MAX_IMAGES + 1)}
    for mode in ("t2i", "i2i"):
        node(
            f"pe_{mode}_clip",
            "CLIPLoader",
            f"Prompt Enhancer ({mode})",
            clip_name=weights[f"pe_{mode}"],
            type=PE_CLIP_TYPE[mode],
            device="default",
        )
        node(
            f"pe_{mode}",
            "TextGenerateV2",
            f"Enhance prompt ({mode})",
            clip=[f"pe_{mode}_clip", 0],
            prompt=R("prompt"),
            **(images_v2 if mode == "i2i" else {}),
            max_length=PE_MAX_LENGTH,
            **PE_SAMPLING,
            **{"sampling_mode.presence_penalty": PE_PRESENCE_PENALTY[mode], "sampling_mode.seed": R("seed")},
            thinking=True,
            use_default_template=True,
            mtp="auto",
            system_prompt=(PE_DIR / f"{mode}.md").read_text(encoding="utf-8"),
        )
    node(
        "pe_pick",
        "ComfySwitchNode",
        "Enhancer: edit ? i2i : t2i",
        switch=R("use_edit"),
        on_true=["pe_i2i", 0],
        on_false=["pe_t2i", 0],
    )
    node(
        "prompt_final",
        "ComfySwitchNode",
        "Prompt: enhanced ? rewritten : as typed",
        switch=R("use_enhance"),
        on_true=["pe_pick", 0],
        on_false=R("prompt"),
    )

    stage = ST_ENCODE
    node("clip", "CLIPLoader", "Text Encoder (Qwen3-VL 8B)", clip_name=weights["clip"], type="qwen_image", device="default")
    node("vae", "VAELoader", "VAE", vae_name=weights["vae"])
    node(
        "encode",
        "TextEncodeQwenImage21",
        "Encode prompt + reference images",
        clip=["clip", 0],
        prompt=["prompt_final", 0],
        negative_prompt="",
        vae=["vae", 0],
        resolution=EDIT_RESOLUTION,
        **{f"images.image_{i}": R(f"image_{i}") for i in range(1, MAX_IMAGES + 1)},
    )

    stage = ST_SAMPLE
    node("unet", "UNETLoader", "Diffusion (Qwen-Image 2.1)", unet_name=weights["unet_gguf"], weight_dtype="default")
    node("cache", "QwenImage21Cache", "KV cache", model=["unet", 0], device="auto", dtype="default")
    node("empty", "EmptyLatentImage", "Text-to-image canvas (native 2K)", width=R("width"), height=R("height"), batch_size=1)
    node(
        "latent",
        "ComfySwitchNode",
        "Latent: edit ? image 1 canvas : aspect canvas",
        switch=R("use_edit"),
        on_true=["encode", 2],
        on_false=["empty", 0],
    )
    node(
        "sample",
        "KSampler",
        "Sample",
        model=["cache", 0],
        positive=["encode", 0],
        negative=["encode", 1],
        latent_image=["latent", 0],
        seed=R("seed"),
        steps=R("steps"),
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        denoise=1.0,
    )

    stage = ST_DECODE
    node("decode", "VAEDecode", "Decode", samples=["sample", 0], vae=["vae", 0])

    # SeedVR2 3B 2x upscale (utility template subgraph), run only when upscale_4k is on.
    stage = ST_UPSCALE
    tiles = {"tile_size": 512, "overlap": 128, "temporal_size": 4096, "temporal_overlap": 8}
    node("up_vae", "VAELoader", "SeedVR2 VAE", vae_name=weights["upscale_vae"])
    node("up_unet", "UNETLoader", "SeedVR2 3B", unet_name=weights["upscale_unet"], weight_dtype="default")
    node(
        "up_resize",
        "ResizeImageMaskNode",
        "Resize 2x",
        input=["decode", 0],
        resize_type="scale by multiplier",
        **{"resize_type.multiplier": UPSCALE_FACTOR},
        scale_method="lanczos",
    )
    node("up_pre", "SeedVR2Preprocess", "SeedVR2 preprocess", resized_images=["up_resize", 0])
    node("up_enc", "VAEEncodeTiled", "SeedVR2 encode", pixels=["up_pre", 0], vae=["up_vae", 0], **tiles)
    node("up_cond", "SeedVR2Conditioning", "SeedVR2 conditioning", model=["up_unet", 0], vae_conditioning=["up_enc", 0])
    node(
        "up_sample",
        "KSampler",
        "SeedVR2 sample (1 step)",
        model=["up_unet", 0],
        positive=["up_cond", 0],
        negative=["up_cond", 1],
        latent_image=["up_enc", 0],
        seed=R("seed"),
        steps=1,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        denoise=1.0,
    )
    node("up_dec", "VAEDecodeTiled", "SeedVR2 decode", samples=["up_sample", 0], vae=["up_vae", 0], **tiles)
    node(
        "up_post",
        "SeedVR2PostProcessing",
        "SeedVR2 postprocess",
        images=["up_dec", 0],
        original_resized_images=["up_resize", 0],
        color_correction_method="none",
    )

    stage = ST_SAVE
    node(
        "final",
        "ComfySwitchNode",
        "4K ? upscaled : native",
        switch=R("use_upscale"),
        on_true=["up_post", 0],
        on_false=["decode", 0],
    )
    node("save", "SaveImage", "Save PNG", images=["final", 0], filename_prefix=R("filename_prefix"))
    return wf


def render() -> str:
    """The exact text of qwen_image_auto_api.json."""
    return json.dumps(build(), ensure_ascii=False, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0]) if args else WORKFLOW_PATH
    out.write_text(render(), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
