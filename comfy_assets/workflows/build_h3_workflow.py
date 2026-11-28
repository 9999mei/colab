"""Generate h3_auto_api.json, the unified MiniMax H3 API workflow (Decision #18).

- The router (H3AutoRouter) is the entry node: its inputs are every user parameter and their values
  here are the node's own defaults (read from INPUT_TYPES, never repeated).
- Router output indices come from `colab_routers.nodes_h3.OUTPUT_INDEX`, so links cannot drift.
- Weight file names come from the `minimax-h3` catalog entry by role (catalog_weights.py); every
  loader marks its role and Chinese label (workflow_format.mark_weight). All of them are required.
- Every node names its progress stage; `render()` is the exact file text, so the committed file
  can be compared byte for byte.

Usage:
    python3 comfy_assets/workflows/build_h3_workflow.py [out.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from comfy_assets.custom_nodes.colab_routers.h3 import (  # noqa: E402
    MAX_IMAGES,
    MAX_REF_AUDIOS,
    MAX_REF_VIDEOS,
)
from comfy_assets.custom_nodes.colab_routers.nodes_h3 import OUTPUT_INDEX, H3AutoRouter  # noqa: E402
from comfy_assets.workflows.catalog_weights import weight_names  # noqa: E402
from comfy_assets.workflows.workflow_format import mark_entry, mark_weight, set_stage  # noqa: E402

MODEL_ID = "minimax-h3"
WORKFLOW_PATH = Path(__file__).resolve().with_name("h3_auto_api.json")

# Progress stages, in the order they run (shown on the 生成 page; uploads are a page-side stage).
ST_MEDIA = "读取素材"
ST_ENCODE = "编码提示词"
ST_SAMPLE = "采样（第一遍）"
ST_UPSCALE = "潜空间放大"
ST_REFINE = "精修 3 步"
ST_DECODE = "解码视频与音轨"
ST_SAVE = "封装 MP4"

# Second-pass 3-step schedule after 3D latent upscale.
UPSCALE_SIGMAS = "0.9035, 0.6316, 0.3158, 0.0000"


def R(name: str) -> list[Any]:
    return ["router", OUTPUT_INDEX[name]]


def router_defaults() -> dict[str, Any]:
    """The entry node's inputs at their defaults, from the node definition itself."""
    return {name: spec[1]["default"] for name, spec in H3AutoRouter.INPUT_TYPES()["required"].items()}


def build() -> dict[str, Any]:
    wf: dict[str, Any] = {}
    weights = weight_names(MODEL_ID)
    stage = ST_MEDIA

    def node(nid: str, cls: str, title: str, **inputs: Any) -> None:
        wf[nid] = set_stage({"class_type": cls, "_meta": {"title": title}, "inputs": inputs}, stage)

    def loader(nid: str, cls: str, title: str, role: str, field: str, label: str, **inputs: Any) -> None:
        """A weight loader: `field` takes the catalog file of `role`, named from the catalog."""
        node(nid, cls, title, **{field: weights[role]}, **inputs)
        mark_weight(wf[nid], role, field, label)

    node("router", "H3AutoRouter", "H3 自动路由（入口：所有参数都在这里）", **router_defaults())
    mark_entry(wf["router"])
    stage = ST_ENCODE

    # Shared loaders (sol_vae is lazy-gated exclusively into final VAEDecode).
    loader(
        "clip",
        "CLIPLoader",
        "Text Encoder (Qwen3-VL 32B)",
        "text_encoder",
        "clip_name",
        "文本编码器",
        type="minimax",
        device="default",
    )
    loader("vae", "VAELoader", "Video VAE", "video_vae", "vae_name", "视频 VAE")
    loader("sol_vae", "VAELoader", "Sol-H3-VAE (Fast Decode)", "sol_vae", "vae_name", "快速解码 VAE")
    loader("audio_vae", "VAELoader", "Audio VAE", "audio_vae", "vae_name", "音频 VAE")

    # Two diffusion branches; lazy switch loads only the chosen branch.
    stage = ST_SAMPLE
    for b, branch in (("fl2va", "首尾帧"), ("ref2va", "参考")):
        loader(
            "unet_" + b,
            "UNETLoader",
            "Diffusion " + b.upper(),
            "unet_" + b,
            "unet_name",
            f"扩散模型（{branch}）",
            weight_dtype="default",
        )
        loader(
            "lora_" + b,
            "LoraLoaderModelOnly",
            "Turbo LoRA " + b.upper(),
            "lora_" + b,
            "lora_name",
            f"加速 LoRA（{branch}）",
            model=["unet_" + b, 0],
            strength_model=R("lora_strength"),
        )
    node(
        "model_switch",
        "ComfySwitchNode",
        "Branch: Ref2VA ? FL2VA",
        switch=R("use_ref"),
        on_true=["lora_ref2va", 0],
        on_false=["lora_fl2va", 0],
    )
    node(
        "shift",
        "MiniMaxH3SigmaShift",
        "Sigma Shift",
        model=["model_switch", 0],
        shift_video=R("shift"),
        shift_audio=3.0,
    )

    # ComfyUI native BlockSparseAttention (sol-attn) MUST run BEFORE MiniMaxH3FunControlNetApply:
    # BlockSparseAttention overwrites double_block replace patches without chaining `previous`,
    # whereas MiniMaxH3FunControlNetApply reads & wraps `previous`.
    node(
        "sparse_attn",
        "BlockSparseAttention",
        "Block Sparse Attention (Sol-Attn)",
        model=["shift", 0],
        selection="sol-attn",
        **{"selection.tau": 1.3},
        start_percent=0.2,
        end_percent=1.0,
        dense_blocks="",
        min_tokens=12288,
        extra_tokens=256,
        sink_conditioning="exact_kv_and_rows",
        verbose=False,
    )
    node(
        "model_sparse",
        "ComfySwitchNode",
        "Sparse Attn ? sol-attn : dense",
        switch=R("use_sparse_attn"),
        on_true=["sparse_attn", 0],
        on_false=["shift", 0],
    )

    # Optional control video (evaluated lazily only when provided).
    loader("da3_model", "LoadDA3Model", "Depth Anything 3", "depth", "model_name", "深度估计模型", weight_dtype="default")
    node(
        "da3",
        "DA3Inference",
        "Depth Estimation",
        da3_model=["da3_model", 0],
        image=R("control_video"),
        resolution=504,
        resize_method="lower_bound_resize",
        mode="mono",
    )
    node(
        "da3_render",
        "DA3Render",
        "Depth Video",
        da3_geometry=["da3", 0],
        output="depth",
        **{"output.normalization": "v2_style", "output.apply_sky_clip": False},
    )
    node(
        "ctrl_video",
        "ComfySwitchNode",
        "Control: depth ? router frames",
        switch=R("ctrl_depth"),
        on_true=["da3_render", 0],
        on_false=R("control_video"),
    )
    loader("cn_patch", "ModelPatchLoader", "Fun ControlNet Union 2.0", "controlnet", "name", "控制网络")
    node(
        "cn_apply",
        "MiniMaxH3FunControlNetApply",
        "Apply Fun ControlNet",
        model=["model_sparse", 0],
        model_patch=["cn_patch", 0],
        vae=["vae", 0],
        strength=R("control_strength"),
        start_percent=0.0,
        end_percent=1.0,
        control_video=["ctrl_video", 0],
    )
    node(
        "model_final",
        "ComfySwitchNode",
        "Control ? patched : plain",
        switch=R("use_control"),
        on_true=["cn_apply", 0],
        on_false=["model_sparse", 0],
    )

    # Conditioning: FL2VA (t2v / i2v / flf2v) or Ref2VA (r2v). Encoding stays on standard Video VAE.
    stage = ST_ENCODE
    common = dict(
        clip=["clip", 0],
        vae=["vae", 0],
        prompt=R("prompt"),
        width=R("width"),
        height=R("height"),
        length=R("length"),
    )
    node(
        "i2v",
        "MiniMaxH3ImageToVideo",
        "T2V / I2V / First-Last Frame",
        first_frame=R("first_frame"),
        last_frame=R("last_frame"),
        **common,
    )
    refs: dict[str, Any] = {}
    refs.update({f"ref_images.ref_image_{i}": R(f"ref_image_{i}") for i in range(MAX_IMAGES)})
    refs.update({f"ref_videos.ref_video_{i}": R(f"ref_video_{i}") for i in range(MAX_REF_VIDEOS)})
    refs.update(
        {f"ref_video_audios.ref_video_audio_{i}": R(f"ref_video_audio_{i}") for i in range(MAX_REF_VIDEOS)}
    )
    refs.update({f"ref_audios.ref_audio_{i}": R(f"ref_audio_{i}") for i in range(MAX_REF_AUDIOS)})
    node(
        "r2v",
        "MiniMaxH3ReferenceToVideo",
        "Reference to Video",
        audio_vae=["audio_vae", 0],
        ref_image_size=R("ref_image_size"),
        **common,
        **refs,
    )
    node(
        "cond",
        "ComfySwitchNode",
        "Conditioning: r2v ? i2v",
        switch=R("use_ref"),
        on_true=["r2v", 0],
        on_false=["i2v", 0],
    )
    node(
        "latent",
        "ComfySwitchNode",
        "Latent: r2v ? i2v",
        switch=R("use_ref"),
        on_true=["r2v", 1],
        on_false=["i2v", 1],
    )

    # Pass-1 sampling: turbo -> euler (8 steps), full -> res_multistep (20 steps).
    stage = ST_SAMPLE
    node("noise", "RandomNoise", "Noise", noise_seed=R("seed"))
    node("sampler_turbo", "KSamplerSelect", "Sampler (Turbo: euler)", sampler_name="euler")
    node("sampler_full", "KSamplerSelect", "Sampler (Full: res_multistep)", sampler_name="res_multistep")
    node(
        "sampler",
        "ComfySwitchNode",
        "Sampler: turbo ? euler : res_multistep",
        switch=R("use_turbo"),
        on_true=["sampler_turbo", 0],
        on_false=["sampler_full", 0],
    )
    node(
        "scheduler",
        "BasicScheduler",
        "Scheduler",
        model=["model_final", 0],
        scheduler="simple",
        steps=R("steps"),
        denoise=1.0,
    )
    node(
        "guider",
        "BasicGuider",
        "Guider",
        model=["model_final", 0],
        conditioning=["cond", 0],
    )
    node(
        "sample",
        "SamplerCustomAdvanced",
        "Sample",
        noise=["noise", 0],
        guider=["guider", 0],
        sampler=["sampler", 0],
        sigmas=["scheduler", 0],
        latent_image=["latent", 0],
    )

    # Optional second pass: 3D latent 2x upscale, refine 3 steps with frozen pass-1 audio.
    stage = ST_UPSCALE
    loader(
        "upscale_model",
        "LatentUpscaleModelLoader",
        "H3 Latent Upscaler (3D conv)",
        "upscaler",
        "model_name",
        "潜空间放大模型",
    )
    node(
        "upscale",
        "MiniMaxH3LatentUpscaleWithModel",
        "Latent Upscale",
        model=["upscale_model", 0],
        samples=["sample", 0],
        width=R("up_width"),
        height=R("up_height"),
    )
    stage = ST_REFINE
    node(
        "i2v_up",
        "MiniMaxH3ImageToVideo",
        "T2V / I2V conditioning @ upscaled size",
        clip=["clip", 0],
        vae=["vae", 0],
        prompt=R("prompt"),
        width=R("up_width"),
        height=R("up_height"),
        length=R("length"),
        first_frame=R("first_frame"),
        last_frame=R("last_frame"),
    )
    node(
        "cond_up",
        "ComfySwitchNode",
        "Upscale conditioning: r2v ? i2v@up",
        switch=R("use_ref"),
        on_true=["r2v", 0],
        on_false=["i2v_up", 0],
    )
    node(
        "guider_up",
        "BasicGuider",
        "Upscale Guider",
        model=["model_final", 0],
        conditioning=["cond_up", 0],
    )
    node("sampler_up", "KSamplerSelect", "Upscale Sampler", sampler_name="euler")
    node("sigmas_up", "ManualSigmas", "Upscale Sigmas (3 steps)", sigmas=UPSCALE_SIGMAS)
    node("up_split", "LTXVSeparateAVLatent", "Split upscaled AV latent", av_latent=["upscale", 0])
    node("keep_mask", "SolidMask", "Zero mask = keep", value=0.0, width=8, height=8)
    node(
        "audio_keep",
        "SetLatentNoiseMask",
        "Freeze pass-1 audio",
        samples=["up_split", 1],
        mask=["keep_mask", 0],
    )
    node(
        "up_latent",
        "LTXVConcatAVLatent",
        "Upscaled video + frozen audio",
        video_latent=["upscale", 0],
        audio_latent=["audio_keep", 0],
    )
    node(
        "sample_up",
        "SamplerCustomAdvanced",
        "Upscale Pass",
        noise=["noise", 0],
        guider=["guider_up", 0],
        sampler=["sampler_up", 0],
        sigmas=["sigmas_up", 0],
        latent_image=["up_latent", 0],
    )
    node(
        "final_latent",
        "ComfySwitchNode",
        "Upscale ? pass 2 : pass 1",
        switch=R("use_upscale"),
        on_true=["sample_up", 0],
        on_false=["sample", 0],
    )

    # Decode video (lazy Sol-H3-VAE vs standard Video VAE) + audio, save MP4 (H.264).
    stage = ST_DECODE
    node(
        "decode_vae",
        "ComfySwitchNode",
        "Fast Decode ? Sol-H3-VAE : Video VAE",
        switch=R("use_fast_decode"),
        on_true=["sol_vae", 0],
        on_false=["vae", 0],
    )
    node("decode", "VAEDecode", "Decode Video", samples=["final_latent", 0], vae=["decode_vae", 0])
    node("decode_audio", "VAEDecodeAudio", "Decode Audio", samples=["final_latent", 0], vae=["audio_vae", 0])
    stage = ST_SAVE
    node("video", "CreateVideo", "Create Video", images=["decode", 0], audio=["decode_audio", 0], fps=24.0)
    node(
        "save",
        "SaveVideo",
        "Save Video",
        video=["video", 0],
        filename_prefix=R("filename_prefix"),
        format="mp4",
        **{"format.codec": "h264"},
    )
    return wf


def render() -> str:
    """The exact text of h3_auto_api.json."""
    return json.dumps(build(), ensure_ascii=False, indent=1) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0]) if args else WORKFLOW_PATH
    out.write_text(render(), encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
