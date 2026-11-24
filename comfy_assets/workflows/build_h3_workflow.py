"""Generate h3_auto_api.json, the unified MiniMax H3 API workflow (Decision #18).

Router output indices come directly from `h3_router.OUTPUT_INDEX`, so links cannot drift.
All 11 model filenames match `models.json`'s `minimax-h3` entry 1:1.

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

from comfy_assets.custom_nodes.h3_router import OUTPUT_INDEX  # noqa: E402
from comfy_assets.custom_nodes.h3_router.router import (  # noqa: E402
    MAX_IMAGES,
    MAX_REF_AUDIOS,
    MAX_REF_VIDEOS,
)

MODELS: dict[str, str] = {
    "text_encoder": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    "video_vae": "minimax_h3_video_vae_int8_convrot.safetensors",
    "sol_vae": "minimax_h3_sol_vae_int8_convrot.safetensors",
    "audio_vae": "minimax_h3_audio_vae_fp32.safetensors",
    "unet_fl2va": "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "unet_ref2va": "minimax_h3_ref2va_pruned_int8_convrot.safetensors",
    "lora_fl2va": "minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
    "lora_ref2va": "minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
    "controlnet": "minimax_h3_fun_controlnet_union_2.0_pruned_int8_convrot.safetensors",
    "depth": "depth_anything_3_mono_large.safetensors",
    "upscaler": "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors",
}

# Second-pass 3-step schedule after 3D latent upscale.
UPSCALE_SIGMAS = "0.9035, 0.6316, 0.3158, 0.0000"


def R(name: str) -> list[Any]:
    return ["router", OUTPUT_INDEX[name]]


def build() -> dict[str, Any]:
    wf: dict[str, Any] = {}

    def node(nid: str, cls: str, title: str, **inputs: Any) -> None:
        wf[nid] = {"class_type": cls, "_meta": {"title": title}, "inputs": inputs}

    node(
        "router",
        "H3AutoRouter",
        "H3 Auto Router (API 参数都在这里)",
        prompt="",
        mode="auto",
        images="",
        ref_videos="",
        ref_audios="",
        control_video="",
        control_type="depth",
        seconds=0.0,
        aspect_ratio="auto",
        megapixels=1.04,
        upscale=1.0,
        turbo=True,
        sparse_attn=True,
        fast_decode=True,
        steps=0,
        shift=0.0,
        seed=-1,
    )

    # Shared loaders (sol_vae is lazy-gated exclusively into final VAEDecode).
    node(
        "clip",
        "CLIPLoader",
        "Text Encoder (Qwen3-VL 32B)",
        clip_name=MODELS["text_encoder"],
        type="minimax",
        device="default",
    )
    node("vae", "VAELoader", "Video VAE", vae_name=MODELS["video_vae"])
    node("sol_vae", "VAELoader", "Sol-H3-VAE (Fast Decode)", vae_name=MODELS["sol_vae"])
    node("audio_vae", "VAELoader", "Audio VAE", vae_name=MODELS["audio_vae"])

    # Two diffusion branches; lazy switch loads only the chosen branch.
    for b in ("fl2va", "ref2va"):
        node(
            "unet_" + b,
            "UNETLoader",
            "Diffusion " + b.upper(),
            unet_name=MODELS["unet_" + b],
            weight_dtype="default",
        )
        node(
            "lora_" + b,
            "LoraLoaderModelOnly",
            "Turbo LoRA " + b.upper(),
            model=["unet_" + b, 0],
            lora_name=MODELS["lora_" + b],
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
    node(
        "da3_model",
        "LoadDA3Model",
        "Depth Anything 3",
        model_name=MODELS["depth"],
        weight_dtype="default",
    )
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
    node("cn_patch", "ModelPatchLoader", "Fun ControlNet Union 2.0", name=MODELS["controlnet"])
    node(
        "cn_apply",
        "MiniMaxH3FunControlNetApply",
        "Apply Fun ControlNet",
        model=["model_sparse", 0],
        model_patch=["cn_patch", 0],
        vae=["vae", 0],
        strength=1.0,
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
        ref_image_size="match",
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
    node(
        "upscale_model",
        "LatentUpscaleModelLoader",
        "H3 Latent Upscaler (3D conv)",
        model_name=MODELS["upscaler"],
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


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0]) if args else Path(__file__).resolve().with_name("h3_auto_api.json")
    out.write_text(json.dumps(build(), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
