"""ComfyUI node: H3 Auto Router.

One node holds every API parameter of the unified MiniMax H3 workflow. It reads the request
(prompt + media), picks t2v / i2v / flf2v / r2v (+ optional control video), loads the media,
and outputs everything the graph needs. Lazy ComfySwitchNode gates ensure only the chosen
branch, sampler, sparse-attention patch, and decode VAE run.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os

from .router import (
    ASPECTS,
    CONTROL_TYPES,
    MAX_IMAGES,
    MAX_REF_AUDIOS,
    MAX_REF_VIDEOS,
    MAX_UPSCALE,
    MODES,
    MediaResolver,
    RouterError,
    route,
    split_specs,
)

log = logging.getLogger("h3_router")

# (name, type, key in route() output). Index order is the link index used by the API workflow.
OUTPUTS = [
    ("use_ref", "BOOLEAN", "use_ref"),
    ("use_control", "BOOLEAN", "use_control"),
    ("ctrl_depth", "BOOLEAN", "ctrl_depth"),
    ("use_upscale", "BOOLEAN", "use_upscale"),
    ("use_turbo", "BOOLEAN", "use_turbo"),
    ("use_sparse_attn", "BOOLEAN", "use_sparse_attn"),
    ("use_fast_decode", "BOOLEAN", "use_fast_decode"),
    ("prompt", "STRING", "prompt"),
    ("width", "INT", "width"),
    ("height", "INT", "height"),
    ("length", "INT", "length"),
    ("up_width", "INT", "up_width"),
    ("up_height", "INT", "up_height"),
    ("steps", "INT", "steps"),
    ("shift", "FLOAT", "shift"),
    ("lora_strength", "FLOAT", "lora_strength"),
    ("seed", "INT", "seed"),
    ("filename_prefix", "STRING", "filename_prefix"),
    ("first_frame", "IMAGE", "first_frame"),
    ("last_frame", "IMAGE", "last_frame"),
    ("control_video", "IMAGE", "control_video"),
]
OUTPUTS += [(f"ref_image_{i}", "IMAGE", ("ref_images", i)) for i in range(MAX_IMAGES)]
OUTPUTS += [(f"ref_video_{i}", "IMAGE", ("ref_videos", i)) for i in range(MAX_REF_VIDEOS)]
OUTPUTS += [(f"ref_video_audio_{i}", "AUDIO", ("ref_video_audios", i)) for i in range(MAX_REF_VIDEOS)]
OUTPUTS += [(f"ref_audio_{i}", "AUDIO", ("ref_audios", i)) for i in range(MAX_REF_AUDIOS)]
OUTPUT_INDEX = {name: i for i, (name, _, _) in enumerate(OUTPUTS)}


def _pick(result, key):
    if isinstance(key, tuple):
        items = result[key[0]]
        return items[key[1]] if key[1] < len(items) else None
    return result[key]


class H3AutoRouter:
    CATEGORY = "MiniMax H3"
    FUNCTION = "run"
    DESCRIPTION = (
        "Auto-classifies a MiniMax H3 request into t2v / i2v / flf2v / r2v (+ control video) "
        "and loads its media. Media fields take ComfyUI input file names, http(s) URLs, or "
        "data: URIs, one per line or as a JSON array."
    )
    RETURN_TYPES = tuple(t for _, t, _ in OUTPUTS)
    RETURN_NAMES = tuple(n for n, _, _ in OUTPUTS)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "mode": (
                    list(MODES),
                    {
                        "default": "auto",
                        "tooltip": (
                            "auto: refs/>=3 images/<Picture N> in prompt -> r2v; "
                            "2 images -> flf2v; 1 -> i2v; none -> t2v"
                        ),
                    },
                ),
                "images": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "i2v: first frame; flf2v: first + last frame; r2v: up to 9 reference images",
                    },
                ),
                "ref_videos": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "r2v: up to 3 reference videos (their audio is used too)",
                    },
                ),
                "ref_audios": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "tooltip": "r2v: up to 3 reference audio files",
                    },
                ),
                "control_video": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "optional structure/motion video, e.g. a white-model (clay) render",
                    },
                ),
                "control_type": (
                    list(CONTROL_TYPES),
                    {
                        "default": "depth",
                        "tooltip": (
                            "depth: Depth Anything 3 on the control video; gray: grayscale video; "
                            "canny: chunked edges; raw: precomputed control pass"
                        ),
                    },
                ),
                "seconds": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 15.0,
                        "step": 0.5,
                        "tooltip": "0 = auto (control video length, else 5 s). Snapped to 17k+5 grid, 5-15 s",
                    },
                ),
                "aspect_ratio": (
                    list(ASPECTS),
                    {
                        "default": "auto",
                        "tooltip": "auto: first frame / control video aspect, else 16:9",
                    },
                ),
                "megapixels": (
                    "FLOAT",
                    {
                        "default": 1.04,
                        "min": 0.25,
                        "max": 1.04,
                        "step": 0.01,
                        "tooltip": "1.04 = native 768p canvas; lower for faster drafts",
                    },
                ),
                "upscale": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": MAX_UPSCALE,
                        "step": 0.25,
                        "tooltip": (
                            "1 = off. >1: generate smaller, upscale 3D latent (MiniMax H3 latent upscaler), "
                            "refine 3 steps with frozen pass-1 audio (2x @ 16:9 -> 1920x1088)"
                        ),
                    },
                ),
                "turbo": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "LightX2V 8-step 768p turbo LoRA (euler, shift 12/3) vs 20 full steps (res_multistep)",
                    },
                ),
                "sparse_attn": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "ComfyUI native BlockSparseAttention (sol-attn, tau=1.3, start=0.2)",
                    },
                ),
                "fast_decode": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Sol-H3-VAE (int8_convrot) for final VAEDecode only; encoding stays on Video VAE",
                    },
                ),
                "steps": (
                    "INT",
                    {"default": 0, "min": 0, "max": 100, "tooltip": "0 = auto from branch and turbo"},
                ),
                "shift": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "video sigma shift, 0 = auto"},
                ),
                "seed": (
                    "INT",
                    {"default": -1, "min": -1, "max": 2**53, "tooltip": "-1 = random every run"},
                ),
            }
        }

    @classmethod
    def IS_CHANGED(cls, seed, images, ref_videos, ref_audios, control_video, **kwargs):
        del kwargs
        if seed < 0:
            return float("nan")  # never equal -> re-run with a fresh seed
        import folder_paths

        h = hashlib.sha256()
        input_dir = folder_paths.get_input_directory()
        specs = (
            split_specs(images)
            + split_specs(ref_videos)
            + split_specs(ref_audios)
            + split_specs(control_video)
        )
        for spec in specs:
            h.update(spec[:256].encode())
            path = os.path.join(input_dir, spec)
            if not spec.startswith(("http://", "https://", "data:")) and os.path.isfile(path):
                st = os.stat(path)
                h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
        return h.hexdigest()

    def run(self, **req):
        import folder_paths

        resolver = MediaResolver(
            folder_paths.get_input_directory(),
            allow_urls=os.environ.get("H3_ROUTER_ALLOW_URLS", "1") != "0",
        )
        try:
            result = route(req, resolver)
        except RouterError as exc:
            raise ValueError("[H3 Auto Router] " + str(exc)) from None
        info = result["info"]
        log.info("H3 route: %s", json.dumps(info, ensure_ascii=False))
        values = tuple(_pick(result, key) for _, _, key in OUTPUTS)
        return {"ui": {"h3_route": [info]}, "result": values}


NODE_CLASS_MAPPINGS = {"H3AutoRouter": H3AutoRouter}
NODE_DISPLAY_NAME_MAPPINGS = {"H3AutoRouter": "H3 Auto Router (自动分类)"}
