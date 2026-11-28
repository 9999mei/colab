"""TEST-ONLY ComfyUI custom node pack: stand-ins for the heavy nodes of the unified Qwen-Image graph.

Loaded ONLY into a throwaway `--base-directory` under `.pp/tmp/` next to the real `colab_routers`, so
the real `qwen_image_auto_api.json` runs on a CPU ComfyUI without ~50 GB of weights. Each stand-in
subclasses the real node (same inputs, same validation) and only replaces its execution; every call is
recorded (QWEN_IMAGE_FAKE_LOG). Kept REAL: QwenImageRouter (PIL loading, routing, canvas and mask
arithmetic), ComfySwitchNode (lazy branch pruning), EmptyLatentImage, SetLatentNoiseMask, ImageCompositeMasked,
ResizeImageMaskNode, SaveImage (real PNG). Stand-ins: UNETLoader, CLIPLoader, VAELoader, QwenImage21Cache,
TextGenerateV2, TextEncodeQwenImage21, KSampler, VAEEncode, VAEDecode, VAEEncodeTiled, VAEDecodeTiled,
SeedVR2Preprocess, SeedVR2Conditioning, SeedVR2PostProcessing.
Sizes are kept as the real chain keeps them, so the saved picture has the real size: latents are the model's
(64 channels at 1/16; an empty one is brought to that format as KSampler does), the VAE decodes at 16x, and the
SeedVR2 post-processing returns the size of the resized input it is given (the real one crops to it).
Never bundle or install this module on a VM.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch

import nodes
from comfy_api.latest import io

_LOG_ENV = "QWEN_IMAGE_FAKE_LOG"
# Qwen-Image 2.1 latents: channels and spatial ratio (comfy/latent_formats.py QwenImage21).
LATENT_CHANNELS, LATENT_RATIO = 64, 16
RESTORED = (96, 128)  # what the stand-in SeedVR2 decode gives; the post-processing crops it to the resized input


def _describe(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return f"tensor{list(val.shape)}"
    if isinstance(val, dict) and "samples" in val:
        noise_mask = f"+noise_mask{list(val['noise_mask'].shape)}" if "noise_mask" in val else ""
        return f"latent{list(val['samples'].shape)}{noise_mask}"
    if isinstance(val, dict):
        return {k: _describe(v) for k, v in val.items()}
    return val


def _record(name: str, kw: dict[str, Any]) -> None:
    path = os.environ.get(_LOG_ENV, "").strip()
    if not path:
        raise RuntimeError(f"{_LOG_ENV} must be set for fake_qwen_image_stand_ins")
    line = json.dumps({"node": name, "inputs": {k: _describe(v) for k, v in kw.items()}}, default=str, ensure_ascii=False)
    with open(path, "a", encoding="utf-8") as fp:
        fp.write(line + "\n")


def _images(kw: dict[str, Any]) -> list[Any]:
    group = kw.get("images") or {}
    return [v for v in group.values() if v is not None] if isinstance(group, dict) else []


def _pixel(image: Any, y: int, x: int) -> list[int]:
    return [round(float(v) * 255) for v in image[0, y, x]]


def _encode(kw: dict[str, Any]) -> tuple[Any, ...]:
    refs = _images(kw)
    if refs:  # what the model sees of image 1 at two corners (in a repaint, the painted part is blanked)
        _record("TextEncodeQwenImage21.image_1", {"top_left": _pixel(refs[0], 0, 0), "bottom_left": _pixel(refs[0], -1, 0)})
    if refs:  # the edit canvas follows image 1 at the requested pixel budget, on the 32 grid
        h, w = refs[0].shape[1], refs[0].shape[2]
        res = kw.get("resolution") or 0
        if res:
            ratio = w / h
            w, h = round((res * res * ratio) ** 0.5 / 32) * 32, round((res * res / ratio) ** 0.5 / 32) * 32
    else:
        h = w = kw.get("resolution") or 1024
    return (f"POS[{kw['prompt']}|refs={len(refs)}]", "NEG", _latent(h, w))


def _latent(height: int, width: int) -> dict[str, Any]:
    """A Qwen-Image latent of a picture of this size."""
    return {"samples": torch.zeros([1, LATENT_CHANNELS, height // LATENT_RATIO, width // LATENT_RATIO])}


def _sample(kw: dict[str, Any]) -> tuple[Any, ...]:
    """The latent as the real KSampler returns it: an empty one (EmptyLatentImage notes its own ratio) is first
    brought to the model's format (nodes.common_ksampler -> comfy.sample.fix_empty_latent_channels)."""
    latent = dict(kw["latent_image"])
    ratio = latent.pop("downscale_ratio_spacial", None)
    if ratio is not None:
        h, w = latent["samples"].shape[-2:]
        latent["samples"] = _latent(h * ratio, w * ratio)["samples"]
    return (latent,)


def _decode(kw: dict[str, Any]) -> tuple[Any, ...]:
    h, w = kw["samples"]["samples"].shape[-2:]
    return (torch.full((1, h * LATENT_RATIO, w * LATENT_RATIO, 3), 0.5),)


OUTPUTS: dict[str, Any] = {
    "UNETLoader": lambda kw: (f"UNET({kw['unet_name']})",),
    "CLIPLoader": lambda kw: (f"CLIP({kw['clip_name']},{kw['type']})",),
    "VAELoader": lambda kw: (f"VAE({kw['vae_name']})",),
    "QwenImage21Cache": lambda kw: (f"CACHE<-{kw['model']}",),
    "TextGenerateV2": lambda kw: (f"ENHANCED({kw['prompt']}|images={len(_images(kw))})", "thinking"),
    "TextEncodeQwenImage21": _encode,
    "KSampler": _sample,
    "VAEEncode": lambda kw: (_latent(kw["pixels"].shape[1], kw["pixels"].shape[2]),),
    "VAEDecode": _decode,
    "VAEEncodeTiled": lambda kw: ({"samples": torch.zeros([1, 16, 4, 4])},),
    "VAEDecodeTiled": lambda kw: (torch.full((1, *RESTORED, 3), 0.25),),
    "SeedVR2Preprocess": lambda kw: (kw["resized_images"],),
    "SeedVR2Conditioning": lambda kw: ("SEEDVR2_POS", "SEEDVR2_NEG"),
    "SeedVR2PostProcessing": lambda kw: (torch.full_like(kw["original_resized_images"], 0.25),),
}


def _stand_in(name: str) -> Any:
    real = nodes.NODE_CLASS_MAPPINGS[name]
    make = OUTPUTS[name]
    if isinstance(real, type) and issubclass(real, io.ComfyNode):

        def execute(cls, **kw):
            _record(name, kw)
            return io.NodeOutput(*make(kw))

        return type("StandIn" + name, (real,), {"execute": classmethod(execute)})

    def run(self, **kw):
        _record(name, kw)
        return make(kw)

    return type("StandIn" + name, (real,), {real.FUNCTION: run})


MISSING = [name for name in OUTPUTS if name not in nodes.NODE_CLASS_MAPPINGS]
for _name in OUTPUTS:
    if _name in nodes.NODE_CLASS_MAPPINGS:
        nodes.NODE_CLASS_MAPPINGS[_name] = _stand_in(_name)
# The test reads this first line to know the pack loaded and replaced every node it lists.
_record("__loaded__", {"missing": MISSING})

NODE_CLASS_MAPPINGS: dict[str, Any] = {}
