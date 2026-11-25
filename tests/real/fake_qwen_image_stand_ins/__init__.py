"""TEST-ONLY ComfyUI custom node pack: stand-ins for the heavy nodes of the unified Qwen-Image graph.

Loaded ONLY into a throwaway `--base-directory` under `.pp/tmp/` next to the real `colab_routers`, so
the real `qwen_image_auto_api.json` runs on a CPU ComfyUI without ~50 GB of weights. Each stand-in
subclasses the real node (same inputs, same validation) and only replaces its execution; every call is
recorded (QWEN_IMAGE_FAKE_LOG). Kept REAL: QwenImageRouter (PIL loading, routing, canvas arithmetic),
ComfySwitchNode (lazy branch pruning), EmptyLatentImage, ResizeImageMaskNode, SaveImage (real PNG).
Stand-ins: UNETLoader, CLIPLoader, VAELoader, QwenImage21Cache, TextGenerateV2, TextEncodeQwenImage21,
KSampler, VAEDecode, VAEEncodeTiled, VAEDecodeTiled, SeedVR2Preprocess, SeedVR2Conditioning,
SeedVR2PostProcessing. Never bundle or install this module on a VM.
"""

from __future__ import annotations

import json
import os
from typing import Any

import torch

import nodes
from comfy_api.latest import io

_LOG_ENV = "QWEN_IMAGE_FAKE_LOG"
DECODED = (48, 64)  # height, width of what the stand-in VAE decodes to
RESTORED = (96, 128)  # what the stand-in SeedVR2 restores to (2x, as the real chain would)


def _describe(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return f"tensor{list(val.shape)}"
    if isinstance(val, dict) and "samples" in val:
        return f"latent{list(val['samples'].shape)}"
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


def _encode(kw: dict[str, Any]) -> tuple[Any, ...]:
    refs = _images(kw)
    if refs:  # the edit canvas follows image 1 at the requested pixel budget, on the 32 grid
        h, w = refs[0].shape[1], refs[0].shape[2]
        res = kw.get("resolution") or 0
        if res:
            ratio = w / h
            w, h = round((res * res * ratio) ** 0.5 / 32) * 32, round((res * res / ratio) ** 0.5 / 32) * 32
    else:
        h = w = kw.get("resolution") or 1024
    latent = {"samples": torch.zeros([1, 64, h // 16, w // 16])}
    return (f"POS[{kw['prompt']}|refs={len(refs)}]", "NEG", latent)


OUTPUTS: dict[str, Any] = {
    "UNETLoader": lambda kw: (f"UNET({kw['unet_name']})",),
    "CLIPLoader": lambda kw: (f"CLIP({kw['clip_name']},{kw['type']})",),
    "VAELoader": lambda kw: (f"VAE({kw['vae_name']})",),
    "QwenImage21Cache": lambda kw: (f"CACHE<-{kw['model']}",),
    "TextGenerateV2": lambda kw: (f"ENHANCED({kw['prompt']}|images={len(_images(kw))})", "thinking"),
    "TextEncodeQwenImage21": _encode,
    "KSampler": lambda kw: (kw["latent_image"],),
    "VAEDecode": lambda kw: (torch.full((1, *DECODED, 3), 0.5),),
    "VAEEncodeTiled": lambda kw: ({"samples": torch.zeros([1, 16, 4, 4])},),
    "VAEDecodeTiled": lambda kw: (torch.full((1, *RESTORED, 3), 0.25),),
    "SeedVR2Preprocess": lambda kw: (kw["resized_images"],),
    "SeedVR2Conditioning": lambda kw: ("SEEDVR2_POS", "SEEDVR2_NEG"),
    "SeedVR2PostProcessing": lambda kw: (kw["images"],),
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
