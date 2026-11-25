"""Qwen-Image 2.1 router logic: text-to-image or reference edit, canvas, steps, seed.

No mode parameter: no image means text-to-image, one or more images mean reference edit (image 1
is the image being edited). Sizes follow the official Qwen-Image 2.1 templates of the pinned
comfyui-workflow-templates-json 0.1.143 (native 2K, multiples of 32, 25 euler steps).
Pure Python standard library at top level; media loading runs only inside ComfyUI.
"""

from __future__ import annotations

import os
from typing import Any, Callable

from .canvas import parse_aspect, size_for_pixels
from .media import MediaResolver, RouterError, load_image, split_specs

MAX_IMAGES = 10  # TextEncodeQwenImage21 takes up to 16; the official edit template exposes 10
ASPECT_NAMES = ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3")
# "Qwen Image 2.1 has native 2K (2048*2048) support ... Prefer multiples of 32." (t2i template note)
NATIVE_PIXELS = 2048 * 2048
GRID = 32
# Reference images are resized to about EDIT_RESOLUTION x EDIT_RESOLUTION pixels, the same 2K budget
# as text-to-image (TextEncodeQwenImage21.resolution, comfy_extras/nodes_qwen.py:124).
EDIT_RESOLUTION = 2048
DEFAULT_STEPS = 25  # KSampler of both official templates
MAX_STEPS = 100


def route(
    req: dict[str, Any],
    resolver: MediaResolver,
    rng_seed: int | None = None,
    *,
    image_loader: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """req: the entry node's values -> everything the unified image graph needs."""
    _load_image = image_loader or load_image
    specs = split_specs(req["images"])
    if len(specs) > MAX_IMAGES:
        raise RouterError(f"at most {MAX_IMAGES} images")
    aspect = req["aspect_ratio"]
    if aspect not in ASPECT_NAMES:
        raise RouterError(f"unknown aspect_ratio {aspect!r}, expected one of {list(ASPECT_NAMES)}")
    steps = int(req["steps"])
    if not 0 <= steps <= MAX_STEPS:
        raise RouterError(f"steps must be between 0 (auto) and {MAX_STEPS}")
    steps = steps or DEFAULT_STEPS
    seed = int(req["seed"])
    if seed < 0:
        seed = int.from_bytes(os.urandom(6), "big") if rng_seed is None else rng_seed

    width, height = size_for_pixels(*parse_aspect(aspect), NATIVE_PIXELS, GRID)
    images = [_load_image(resolver.resolve(s)) for s in specs]
    use_edit = bool(images)
    use_enhance = bool(req["enhance"])
    use_upscale = bool(req["upscale_4k"])
    mode = "edit" if use_edit else "t2i"
    info = {
        "mode": mode,
        "images": len(images),
        "width": None if use_edit else width,
        "height": None if use_edit else height,
        "steps": steps,
        "seed": seed,
        "enhance": use_enhance,
        "upscale_4k": use_upscale,
    }
    return {
        "use_edit": use_edit,
        "use_enhance": use_enhance,
        "use_upscale": use_upscale,
        "prompt": req["prompt"],
        "width": width,
        "height": height,
        "steps": steps,
        "seed": seed,
        "filename_prefix": f"QwenImage/{mode}{'_4k' if use_upscale else ''}",
        "images": images,
        "info": info,
    }
