"""Qwen-Image 2.1 router logic: the mode, the canvas, steps, seed.

No mode parameter for the kind of job: the images and the reference mode decide it.
  t2i        no images: text to image, the aspect at native 2K
  edit       images, ref_mode "edit", no mask: image 1 is edited, the picture follows its size
  inpaint    images, ref_mode "edit", a mask: only the masked part of image 1 is repainted; the model is given
             image 1 with that part blanked (media.blank_masked), so the prompt alone says what goes there
  reference  images, ref_mode "reference": every image is a reference for a new picture at the aspect

Some params have no effect in a mode (IGNORED); they are treated as absent, never as an error: a mask without
images, or beside the reference mode, is dropped (it is not even read, nor counted), and the aspect does not
matter while a picture follows image 1. `describe` is the one function that decides all this, and whether image 1 is
the base (CANVAS_MODES); `route` runs it and the manager's preview calls it with the same values. Its size is that
of the saved picture: the sampled one, or, with 4K on, that size times UPSCALE_FACTOR. Sizes follow the official
Qwen-Image 2.1 templates of the pinned comfyui-workflow-templates-json 0.1.143 (native 2K, multiples of 32, 25 euler
steps).
Pure Python standard library at top level; the pixel work (media.py) runs only inside ComfyUI.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

from . import media
from .canvas import parse_aspect, round_to_grid, size_for_pixels
from .media import MediaResolver, RouterError, split_specs

MAX_IMAGES = 10  # TextEncodeQwenImage21 takes up to 16; the official edit template exposes 10
MAX_MASKS = 1
ASPECT_NAMES = ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3")
DEFAULT_ASPECT = "16:9"
REF_MODES = ("edit", "reference")
DEFAULT_REF_MODE = "edit"
MODE_LABELS = {"t2i": "文生图", "edit": "编辑", "inpaint": "局部重绘", "reference": "参考生成"}
# The modes in which image 1 is the canvas: the picture follows it and what is not edited stays (the base image).
CANVAS_MODES = ("edit", "inpaint")
# The params of the entry node that have no effect in each mode.
IGNORED = {
    "t2i": ["ref_mode", "mask"],
    "edit": ["aspect_ratio"],
    "inpaint": ["aspect_ratio"],
    "reference": ["mask"],
}
# "Qwen Image 2.1 has native 2K (2048*2048) support ... Prefer multiples of 32." (t2i template note)
NATIVE_PIXELS = 2048 * 2048
GRID = 32
# Reference images are resized to about EDIT_RESOLUTION x EDIT_RESOLUTION pixels, the same 2K budget
# as text-to-image (TextEncodeQwenImage21.resolution, comfy_extras/nodes_qwen.py:124).
EDIT_RESOLUTION = 2048
DEFAULT_STEPS = 25  # KSampler of both official templates
# The 4K step (SeedVR2 template): ResizeImageMaskNode "scale by multiplier" rounds each side times this
# (comfy_extras/nodes_post_processing.py:291-295) and SeedVR2PostProcessing crops its restore back to that size.
UPSCALE_FACTOR = 2.0
MAX_STEPS = 100
# The mask is drawn on image 1 at its own size: its shape must match image 1's within this share.
MASK_ASPECT_TOLERANCE = 0.02


@dataclass(frozen=True)
class ImageOps:
    """The pixel work `route` needs; the real one needs torch and PIL, so tests hand in their own."""

    load_image: Callable[[str], Any] = media.load_image
    load_mask: Callable[[str], Any] = media.load_mask
    fit_canvas: Callable[[Any, int, int], Any] = media.fit_canvas
    fit_mask: Callable[[Any, int, int], Any] = media.fit_mask
    blank_masked: Callable[[Any, Any], Any] = media.blank_masked


def edit_size(width: int, height: int) -> tuple[int, int]:
    """The size TextEncodeQwenImage21 gives the first reference image at EDIT_RESOLUTION (nodes_qwen.py:158-164):
    about EDIT_RESOLUTION squared pixels at image 1's shape, each side a multiple of 32, at least 32."""
    if width <= 0 or height <= 0:
        raise RouterError(f"image size must be positive, got {width}x{height}")
    ratio = width / height
    return (
        round_to_grid(math.sqrt(EDIT_RESOLUTION * EDIT_RESOLUTION * ratio), GRID),
        round_to_grid(math.sqrt(EDIT_RESOLUTION * EDIT_RESOLUTION / ratio), GRID),
    )


@dataclass(frozen=True)
class Plan:
    """What the request asks for, checked: the specs, the reference mode, the aspect, the resulting mode, and
    whether the picture is upscaled."""

    images: list[str]
    masks: list[str]  # empty unless the mask is used (inpaint)
    ref_mode: str
    aspect: str
    mode: str
    upscale: bool


def plan(req: Mapping[str, Any]) -> Plan:
    """Check the images, reference mode, mask, and aspect; the mode follows from them. A mask counts only when
    image 1 is edited: beside no image, or beside the reference mode, it is ignored, so it is not read either."""
    images = split_specs(req.get("images"))
    ref_mode = req.get("ref_mode", DEFAULT_REF_MODE)
    aspect = req.get("aspect_ratio", DEFAULT_ASPECT)
    if len(images) > MAX_IMAGES:
        raise RouterError(f"at most {MAX_IMAGES} images")
    if ref_mode not in REF_MODES:
        raise RouterError(f"unknown ref_mode {ref_mode!r}, expected one of {list(REF_MODES)}")
    if aspect not in ASPECT_NAMES:
        raise RouterError(f"unknown aspect_ratio {aspect!r}, expected one of {list(ASPECT_NAMES)}")
    masks: list[str] = []
    if not images:
        mode = "t2i"
    elif ref_mode == "reference":
        mode = "reference"
    else:
        masks = split_specs(req.get("mask"))
        if len(masks) > MAX_MASKS:
            raise RouterError(f"at most {MAX_MASKS} mask")
        mode = "inpaint" if masks else "edit"
    return Plan(images, masks, ref_mode, aspect, mode, upscale=bool(req.get("upscale_4k")))


def _sampled_size(p: Plan, media_sizes: Mapping[str, Sequence[tuple[int, int]]] | None) -> tuple[int | None, int | None]:
    """The size the sampler makes: image 1's edit size while it is edited (None while that is not known), else the
    aspect at native 2K."""
    if p.mode in CANVAS_MODES:
        sizes = (media_sizes or {}).get("images") or []
        return edit_size(*sizes[0]) if sizes else (None, None)
    return size_for_pixels(*parse_aspect(p.aspect), NATIVE_PIXELS, GRID)


def _summary(p: Plan, width: int | None, height: int | None) -> str:
    """「局部重绘 · 画面 1664×1248 跟随图1 · 图2–图3 作参考」"""
    size = f"{width}×{height}" if width is not None else "—"
    parts = [MODE_LABELS[p.mode]]
    if p.mode in CANVAS_MODES:
        parts.append(f"画面 {size} 跟随图1")
        refs = len(p.images) - 1
        if refs:
            parts.append("图2 作参考" if refs == 1 else f"图2–图{refs + 1} 作参考")
    else:
        parts.append(f"画面 {size}（{p.aspect}）")
        if p.mode == "reference":
            parts.append(f"参考 {len(p.images)} 张")
    return " · ".join(parts)


def describe(
    req: Mapping[str, Any], media_sizes: Mapping[str, Sequence[tuple[int, int]]] | None = None
) -> dict[str, Any]:
    """The mode of a request and the size of its saved picture.

    `req` holds the entry node's values (images and mask as the node reads them: the encoded list);
    `media_sizes` maps a media input to the (width, height) of each of its items. The picture follows
    image 1 in edit and inpaint (width and height are None while its size is not known); in t2i and
    reference it is the aspect at native 2K; with 4K on, that size times UPSCALE_FACTOR. `ignored` names the
    params that have no effect in the mode; `base` names the image param whose first item is the canvas (the base
    image), None in a mode without one.
    """
    p = plan(req)
    width, height = _sampled_size(p, media_sizes)
    if p.upscale and width is not None and height is not None:
        width, height = round(width * UPSCALE_FACTOR), round(height * UPSCALE_FACTOR)
    return {
        "mode": p.mode,
        "mode_label": MODE_LABELS[p.mode],
        "width": width,
        "height": height,
        "summary": _summary(p, width, height),
        "ignored": list(IGNORED[p.mode]),
        "base": "images" if p.mode in CANVAS_MODES else None,
    }


def _check_mask_shape(image_size: tuple[int, int], mask_size: tuple[int, int]) -> None:
    image_ratio, mask_ratio = image_size[0] / image_size[1], mask_size[0] / mask_size[1]
    if abs(mask_ratio / image_ratio - 1.0) > MASK_ASPECT_TOLERANCE:
        raise RouterError(
            f"the mask is {mask_size[0]}x{mask_size[1]} but image 1 is {image_size[0]}x{image_size[1]}: "
            f"draw the mask on image 1 (same shape, within {MASK_ASPECT_TOLERANCE:.0%})"
        )


def route(
    req: dict[str, Any],
    resolver: MediaResolver,
    rng_seed: int | None = None,
    *,
    ops: ImageOps | None = None,
) -> dict[str, Any]:
    """req: the entry node's values -> everything the unified image graph needs."""
    ops = ops or ImageOps()
    p = plan(req)
    steps = int(req["steps"])
    if not 0 <= steps <= MAX_STEPS:
        raise RouterError(f"steps must be between 0 (auto) and {MAX_STEPS}")
    steps = steps or DEFAULT_STEPS
    seed = int(req["seed"])
    if seed < 0:
        seed = int.from_bytes(os.urandom(6), "big") if rng_seed is None else rng_seed

    images = [ops.load_image(resolver.resolve(s)) for s in p.images]
    mask = ops.load_mask(resolver.resolve(p.masks[0])) if p.mode == "inpaint" else None  # an ignored mask is not read
    sizes = {"images": [media.size_of(i) for i in images]}
    if mask is not None:
        _check_mask_shape(sizes["images"][0], media.size_of(mask))
    shape = describe(req, sizes)

    use_mask = p.mode == "inpaint"
    canvas = canvas_mask = None
    if use_mask:
        sampled = _sampled_size(p, sizes)
        canvas = ops.fit_canvas(images[0], *sampled)
        canvas_mask = ops.fit_mask(mask, *sampled)
        images = [ops.blank_masked(canvas, canvas_mask), *images[1:]]  # what the model sees of image 1
    use_upscale = p.upscale
    use_enhance = bool(req["enhance"])
    native = size_for_pixels(*parse_aspect(p.aspect), NATIVE_PIXELS, GRID)
    info = {
        "mode": p.mode,
        "images": len(images),
        "width": shape["width"],
        "height": shape["height"],
        "steps": steps,
        "seed": seed,
        "enhance": use_enhance,
        "upscale_4k": use_upscale,
        "mask": use_mask,
    }
    return {
        "use_edit": bool(images),
        "use_enhance": use_enhance,
        "use_upscale": use_upscale,
        "prompt": req["prompt"],
        "width": native[0],
        "height": native[1],
        "steps": steps,
        "seed": seed,
        "filename_prefix": f"QwenImage/{p.mode}{'_4k' if use_upscale else ''}",
        "use_canvas": p.mode in CANVAS_MODES,
        "use_mask": use_mask,
        "canvas": canvas,
        "mask": canvas_mask,
        "images": images,
        "info": info,
    }
