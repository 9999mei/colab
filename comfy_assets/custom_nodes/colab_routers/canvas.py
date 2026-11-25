"""Aspect and size arithmetic both routers use (pure Python standard library)."""

from __future__ import annotations

import math


class CanvasError(ValueError):
    """Raised on an aspect ratio that is not "W:H" with positive integers."""


def parse_aspect(name: str) -> tuple[int, int]:
    """"16:9" -> (16, 9)."""
    w, sep, h = name.partition(":")
    if not sep or not w.isdigit() or not h.isdigit() or int(w) == 0 or int(h) == 0:
        raise CanvasError(f"aspect ratio must look like 16:9, got {name!r}")
    return int(w), int(h)


def round_to_grid(x: float, multiple: int) -> int:
    """Nearest multiple of `multiple`, at least one multiple."""
    return max(multiple, int(round(x / multiple)) * multiple)


def size_for_pixels(w_ratio: int, h_ratio: int, total_pixels: float, multiple: int) -> tuple[int, int]:
    """(width, height) with the given aspect and pixel budget, each edge on the `multiple` grid.

    The arithmetic of ComfyUI's ResolutionSelector (comfy_extras/nodes_resolution.py:80-86 at the
    pinned commit), which the official Qwen-Image 2.1 text-to-image template uses for its size.
    """
    scale = math.sqrt(total_pixels / (w_ratio * h_ratio))
    return round_to_grid(w_ratio * scale, multiple), round_to_grid(h_ratio * scale, multiple)
