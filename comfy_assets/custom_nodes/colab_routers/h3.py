"""MiniMax H3 router logic: decide the task from the request, plan canvas, frames, and sampling.

Pure Python standard library at top level so unit tests and workflow generation run without
heavy GPU/media dependencies; media loading lives in `media.py` and runs only inside ComfyUI.
"""

from __future__ import annotations

import math
import os
import re
from typing import Any, Callable

from .canvas import parse_aspect, round_to_grid
from .media import (
    MediaResolver,
    RouterError,
    load_audio,
    load_image,
    load_video_frames,
    split_specs,
)

FPS = 24
CANVAS_MULTIPLE = 32
BASE_SHORT_EDGE = 768
MAX_PIXELS = 768 * 1344            # H3 native canvas cap
MAX_UPSCALED_PIXELS = 1920 * 1088  # second-pass canvas cap: ~4x the tokens of 768p
MAX_UPSCALE = 2.0
MIN_SHORT_EDGE = 384               # 256p is known to fail
MIN_FRAMES, MAX_FRAMES = 124, 362  # trained range, ~5s .. ~15s on the 17k+5 grid
DEFAULT_FRAMES = 124
DECODE_MAX_LONG, DECODE_MAX_SHORT = 1344, 768
MAX_IMAGES, MAX_REF_VIDEOS, MAX_REF_AUDIOS = 9, 3, 3
MAX_AUDIO_SECONDS = MAX_FRAMES / FPS

MODES = ("auto", "t2v", "i2v", "flf2v", "r2v")
CONTROL_TYPES = ("depth", "gray", "canny", "raw")
ASPECT_NAMES = ("auto", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9")


def _ratio(name: str) -> float:
    w, h = parse_aspect(name)
    return w / h


ASPECTS: dict[str, float | None] = {n: None if n == "auto" else _ratio(n) for n in ASPECT_NAMES}
# MiniMaxH3ReferenceToVideo.ref_image_size (comfy_extras/nodes_minimax_h3.py:284 at the pinned commit).
REF_IMAGE_SIZES = ("match", "max")
# MiniMaxH3FunControlNetApply.strength range (comfy_extras/nodes_minimax_h3.py:637).
CONTROL_STRENGTH_MAX = 10.0

# A prompt that talks about references means the images are references, not keyframes.
REF_HINT = re.compile(
    r"<\s*(picture|video|audio)\s*\d+\s*>|@\s*图\s*\d|参考|reference|subject_definitions",
    re.IGNORECASE,
)

# (branch, turbo) -> (steps, video_shift, lora_strength, sampler_name). Audio shift stays 3.0.
# Decision #18: LightX2V FL2V Turbo 8-step v1.2 768p + Ref2V Turbo 8-step v1.1 768p
# both run 8 steps, video shift 12.0 / audio shift 3.0, LoRA strength 1.0, euler sampler.
# Non-turbo falls back to official 20 steps, res_multistep, shift 12.0/3.0, lora_strength 0.0.
SAMPLING: dict[tuple[str, bool], tuple[int, float, float, str]] = {
    ("fl2va", True): (8, 12.0, 1.0, "euler"),
    ("ref2va", True): (8, 12.0, 1.0, "euler"),
    ("fl2va", False): (20, 12.0, 0.0, "res_multistep"),
    ("ref2va", False): (20, 12.0, 0.0, "res_multistep"),
}


# ---------------------------------------------------------------- decision

def decide_mode(
    mode: str, prompt: str, n_images: int, n_ref_videos: int, n_ref_audios: int
) -> str:
    """Pick t2v / i2v / flf2v / r2v. An explicit mode wins; 'auto' reads the request."""
    if mode not in MODES:
        raise RouterError(f"unknown mode {mode!r}, expected one of {MODES}")
    if mode == "i2v" and n_images < 1:
        raise RouterError("mode i2v needs at least 1 image")
    if mode == "flf2v" and n_images < 2:
        raise RouterError("mode flf2v needs 2 images (first frame, last frame)")
    if mode != "auto":
        return mode
    if n_ref_videos or n_ref_audios:
        return "r2v"
    if n_images == 0:
        return "t2v"
    if n_images >= 3 or REF_HINT.search(prompt or ""):
        return "r2v"
    return "i2v" if n_images == 1 else "flf2v"


def branch_of(mode: str) -> str:
    return "ref2va" if mode == "r2v" else "fl2va"


def sampling_plan(
    branch: str, turbo: bool, steps_override: int = 0, shift_override: float = 0.0
) -> tuple[int, float, float, str]:
    steps, shift, lora, sampler = SAMPLING[(branch, bool(turbo))]
    if steps_override > 0:
        steps = int(steps_override)
    if shift_override > 0:
        shift = float(shift_override)
    return steps, shift, lora, sampler


def _round_to_grid(x: float) -> int:
    return round_to_grid(x, CANVAS_MULTIPLE)


def canvas_size(ratio: float, megapixels: float = 1.0) -> tuple[int, int]:
    """Aspect ratio -> (width, height) on H3's 768-short-edge canvas, optionally scaled down.

    The short edge is rounded first and the long edge derived from it, which keeps the aspect
    closest (16:9 at 0.4 MP -> 864x480, same as ComfyUI's Resolution Selector).
    """
    long_ratio = ratio if ratio >= 1.0 else 1.0 / ratio
    budget = min(MAX_PIXELS, megapixels * 1e6)
    short = float(BASE_SHORT_EDGE)
    if short * short * long_ratio > budget:
        short = math.sqrt(budget / long_ratio)
    short_i = _round_to_grid(max(MIN_SHORT_EDGE, short))
    long_i = _round_to_grid(short_i * long_ratio)
    while short_i * long_i > MAX_PIXELS:
        long_i -= CANVAS_MULTIPLE
    return (long_i, short_i) if ratio >= 1.0 else (short_i, long_i)


def upscale_size(base: tuple[int, int], factor: float) -> tuple[int, int]:
    """Second-pass canvas: both edges x factor on the 32 grid, eased down to MAX_UPSCALED_PIXELS."""
    while factor > 1.0:
        w, h = _round_to_grid(base[0] * factor), _round_to_grid(base[1] * factor)
        if w * h <= MAX_UPSCALED_PIXELS:
            return w, h
        factor -= 0.02
    return base


def plan_canvas(
    ratio: float, megapixels: float, upscale: float
) -> tuple[tuple[int, int], tuple[int, int]]:
    """-> (base (w, h), final (w, h)). With upscale > 1 base is sized to keep final <= cap."""
    if not 1.0 <= upscale <= MAX_UPSCALE:
        raise RouterError(f"upscale must be between 1.0 (off) and {MAX_UPSCALE}")
    if upscale <= 1.0:
        base = canvas_size(ratio, megapixels)
        return base, base
    base = canvas_size(ratio, min(megapixels, MAX_UPSCALED_PIXELS / 1e6 / upscale ** 2))
    return base, upscale_size(base, upscale)


def snap_up(n: int) -> int:
    n = max(5, int(n))
    while n % 17 != 5:
        n += 1
    return n


def snap_down(n: int) -> int:
    n = int(n)
    while n > 5 and n % 17 != 5:
        n -= 1
    return max(5, n)


def frame_count(seconds: float, control_frames: int = 0) -> int:
    if seconds > 0:
        return min(MAX_FRAMES, max(MIN_FRAMES, snap_up(round(seconds * FPS))))
    if control_frames:
        return min(MAX_FRAMES, max(MIN_FRAMES, snap_down(control_frames)))
    return DEFAULT_FRAMES


# ---------------------------------------------------------------- video media (lazy heavy deps)


def _load_video_frames(path: str, max_frames: int = MAX_FRAMES) -> Any:
    """Frames at 24 fps, downscaled to fit H3's decode canvas."""
    return load_video_frames(
        path, fps=FPS, max_frames=max_frames, max_long=DECODE_MAX_LONG, max_short=DECODE_MAX_SHORT
    )



def canny_edges(frames: Any, low: float = 0.4, high: float = 0.8, chunk: int = 16) -> Any:
    """Canny edge video, computed in chunks to bound VRAM."""
    import torch
    from kornia.filters import canny

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    out = []
    for i in range(0, frames.shape[0], chunk):
        x = frames[i : i + chunk, ..., :3].to(device).movedim(-1, 1)
        edges = canny(x, low, high)[1]
        out.append(edges.movedim(1, -1).expand(-1, -1, -1, 3).cpu())
    return torch.cat(out).contiguous()


def to_gray(frames: Any) -> Any:
    import torch

    weights = torch.tensor([0.299, 0.587, 0.114], dtype=frames.dtype)
    return (
        (frames[..., :3] * weights)
        .sum(-1, keepdim=True)
        .expand(*frames.shape[:-1], 3)
        .contiguous()
    )


# ---------------------------------------------------------------- full route

def route(
    req: dict[str, Any],
    resolver: MediaResolver,
    rng_seed: int | None = None,
    *,
    image_loader: Callable[[str], Any] | None = None,
    video_loader: Callable[..., Any] | None = None,
    audio_loader: Callable[..., dict[str, Any] | None] | None = None,
    gray_fn: Callable[[Any], Any] | None = None,
    canny_fn: Callable[[Any], Any] | None = None,
) -> dict[str, Any]:
    """req: dict of node widget values -> dict of everything the unified H3 graph needs."""
    _load_image = image_loader or load_image
    _load_video = video_loader or _load_video_frames
    _load_audio = audio_loader or load_audio
    _to_gray = gray_fn or to_gray
    _canny = canny_fn or canny_edges

    image_specs = split_specs(req["images"])
    video_specs = split_specs(req["ref_videos"])
    audio_specs = split_specs(req["ref_audios"])
    control_specs = split_specs(req["control_video"])  # a media list like the others, at most one
    if len(control_specs) > 1:
        raise RouterError("at most 1 control video")
    if len(image_specs) > MAX_IMAGES:
        raise RouterError(f"at most {MAX_IMAGES} images")
    if len(video_specs) > MAX_REF_VIDEOS or len(audio_specs) > MAX_REF_AUDIOS:
        raise RouterError(
            f"at most {MAX_REF_VIDEOS} reference videos and {MAX_REF_AUDIOS} reference audios"
        )

    mode = decide_mode(
        req["mode"], req["prompt"], len(image_specs), len(video_specs), len(audio_specs)
    )
    branch = branch_of(mode)
    notes: list[str] = []

    out: dict[str, Any] = {
        "first_frame": None,
        "last_frame": None,
        "control_video": None,
        "ref_images": [],
        "ref_videos": [],
        "ref_video_audios": [],
        "ref_audios": [],
    }

    control_type = req["control_type"]
    if control_type not in CONTROL_TYPES:
        raise RouterError(
            f"unknown control_type {control_type!r}, expected one of {CONTROL_TYPES}"
        )
    ref_image_size = req["ref_image_size"]
    if ref_image_size not in REF_IMAGE_SIZES:
        raise RouterError(
            f"unknown ref_image_size {ref_image_size!r}, expected one of {REF_IMAGE_SIZES}"
        )
    control_strength = float(req["control_strength"])
    if not 0.0 <= control_strength <= CONTROL_STRENGTH_MAX:
        raise RouterError(f"control_strength must be between 0 and {CONTROL_STRENGTH_MAX}")
    if control_specs:
        out["control_video"] = _load_video(resolver.resolve(control_specs[0]))
    control_n = out["control_video"].shape[0] if out["control_video"] is not None else 0
    length = frame_count(req["seconds"], control_n)
    if control_n > length:
        out["control_video"] = out["control_video"][:length]
    if control_n and control_type == "gray":
        out["control_video"] = _to_gray(out["control_video"])
    elif control_n and control_type == "canny":
        out["control_video"] = _canny(out["control_video"])

    if mode == "t2v" and image_specs:
        notes.append(f"t2v: ignored {len(image_specs)} image(s)")
    if mode in ("i2v", "flf2v"):
        if video_specs or audio_specs:
            notes.append(f"{mode}: ignored reference videos/audios (use r2v for those)")
        out["first_frame"] = _load_image(resolver.resolve(image_specs[0]))
        if mode == "flf2v":
            out["last_frame"] = _load_image(resolver.resolve(image_specs[1]))
        limit = 2 if mode == "flf2v" else 1
        if len(image_specs) > limit:
            notes.append(f"{mode}: used the first {limit} image(s) only")
    if mode == "r2v":
        out["ref_images"] = [_load_image(resolver.resolve(s)) for s in image_specs]
        for s in video_specs:
            path = resolver.resolve(s)
            frames = _load_video(path, max_frames=length)
            if frames.shape[0] < 5:
                raise RouterError(f"reference video {s} is shorter than 5 frames")
            frames = frames[: snap_down(frames.shape[0])]
            out["ref_videos"].append(frames)
            out["ref_video_audios"].append(
                _load_audio(path, max_seconds=frames.shape[0] / FPS)
            )
        out["ref_audios"] = [
            _load_audio(resolver.resolve(s), max_seconds=MAX_AUDIO_SECONDS) for s in audio_specs
        ]
        if any(a is None for a in out["ref_audios"]):
            raise RouterError("a reference audio file has no audio stream")

    ratio = ASPECTS.get(req["aspect_ratio"], "missing")
    if ratio == "missing":
        raise RouterError(
            f"unknown aspect_ratio {req['aspect_ratio']!r}, expected one of {list(ASPECTS)}"
        )
    if ratio is None:
        source = out["first_frame"] if out["first_frame"] is not None else out["control_video"]
        ratio = source.shape[2] / source.shape[1] if source is not None else 16 / 9
    (width, height), (up_width, up_height) = plan_canvas(
        ratio, req["megapixels"], req.get("upscale", 1.0)
    )
    use_upscale = (up_width, up_height) != (width, height)

    use_turbo = bool(req["turbo"])
    use_sparse_attn = bool(req.get("sparse_attn", True))
    use_fast_decode = bool(req.get("fast_decode", True))
    steps, shift, lora, sampler = sampling_plan(
        branch, use_turbo, req["steps"], req["shift"]
    )
    seed = req["seed"]
    if seed < 0:
        seed = int.from_bytes(os.urandom(6), "big") if rng_seed is None else rng_seed
    use_control = out["control_video"] is not None

    info = {
        "mode": mode,
        "branch": branch,
        "control": control_type if use_control else None,
        "control_strength": control_strength if use_control else None,
        "ref_image_size": ref_image_size if branch == "ref2va" else None,
        "width": width,
        "height": height,
        "length": length,
        "seconds": round(length / FPS, 2),
        "upscale": {"width": up_width, "height": up_height} if use_upscale else None,
        "steps": steps,
        "shift": shift,
        "turbo": use_turbo,
        "sampler": sampler,
        "sparse_attn": use_sparse_attn,
        "fast_decode": use_fast_decode,
        "seed": seed,
        "images": len(image_specs),
        "ref_videos": len(video_specs),
        "ref_audios": len(audio_specs),
        "notes": notes,
    }
    out.update(
        {
            "mode": mode,
            "width": width,
            "height": height,
            "length": length,
            "steps": steps,
            "shift": shift,
            "sampler": sampler,
            "seed": seed,
            "use_ref": branch == "ref2va",
            "use_control": use_control,
            "ctrl_depth": use_control and control_type == "depth",
            "use_upscale": use_upscale,
            "use_turbo": use_turbo,
            "use_sparse_attn": use_sparse_attn,
            "use_fast_decode": use_fast_decode,
            "up_width": up_width,
            "up_height": up_height,
            "lora_strength": lora,
            "ref_image_size": ref_image_size,
            "control_strength": control_strength,
            "prompt": req["prompt"],
            "filename_prefix": (
                f"H3/{mode}{'_ctrl' if use_control else ''}{'_up' if use_upscale else ''}"
            ),
            "info": info,
        }
    )
    return out
