"""ComfyUI node: H3 Auto Router, the entry node of the unified MiniMax H3 workflow.

Its inputs are every user parameter of that workflow, and their definition is the single source of
the parameter list: name, type, default, range, options, plus what a form needs (Chinese
`display_name` / `tooltip` / `colab_option_labels`, `advanced`, and `colab_media` {kind, max, tag} on media
inputs). ComfyUI returns classic INPUT_TYPES verbatim from /object_info. The node reads the request,
picks t2v / i2v / flf2v / r2v (+ optional control video), loads the media, and outputs everything the
graph needs; lazy ComfySwitchNode gates make only the chosen branch run.
"""

from __future__ import annotations

import json
import logging

from .h3 import (
    ASPECT_NAMES,
    CONTROL_STRENGTH_MAX,
    CONTROL_TYPES,
    MAX_IMAGES,
    MAX_REF_AUDIOS,
    MAX_REF_VIDEOS,
    MAX_UPSCALE,
    MODES,
    REF_IMAGE_SIZES,
    route,
)
from .media import RouterError, comfy_resolver, split_specs

log = logging.getLogger("colab_routers")

# How the prompt names image n: the MiniMax H3 text encoder labels each image condition "<Picture n>" in request
# order (comfy/text_encoders/minimax.py at the pinned commit). The form inserts it ("{n}" = the position).
PICTURE_TAG = "<Picture {n}>"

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
# Appended last so the indices above stay as they were.
# A list of options is a combo output (comfy_execution/validation.py:225-228 at the pinned commit).
OUTPUTS += [
    ("ref_image_size", list(REF_IMAGE_SIZES), "ref_image_size"),
    ("control_strength", "FLOAT", "control_strength"),
]
OUTPUT_INDEX = {name: i for i, (name, _, _) in enumerate(OUTPUTS)}


def _pick(result, key):
    if isinstance(key, tuple):
        items = result[key[0]]
        return items[key[1]] if key[1] < len(items) else None
    return result[key]


def _media(kind: str, limit: int, label: str, tooltip: str, *, advanced: bool = False, tag: str | None = None):
    media = {"kind": kind, "max": limit, **({"tag": tag} if tag is not None else {})}
    return (
        "STRING",
        {
            "multiline": True,
            "default": "",
            "display_name": label,
            "tooltip": tooltip,
            "advanced": advanced,
            "colab_media": media,
        },
    )


class H3AutoRouter:
    CATEGORY = "MiniMax H3"
    FUNCTION = "run"
    DESCRIPTION = (
        "MiniMax H3 统一工作流的入口：按请求自动选择文生视频 / 图生视频 / 首尾帧 / 参考生视频（可加控制视频）"
        "并读取素材。素材字段接受 ComfyUI 输入目录中的文件名、http(s) 链接或 data: URI，每行一个或 JSON 数组。"
    )
    RETURN_TYPES = tuple(t for _, t, _ in OUTPUTS)
    RETURN_NAMES = tuple(n for n, _, _ in OUTPUTS)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "display_name": "提示词",
                        "tooltip": f"可以用 {PICTURE_TAG.format(n=1)} 指代第 1 张图",
                        "advanced": False,
                    },
                ),
                "mode": (
                    list(MODES),
                    {
                        "default": "auto",
                        "display_name": "模式",
                        "tooltip": "自动：有参考或 ≥3 张图 → 参考生视频；2 张 → 首尾帧；1 张 → 图生视频；没有图 → 文生视频",
                        "advanced": False,
                        "colab_option_labels": {
                            "auto": "自动",
                            "t2v": "文生视频",
                            "i2v": "图生视频",
                            "flf2v": "首尾帧",
                            "r2v": "参考生视频",
                        },
                    },
                ),
                "images": _media(
                    "image",
                    MAX_IMAGES,
                    "图片",
                    f"图生视频：首帧；首尾帧：首帧 + 尾帧；参考生视频：最多 {MAX_IMAGES} 张参考图",
                    tag=PICTURE_TAG,
                ),
                "ref_videos": _media(
                    "video",
                    MAX_REF_VIDEOS,
                    "参考视频",
                    f"参考生视频：最多 {MAX_REF_VIDEOS} 段，同时使用它们的音轨",
                    advanced=True,
                ),
                "ref_audios": _media(
                    "audio",
                    MAX_REF_AUDIOS,
                    "参考音频",
                    f"参考生视频：最多 {MAX_REF_AUDIOS} 段音频",
                    advanced=True,
                ),
                "control_video": _media(
                    "video", 1, "控制视频", "可选的结构 / 运动视频，例如白模渲染", advanced=True
                ),
                "control_type": (
                    list(CONTROL_TYPES),
                    {
                        "default": "depth",
                        "display_name": "控制方式",
                        "tooltip": "深度：对控制视频跑 Depth Anything 3；灰度：灰度视频；边缘：分块边缘；原样：已预先算好的控制通道",
                        "advanced": True,
                        "colab_option_labels": {"depth": "深度", "gray": "灰度", "canny": "边缘", "raw": "原样"},
                    },
                ),
                "control_strength": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": CONTROL_STRENGTH_MAX,
                        "step": 0.01,
                        "display_name": "控制强度",
                        "tooltip": "控制视频的作用强度，0 = 不使用控制",
                        "advanced": True,
                    },
                ),
                "seconds": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 15.0,
                        "step": 0.5,
                        "display_name": "时长（秒）",
                        "tooltip": "0 = 自动（有控制视频按它的长度，否则 5 秒），取整到 5–15 秒",
                        "advanced": False,
                    },
                ),
                "aspect_ratio": (
                    list(ASPECT_NAMES),
                    {
                        "default": "auto",
                        "display_name": "画幅",
                        "tooltip": "自动：按首帧或控制视频比例，否则 16:9",
                        "advanced": False,
                        "colab_option_labels": {"auto": "自动"},
                    },
                ),
                "ref_image_size": (
                    list(REF_IMAGE_SIZES),
                    {
                        "default": "match",
                        "display_name": "参考图尺寸",
                        "tooltip": "参考生视频：匹配画面 = 按生成画面面积缩小参考图；最大 = 2048 短边，人物还原最好但可能慢几倍",
                        "advanced": True,
                        "colab_option_labels": {"match": "匹配画面", "max": "最大（2048 短边）"},
                    },
                ),
                "megapixels": (
                    "FLOAT",
                    {
                        "default": 1.04,
                        "min": 0.25,
                        "max": 1.04,
                        "step": 0.01,
                        "display_name": "画面像素（百万）",
                        "tooltip": "1.04 = 原生 768p；调低出草稿更快",
                        "advanced": True,
                    },
                ),
                "upscale": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 1.0,
                        "max": MAX_UPSCALE,
                        "step": 0.25,
                        "display_name": "放大倍数",
                        "tooltip": "1 = 关闭；大于 1 先小尺寸生成再 3D 潜空间放大并保留音轨（16:9 下 2× 为 1920×1088）",
                        "advanced": True,
                    },
                ),
                "turbo": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "display_name": "Turbo 8 步",
                        "tooltip": "LightX2V 8 步 768p Turbo LoRA；关闭则用完整 20 步",
                        "advanced": True,
                    },
                ),
                "sparse_attn": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "display_name": "稀疏注意力",
                        "tooltip": "ComfyUI 原生 BlockSparseAttention（sol-attn）",
                        "advanced": True,
                    },
                ),
                "fast_decode": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "display_name": "快速解码",
                        "tooltip": "只在最终解码用 Sol-H3-VAE；编码仍用标准视频 VAE",
                        "advanced": True,
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 100,
                        "display_name": "步数",
                        "tooltip": "0 = 按分支与 Turbo 自动",
                        "advanced": True,
                        "colab_steps": True,
                    },
                ),
                "shift": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 100.0,
                        "step": 0.1,
                        "display_name": "Shift",
                        "tooltip": "视频 sigma shift，0 = 自动",
                        "advanced": True,
                    },
                ),
                "seed": (
                    "INT",
                    {
                        "default": -1,
                        "min": -1,
                        "max": 2**53,
                        "display_name": "种子",
                        "tooltip": "-1 = 每次随机",
                        "advanced": True,
                        "colab_seed": True,
                    },
                ),
            }
        }

    @classmethod
    def IS_CHANGED(cls, seed, images, ref_videos, ref_audios, control_video, **kwargs):
        del kwargs
        if seed < 0:
            return float("nan")  # never equal -> re-run with a fresh seed
        specs = (
            split_specs(images) + split_specs(ref_videos) + split_specs(ref_audios) + split_specs(control_video)
        )
        return comfy_resolver().fingerprint(specs)

    def run(self, **req):
        try:
            result = route(req, comfy_resolver())
        except RouterError as exc:
            raise ValueError("[H3 Auto Router] " + str(exc)) from None
        info = result["info"]
        log.info("H3 route: %s", json.dumps(info, ensure_ascii=False))
        values = tuple(_pick(result, key) for _, _, key in OUTPUTS)
        return {"ui": {"h3_route": [info]}, "result": values}
