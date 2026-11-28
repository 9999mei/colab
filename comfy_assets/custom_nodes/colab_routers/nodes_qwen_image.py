"""ComfyUI node: Qwen-Image Router, the entry node of the unified Qwen-Image 2.1 workflow.

Its inputs are every user parameter of that workflow (name, type, default, range, options, Chinese
`display_name` / `tooltip` / `colab_option_labels`, `advanced`, `colab_media`, `colab_requires`); ComfyUI
returns classic INPUT_TYPES verbatim from /object_info. No image -> text-to-image, images -> edit the
first one (with an optional mask: repaint only that part) or use them as references for a new picture;
lazy ComfySwitchNode gates run only the chosen prompt-enhancer, latent, repaint, and 4K branch.
"""

from __future__ import annotations

import json
import logging

from .media import RouterError, comfy_resolver, split_specs
from .qwen_image import ASPECT_NAMES, DEFAULT_ASPECT, DEFAULT_REF_MODE, MAX_IMAGES, MAX_STEPS, REF_MODES, route

log = logging.getLogger("colab_routers")

# How the prompt names reference image n: Qwen-Image 2.1's text encoder labels its inputs <image1>, <image2>, … in
# order (comfy/text_encoders/qwen_image21.py at the pinned commit). The form inserts it ("{n}" = the position).
IMAGE_TAG = "<image{n}>"

# (name, type, key in route() output). Index order is the link index used by the API workflow.
OUTPUTS = [
    ("use_edit", "BOOLEAN", "use_edit"),
    ("use_enhance", "BOOLEAN", "use_enhance"),
    ("use_upscale", "BOOLEAN", "use_upscale"),
    ("prompt", "STRING", "prompt"),
    ("width", "INT", "width"),
    ("height", "INT", "height"),
    ("steps", "INT", "steps"),
    ("seed", "INT", "seed"),
    ("filename_prefix", "STRING", "filename_prefix"),
    ("use_canvas", "BOOLEAN", "use_canvas"),
    ("use_mask", "BOOLEAN", "use_mask"),
    ("canvas", "IMAGE", "canvas"),
    ("mask", "MASK", "mask"),
]
OUTPUTS += [(f"image_{i + 1}", "IMAGE", ("images", i)) for i in range(MAX_IMAGES)]
OUTPUT_INDEX = {name: i for i, (name, _, _) in enumerate(OUTPUTS)}


def _pick(result, key):
    if isinstance(key, tuple):
        items = result[key[0]]
        return items[key[1]] if key[1] < len(items) else None
    return result[key]


class QwenImageRouter:
    CATEGORY = "Qwen Image"
    FUNCTION = "run"
    DESCRIPTION = (
        "Qwen-Image 2.1 统一工作流的入口：不放图 = 文生图；放图 = 编辑第 1 张图（可配遮罩只改局部）或参考生成新图；"
        "可选提示词增强与 4K 放大。"
        "参考图与遮罩字段接受 ComfyUI 输入目录中的文件名、输出目录中的文件（“名称 [output]”）、http(s) 链接或 data: URI，"
        "每行一个或 JSON 数组。"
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
                        "tooltip": f"参考图编辑时可以用 {IMAGE_TAG.format(n=1)} … {IMAGE_TAG.format(n=MAX_IMAGES)} 指代第几张图",
                        "advanced": False,
                    },
                ),
                "images": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "display_name": "参考图",
                        "tooltip": f"不放图 = 文生图；放图后按「参考方式」使用，第 1 张是要编辑的图，最多 {MAX_IMAGES} 张",
                        "advanced": False,
                        "colab_media": {"kind": "image", "max": MAX_IMAGES, "tag": IMAGE_TAG},
                    },
                ),
                "ref_mode": (
                    list(REF_MODES),
                    {
                        "default": DEFAULT_REF_MODE,
                        "display_name": "参考方式",
                        "tooltip": (
                            "编辑：画面与尺寸跟随第 1 张图，可配遮罩只改局部；"
                            "参考生成：所有图只作人物 / 风格 / 物体参考，按「画幅」生成新画面"
                        ),
                        "colab_option_labels": {"edit": "编辑第 1 张图", "reference": "参考生成新图"},
                        "advanced": False,
                    },
                ),
                "mask": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "display_name": "遮罩",
                        "tooltip": "在第 1 张参考图上涂抹要重绘的区域（白 = 重绘），其余保持原样；只用于「编辑第 1 张图」",
                        "advanced": False,
                        "colab_media": {"kind": "mask", "max": 1, "base": "images"},
                    },
                ),
                "aspect_ratio": (
                    list(ASPECT_NAMES),
                    {
                        "default": DEFAULT_ASPECT,
                        "display_name": "画幅",
                        "tooltip": "文生图与「参考生成新图」的画幅（原生 2K）；编辑时画面跟随第 1 张图",
                        "advanced": False,
                    },
                ),
                "upscale_4k": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "display_name": "4K 放大",
                        "tooltip": "生成后用 SeedVR2 放大 2 倍到约 4K",
                        "advanced": False,
                        "colab_requires": [{"roles": ["upscale_unet", "upscale_vae"]}],
                    },
                ),
                "enhance": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "display_name": "提示词增强",
                        "tooltip": "先由 Qwen 3.5 提示词增强模型改写提示词（带思考），画面更完整但更慢",
                        "advanced": False,
                        "colab_requires": [
                            {"roles": ["pe_t2i"], "media_param": "images", "media_present": False},
                            {"roles": ["pe_i2i"], "media_param": "images", "media_present": True},
                        ],
                    },
                ),
                "steps": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": MAX_STEPS,
                        "display_name": "步数",
                        "tooltip": "0 = 自动（25 步，与官方模板一致）",
                        "advanced": True,
                        "colab_steps": True,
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
    def IS_CHANGED(cls, seed, images, mask, **kwargs):
        del kwargs
        if seed < 0:
            return float("nan")  # never equal -> re-run with a fresh seed
        return comfy_resolver().fingerprint(split_specs(images) + split_specs(mask))

    def run(self, **req):
        try:
            result = route(req, comfy_resolver())
        except RouterError as exc:
            raise ValueError("[Qwen-Image Router] " + str(exc)) from None
        info = result["info"]
        log.info("Qwen-Image route: %s", json.dumps(info, ensure_ascii=False))
        values = tuple(_pick(result, key) for _, _, key in OUTPUTS)
        return {"ui": {"qwen_image_route": [info]}, "result": values}
