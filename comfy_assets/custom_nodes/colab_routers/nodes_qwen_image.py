"""ComfyUI node: Qwen-Image Router, the entry node of the unified Qwen-Image 2.1 workflow.

Its inputs are every user parameter of that workflow (name, type, default, range, options, Chinese
`display_name` / `tooltip` / `colab_option_labels`, `advanced`, `colab_media`); ComfyUI returns
classic INPUT_TYPES verbatim from /object_info. No image -> text-to-image, images -> reference
edit; lazy ComfySwitchNode gates run only the chosen prompt-enhancer, latent, and 4K branch.
"""

from __future__ import annotations

import json
import logging

from .media import MediaResolver, RouterError, media_fingerprint, split_specs, urls_allowed
from .qwen_image import ASPECT_NAMES, MAX_IMAGES, MAX_STEPS, route

log = logging.getLogger("colab_routers")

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
        "Qwen-Image 2.1 统一工作流的入口：不放图 = 文生图，放图 = 参考图编辑；可选提示词增强与 4K 放大。"
        "参考图字段接受 ComfyUI 输入目录中的文件名、http(s) 链接或 data: URI，每行一个或 JSON 数组。"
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
                        "tooltip": "参考图编辑时可以用 <image1> … <image10> 指代第几张图",
                        "advanced": False,
                    },
                ),
                "images": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "",
                        "display_name": "参考图",
                        "tooltip": f"不放图 = 文生图；放图 = 参考图编辑，第 1 张是要编辑的图，最多 {MAX_IMAGES} 张",
                        "advanced": False,
                        "colab_media": {"kind": "image", "max": MAX_IMAGES},
                    },
                ),
                "aspect_ratio": (
                    list(ASPECT_NAMES),
                    {
                        "default": "16:9",
                        "display_name": "画幅",
                        "tooltip": "文生图的画幅（原生 2K）；参考图编辑时画面跟随第 1 张图",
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
                    },
                ),
                "enhance": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "display_name": "提示词增强",
                        "tooltip": "先由 Qwen 3.5 提示词增强模型改写提示词（带思考），画面更完整但更慢",
                        "advanced": False,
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
                    },
                ),
            }
        }

    @classmethod
    def IS_CHANGED(cls, seed, images, **kwargs):
        del kwargs
        if seed < 0:
            return float("nan")  # never equal -> re-run with a fresh seed
        import folder_paths

        return media_fingerprint(folder_paths.get_input_directory(), split_specs(images))

    def run(self, **req):
        import folder_paths

        resolver = MediaResolver(folder_paths.get_input_directory(), allow_urls=urls_allowed())
        try:
            result = route(req, resolver)
        except RouterError as exc:
            raise ValueError("[Qwen-Image Router] " + str(exc)) from None
        info = result["info"]
        log.info("Qwen-Image route: %s", json.dumps(info, ensure_ascii=False))
        values = tuple(_pick(result, key) for _, _, key in OUTPUTS)
        return {"ui": {"qwen_image_route": [info]}, "result": values}
