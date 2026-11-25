"""colab_routers: entry nodes of the bundled workflows.

ComfyUI imports each custom-node package on its own, so a package cannot import a sibling; both
routers and what they share (media.py, canvas.py) therefore live in this one package.
"""

from __future__ import annotations

from .nodes_h3 import H3AutoRouter
from .nodes_qwen_image import QwenImageRouter

NODE_CLASS_MAPPINGS = {"H3AutoRouter": H3AutoRouter, "QwenImageRouter": QwenImageRouter}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3AutoRouter": "H3 自动路由（视频入口）",
    "QwenImageRouter": "Qwen-Image 路由（图像入口）",
}
