"""colab_routers: entry nodes of the bundled workflows, and the routes that delete finished jobs with their files.

ComfyUI imports each custom-node package on its own, so a package cannot import a sibling; both
routers and what they share (media.py, canvas.py) therefore live in this one package.
"""

from __future__ import annotations

import sys

from . import history
from .nodes_h3 import H3AutoRouter
from .nodes_qwen_image import QwenImageRouter
from .qwen_image import describe as describe_qwen_image

NODE_CLASS_MAPPINGS = {"H3AutoRouter": H3AutoRouter, "QwenImageRouter": QwenImageRouter}
# What the manager shows of a request before it is submitted (mode, picture size, the base image), per entry class
# that has modes: describe(values, media_sizes) -> {"mode", "mode_label", "width", "height", "summary", "ignored", "base"}.
DESCRIBERS = {"QwenImageRouter": describe_qwen_image}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3AutoRouter": "H3 自动路由（视频入口）",
    "QwenImageRouter": "Qwen-Image 路由（图像入口）",
}

# ComfyUI imports its server module and makes its PromptServer before it imports any custom node; the manager and
# the unit tests import this package without it, for the nodes and describers only.
_comfy_server = sys.modules.get("server")
if _comfy_server is not None:
    history.register(_comfy_server.PromptServer.instance)
