"""Client for Qwen-Image 2.1 served behind the local Colab GPU Manager API Gateway.

Uses the deployed `qwen_image_auto_api.json` and sets only the parameters you give on its entry node
(QwenImageRouter): no image means text-to-image, images mean reference edit (image 1 is edited).
See clients/comfy_gateway.py for authentication, upload, wait, and download.

Usage:
    from clients.qwen_image_client import QwenImageClient

    client = QwenImageClient()  # defaults to http://127.0.0.1:8000/image/qwen-image-2.1 + gateway.key
    res = client.generate("a lighthouse at dusk", aspect_ratio="16:9", upscale_4k=True)
    print(res["files"], res["route"])

CLI:
    python3 clients/qwen_image_client.py --prompt "..." [--image a.png ...] [--out qwen_image_outputs]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as `python3 clients/qwen_image_client.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clients.comfy_gateway import ComfyGatewayClient, gateway_options, run_cli  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8000/image/qwen-image-2.1"


class QwenImageClient(ComfyGatewayClient):
    workflow_file = "qwen_image_auto_api.json"
    default_base_url = DEFAULT_BASE_URL
    upload_subfolder = "qwen_image"
    default_out_dir = "qwen_image_outputs"



def build_arg_parser() -> argparse.ArgumentParser:
    """Options not given on the command line are not sent (the workflow keeps its own values)."""
    p = argparse.ArgumentParser(description="Qwen-Image 2.1 Gateway ComfyUI client", argument_default=argparse.SUPPRESS)
    gateway_options(p, DEFAULT_BASE_URL)
    p.add_argument("--prompt", required=True)
    p.add_argument("--image", dest="images", action="append", help="repeatable; reference edit, image 1 is edited")
    p.add_argument("--aspect", dest="aspect_ratio")
    p.add_argument("--upscale-4k", dest="upscale_4k", action="store_true", help="SeedVR2 2x after generation")
    p.add_argument("--enhance", dest="enhance", action="store_true", help="rewrite the prompt with the prompt enhancer first (the workflow's default is off)")
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--out", help=f"output folder (default: {QwenImageClient.default_out_dir})")
    return p


def main(argv: list[str] | None = None) -> int:
    return run_cli(QwenImageClient, vars(build_arg_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
