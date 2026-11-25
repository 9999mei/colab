"""Client for MiniMax H3 served behind the local Colab GPU Manager API Gateway.

Uses the deployed `h3_auto_api.json` and sets only the parameters you give on its entry node
(H3AutoRouter); see clients/comfy_gateway.py for authentication, upload, wait, and download.

Usage:
    from clients.h3_client import H3Client

    client = H3Client()  # defaults to http://127.0.0.1:8000/video/minimax-h3 + gateway.key
    res = client.generate("a cat surfing at sunset", seconds=5)
    print(res["files"], res["route"])

CLI:
    python3 clients/h3_client.py --prompt "..." [--image a.png ...] [--out h3_outputs]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):  # run as `python3 clients/h3_client.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from clients.comfy_gateway import ComfyGatewayClient, gateway_options, run_cli  # noqa: E402

DEFAULT_BASE_URL = "http://127.0.0.1:8000/video/minimax-h3"


class H3Client(ComfyGatewayClient):
    workflow_file = "h3_auto_api.json"
    default_base_url = DEFAULT_BASE_URL
    upload_subfolder = "h3"
    default_out_dir = "h3_outputs"



def build_arg_parser() -> argparse.ArgumentParser:
    """Options not given on the command line are not sent (the workflow keeps its own values)."""
    p = argparse.ArgumentParser(description="MiniMax H3 Gateway ComfyUI client", argument_default=argparse.SUPPRESS)
    gateway_options(p, DEFAULT_BASE_URL)
    p.add_argument("--prompt", required=True)
    p.add_argument("--image", dest="images", action="append", help="repeatable; i2v / flf2v / r2v refs")
    p.add_argument("--ref-video", dest="ref_videos", action="append")
    p.add_argument("--ref-audio", dest="ref_audios", action="append")
    p.add_argument("--control", dest="control_video", help="control video, e.g. white-model render")
    p.add_argument("--control-type", dest="control_type")
    p.add_argument("--control-strength", dest="control_strength", type=float)
    p.add_argument("--mode")
    p.add_argument("--seconds", type=float)
    p.add_argument("--aspect", dest="aspect_ratio")
    p.add_argument("--megapixels", type=float)
    p.add_argument("--upscale", type=float, help="1 = off; 2 = 960x544 -> 1920x1088 second pass")
    p.add_argument("--no-turbo", dest="turbo", action="store_false", help="20 full steps instead of 8-step turbo LoRA")
    p.add_argument("--no-sparse-attn", dest="sparse_attn", action="store_false", help="disable BlockSparseAttention")
    p.add_argument("--no-fast-decode", dest="fast_decode", action="store_false", help="disable Sol-H3-VAE fast decode")
    p.add_argument("--steps", type=int)
    p.add_argument("--shift", type=float)
    p.add_argument("--seed", type=int)
    p.add_argument("--ref-image-size", dest="ref_image_size")
    p.add_argument("--out", help=f"output folder (default: {H3Client.default_out_dir})")
    return p


def main(argv: list[str] | None = None) -> int:
    return run_cli(H3Client, vars(build_arg_parser().parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
