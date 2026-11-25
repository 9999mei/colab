"""Unit tests for clients/qwen_image_client.py: its workflow and defaults, and a CLI that sends only what is given.

The shared transport is tested once in test_comfy_gateway_client.py; that submit changes only the
entry node is tested in test_entry_only.py.
"""

from __future__ import annotations

import unittest

from clients.comfy_gateway import ComfyGatewayClient
from clients.qwen_image_client import DEFAULT_BASE_URL, QwenImageClient, build_arg_parser


class TestQwenImageClient(unittest.TestCase):
    def test_client_uses_the_image_workflow_and_gateway_route(self) -> None:
        self.assertTrue(issubclass(QwenImageClient, ComfyGatewayClient))
        self.assertEqual(QwenImageClient.workflow_file, "qwen_image_auto_api.json")
        self.assertEqual(DEFAULT_BASE_URL, "http://127.0.0.1:8000/image/qwen-image-2.1")
        self.assertEqual(QwenImageClient(api_key="k").base, DEFAULT_BASE_URL)
        self.assertEqual(QwenImageClient.default_out_dir, "qwen_image_outputs")

    def test_cli_sends_only_given_options_and_has_no_choice_lists(self) -> None:
        parser = build_arg_parser()
        bare = vars(parser.parse_args(["--prompt", "hi", "--api-key", "k"]))
        self.assertEqual(set(bare), {"url", "api_key", "key_file", "prompt"})
        parsed = vars(parser.parse_args(
            ["--prompt", "hi", "--image", "a.png", "--aspect", "3:2", "--upscale-4k", "--no-enhance", "--steps", "30", "--seed", "5"]
        ))
        params = {k: v for k, v in parsed.items() if k not in ("url", "api_key", "key_file", "out", "prompt")}
        self.assertEqual(
            params,
            {"images": ["a.png"], "aspect_ratio": "3:2", "upscale_4k": True, "enhance": False, "steps": 30, "seed": 5},
        )
        self.assertTrue(all(a.choices is None for a in parser._actions))


if __name__ == "__main__":
    unittest.main()
