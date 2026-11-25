"""Unit tests for clients/h3_client.py: its workflow and defaults, and a CLI that sends only what is given.

The shared transport (auth, errors, upload, wait, download) is tested once in test_comfy_gateway_client.py;
that submit changes only the entry node is tested in test_entry_only.py.
"""

from __future__ import annotations

import unittest

from clients.comfy_gateway import ComfyGatewayClient
from clients.h3_client import DEFAULT_BASE_URL, H3Client, build_arg_parser


class TestH3Client(unittest.TestCase):
    def test_client_uses_the_video_workflow_and_gateway_route(self) -> None:
        self.assertTrue(issubclass(H3Client, ComfyGatewayClient))
        self.assertEqual(H3Client.workflow_file, "h3_auto_api.json")
        self.assertEqual(DEFAULT_BASE_URL, "http://127.0.0.1:8000/video/minimax-h3")
        client = H3Client(api_key="k")
        self.assertEqual(client.base, DEFAULT_BASE_URL)
        self.assertEqual(H3Client.default_out_dir, "h3_outputs")  # unchanged from before the shared base

    def test_cli_sends_only_given_options_and_has_no_choice_lists(self) -> None:
        parser = build_arg_parser()
        parsed = vars(parser.parse_args(
            ["--prompt", "hi", "--no-turbo", "--no-sparse-attn", "--no-fast-decode", "--api-key", "k",
             "--image", "a.png", "--image", "b.png", "--control-strength", "0.6", "--ref-image-size", "max"]
        ))
        params = {k: v for k, v in parsed.items() if k not in ("url", "api_key", "key_file", "out", "prompt")}
        self.assertEqual(
            params,
            {"turbo": False, "sparse_attn": False, "fast_decode": False, "images": ["a.png", "b.png"],
             "control_strength": 0.6, "ref_image_size": "max"},
        )
        self.assertTrue(all(a.choices is None for a in parser._actions))
        option_strings = {s for a in parser._actions for s in a.option_strings}
        self.assertNotIn("--password", option_strings)
        self.assertNotIn("--user", option_strings)


if __name__ == "__main__":
    unittest.main()
