"""Real HuggingFace catalog chain through the manager API (network, zero compute units).

A real ManagerApp + ManagerServer on a loopback port, a copy of models.json under .pp/, and the real
HuggingFace resolver: check resolves commit / size / sha256 of real weight files and reports a missing
file as a reason on its row; a vLLM branch resolves to its commit; save writes the entry bound to the
fingerprint; delete removes it. Nothing touches Colab, an account, or the default ports.

Run: PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v tests.real.test_real_catalog_hf
"""

from __future__ import annotations

import http.client
import json
import re
import shutil
import unittest
from dataclasses import replace
from typing import Any

from tests.real import PROJECT_ROOT, build_real_app, isolated_real_dir, make_isolated_config

HEX40 = re.compile(r"^[0-9a-f]{40}$")
STORED = {f["role"]: f for f in next(
    m for m in json.loads((PROJECT_ROOT / "models.json").read_text(encoding="utf-8"))["models"] if m["id"] == "qwen-image-2.1-uc"
)["engine_args"]["files"]}


def _draft(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "id": "hf-real-check",
        "name": "HF 实测",
        "kind": "image",
        "engine": "comfyui",
        "served_name": "hf-real-check",
        "vram_gib": 8,
        "disk_gib": 2,
        "comfyui": {
            "runtime": "comfyui-cu130",
            "max_run_minutes": 30,
            "files": rows,
            "smoke": {
                "timeout_s": 120,
                "graph": {
                    "v": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
                    "s": {"class_type": "SaveImage", "inputs": {"images": ["v", 0], "filename_prefix": ""}},
                },
            },
        },
    }


class TestRealCatalogHuggingFace(unittest.TestCase):
    def test_check_save_delete_against_real_huggingface(self) -> None:
        with isolated_real_dir("catalog-hf") as run_dir:
            catalog = run_dir / "models.json"
            shutil.copyfile(PROJECT_ROOT / "models.json", catalog)
            cfg = replace(make_isolated_config(run_dir), catalog_path=catalog)
            app, srv = build_real_app(cfg, spawn_workers=False)
            app.catalog_store.reload()
            srv.start()
            port = srv.bound_port

            def call(method: str, path: str, body: Any = None) -> tuple[int, Any]:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
                try:
                    headers = {"Host": f"127.0.0.1:{port}", "Origin": f"http://127.0.0.1:{port}"}
                    raw = None
                    if body is not None:
                        headers["Content-Type"] = "application/json"
                        raw = json.dumps(body).encode("utf-8")
                    conn.request(method, path, body=raw, headers=headers)
                    resp = conn.getresponse()
                    return resp.status, json.loads(resp.read() or b"null")
                finally:
                    conn.close()

            try:
                st, options = call("GET", "/api/catalog/options")
                self.assertEqual(st, 200)
                self.assertIn("comfyui-cu130", [r["name"] for r in options["runtimes"]])

                rows = [
                    {"role": "vae", "repo": STORED["vae"]["repo"], "path": STORED["vae"]["path"], "folder": "vae"},
                    {"role": "upscale_vae", "repo": STORED["upscale_vae"]["repo"], "path": STORED["upscale_vae"]["path"], "folder": "vae"},
                    {"role": "missing", "repo": STORED["vae"]["repo"], "path": "vae/no_such_file_for_this_test.safetensors", "folder": "vae"},
                ]
                st, check = call("POST", "/api/catalog/check", {"draft": _draft(rows), "editing_id": None})
                self.assertEqual(st, 200)
                resolved = {f["index"]: f for f in check["files"]}
                self.assertEqual(sorted(resolved), [0, 1])
                for index, role in ((0, "vae"), (1, "upscale_vae")):
                    with self.subTest(role=role):
                        self.assertRegex(resolved[index]["revision"], HEX40)
                        self.assertEqual(resolved[index]["sha256"], STORED[role]["sha256"])  # same file, same bytes
                        self.assertEqual(resolved[index]["bytes"], STORED[role]["bytes"])
                        self.assertEqual(resolved[index]["target"], STORED[role]["target"])
                missing = [r for r in check["reasons"] if r["file_index"] == 2]
                self.assertEqual(len(missing), 1, check["reasons"])
                self.assertFalse(missing[0]["retryable"])
                self.assertFalse(check["ok"])
                self.assertEqual(check["total_bytes"], resolved[0]["bytes"] + resolved[1]["bytes"])

                pinned = [dict(rows[i], revision=resolved[i]["revision"]) for i in (0, 1)]
                st, check2 = call("POST", "/api/catalog/check", {"draft": _draft(pinned), "editing_id": None})
                self.assertTrue(check2["ok"], check2["reasons"])
                st, view = call("POST", "/api/catalog/models", {"draft": _draft(pinned), "fingerprint": check2["fingerprint"]})
                self.assertEqual(st, 201, view)
                self.assertIn("hf-real-check", [m["id"] for m in view["models"]])
                saved = next(m for m in json.loads(catalog.read_text(encoding="utf-8"))["models"] if m["id"] == "hf-real-check")
                self.assertEqual(saved["engine_args"]["files"][0]["sha256"], STORED["vae"]["sha256"])
                self.assertRegex(saved["engine_args"]["files"][0]["revision"], HEX40)

                vllm = {
                    "id": "hf-real-vllm", "name": "HF vLLM 实测", "kind": "llm", "engine": "vllm",
                    "served_name": "hf-real-vllm", "vram_gib": 18, "disk_gib": 10,
                    "vllm": {"repo": "Qwen/Qwen3-8B-FP8", "revision": "main", "max_model_len": 4096},
                }
                st, vcheck = call("POST", "/api/catalog/check", {"draft": vllm, "editing_id": None})
                self.assertTrue(vcheck["ok"], vcheck["reasons"])
                self.assertRegex(vcheck["vllm_revision"]["revision"], HEX40)

                st, after = call("DELETE", "/api/catalog/models/hf-real-check", {"fingerprint": view["fingerprint"]})
                self.assertEqual(st, 200, after)
                self.assertNotIn("hf-real-check", catalog.read_text(encoding="utf-8"))
                self.assertEqual(catalog.read_text(encoding="utf-8"), (PROJECT_ROOT / "models.json").read_text(encoding="utf-8"))
            finally:
                srv.stop()


if __name__ == "__main__":
    unittest.main()
