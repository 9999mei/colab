"""Unit tests for ComfyUI catalog validator (including B6 smoke loader cross-checks)."""

from __future__ import annotations

import copy
import json
import unittest

from manager.catalog import CatalogLoadError, parse_catalog_text
from manager.contract import EngineName, ModelKind, ROUTE_PREFIX


def _valid_comfy_catalog() -> dict:
    rev = "a" * 40
    sha1 = "1" * 64
    sha2 = "2" * 64
    sha3 = "3" * 64
    sha_conv = "4" * 64
    return {
        "platform": {"max_machines_per_account": 2},
        "gpus": {"G4": {"vram_gib": 96, "disk_gib": 235, "disk_estimated": True}},
        "engines": {"vllm": {"disk_gib": 12}, "comfyui": {"disk_gib": 8}},
        "models": [
            {
                "id": "qwen-image-2.1-uc",
                "name": "Qwen-Image 2.1 无审查完整版",
                "kind": "image",
                "engine": "comfyui",
                "served_name": "qwen-image-2.1",
                "vram_gib": 60,
                "disk_gib": 66,
                "deploy_deadline_minutes": 60,
                "note": "原生 2K + 4K 放大",
                "engine_args": {
                    "comfyui": {
                        "repo": "https://github.com/Comfy-Org/ComfyUI.git",
                        "ref": "0b05cd8a3683cbf0c291b1472bb8b64da41de9ae",
                        "extra_args": [],
                    },
                    "python": "3.14",
                    "torch": {
                        "index": "https://download.pytorch.org/whl/cu130",
                        "packages": [
                            "torch==2.14.1",
                            "torchvision==0.29.1",
                            "torchaudio==2.11.0",
                        ],
                    },
                    "extra_packages": ["gguf==0.19.0", "huggingface_hub[hf_xet]"],
                    "max_run_minutes": 60,
                    "files": [
                        {
                            "role": "unet_gguf",
                            "repo": "0xSojalSec/Qwen-Image-2.1-Uncensored-HF",
                            "revision": rev,
                            "path": "qwen-image-2.1-UC-BF16.gguf",
                            "sha256": sha1,
                            "bytes": 14230272800,
                            "target": "gguf_src/qwen-image-2.1-UC-BF16.gguf",
                        },
                        {
                            "role": "clip",
                            "repo": "Comfy-Org/Qwen-Image-2.1",
                            "revision": rev,
                            "path": "text_encoders/qwen3vl_8b_bf16.safetensors",
                            "sha256": sha2,
                            "bytes": 17534334616,
                            "target": "text_encoders/qwen3vl_8b_bf16.safetensors",
                        },
                        {
                            "role": "vae",
                            "repo": "Comfy-Org/Qwen-Image-2.1",
                            "revision": rev,
                            "path": "vae/qwen_image_2.1_vae_bf16.safetensors",
                            "sha256": sha3,
                            "bytes": 675509688,
                            "target": "vae/qwen_image_2.1_vae_bf16.safetensors",
                        },
                    ],
                    "convert": [
                        {
                            "source": "unet_gguf",
                            "target": "diffusion_models/qwen-image-2.1-UC-BF16.safetensors",
                            "bytes": 14230284584,
                            "sha256": sha_conv,
                            "remove_source": True,
                        }
                    ],
                    "smoke": {
                        "timeout_s": 900,
                        "graph": {
                            "unet": {
                                "class_type": "UNETLoader",
                                "inputs": {"unet_name": "qwen-image-2.1-UC-BF16.safetensors"},
                            },
                            "clip": {
                                "class_type": "CLIPLoader",
                                "inputs": {"clip_name": "qwen3vl_8b_bf16.safetensors"},
                            },
                            "vae": {
                                "class_type": "VAELoader",
                                "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"},
                            },
                            "save": {
                                "class_type": "SaveImage",
                                "inputs": {"images": ["vae", 0], "filename_prefix": ""},
                            },
                        },
                    },
                },
            }
        ],
    }


def _parse(doc: dict):
    return parse_catalog_text(json.dumps(doc, ensure_ascii=False, indent=2))


class TestCatalogComfy(unittest.TestCase):
    def test_valid_comfyui_entry_without_top_level_repo_or_revision(self) -> None:
        cat = _parse(_valid_comfy_catalog())
        entry = cat.models["qwen-image-2.1-uc"]
        self.assertEqual(entry.kind, ModelKind.image)
        self.assertEqual(entry.engine, EngineName.comfyui)
        self.assertEqual(entry.route_prefix, ROUTE_PREFIX[ModelKind.image])
        self.assertIsNone(entry.repo)
        self.assertIsNone(entry.revision)
        self.assertEqual(entry.deploy_deadline_minutes, 60.0)

    def test_vllm_still_requires_top_level_repo_and_revision(self) -> None:
        base_model = {
            "id": "vllm-check-entry",
            "name": "Check Entry",
            "kind": "llm",
            "engine": "vllm",
            "served_name": "check-entry",
            "vram_gib": 18,
            "disk_gib": 10,
            "repo": "Qwen/Qwen3-8B-FP8",
            "revision": "a" * 40,
            "engine_args": {"max_model_len": 4096},
        }
        for missing_key in ("repo", "revision"):
            m = dict(base_model)
            del m[missing_key]
            doc = {
                "platform": {"max_machines_per_account": 2},
                "gpus": {"G4": {"vram_gib": 96, "disk_gib": 235, "disk_estimated": True}},
                "engines": {"vllm": {"disk_gib": 12}},
                "models": [m],
            }
            with self.assertRaises(CatalogLoadError) as ctx:
                _parse(doc)
            self.assertIn(f"缺少 {missing_key}", ctx.exception.message)

    def test_rejects_wrong_kind_for_comfyui(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["kind"] = "llm"
        with self.assertRaises(CatalogLoadError) as ctx:
            _parse(doc)
        self.assertIn("image", ctx.exception.message)

    def test_rejects_non_40hex_comfyui_ref_and_reserved_flag(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["comfyui"]["ref"] = "v0.42.0"
        with self.assertRaises(CatalogLoadError) as ctx:
            _parse(doc)
        self.assertIn("40 位", ctx.exception.message)

        doc2 = _valid_comfy_catalog()
        doc2["models"][0]["engine_args"]["comfyui"]["extra_args"] = ["--models-directory", "/tmp"]
        with self.assertRaises(CatalogLoadError) as ctx2:
            _parse(doc2)
        self.assertIn("--models-directory", ctx2.exception.message)

    def test_rejects_path_traversal_and_absolute_target(self) -> None:
        for bad_target in ("../escape.safetensors", "/etc/passwd", "vae/../../evil.bin"):
            doc = _valid_comfy_catalog()
            doc["models"][0]["engine_args"]["files"][1]["target"] = bad_target
            with self.assertRaises(CatalogLoadError) as ctx:
                _parse(doc)
            self.assertIn("安全相对路径", ctx.exception.message)

    def test_rejects_invalid_file_sha256_and_revision(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["files"][0]["sha256"] = "<placeholder>"
        with self.assertRaises(CatalogLoadError) as ctx:
            _parse(doc)
        self.assertIn("64 位", ctx.exception.message)

        doc2 = _valid_comfy_catalog()
        doc2["models"][0]["engine_args"]["files"][0]["revision"] = "main"
        with self.assertRaises(CatalogLoadError) as ctx2:
            _parse(doc2)
        self.assertIn("40 位", ctx2.exception.message)

    def test_rejects_duplicate_roles_and_duplicate_targets(self) -> None:
        doc = _valid_comfy_catalog()
        dup = copy.deepcopy(doc["models"][0]["engine_args"]["files"][1])
        dup["target"] = "text_encoders/other.safetensors"
        doc["models"][0]["engine_args"]["files"].append(dup)
        with self.assertRaises(CatalogLoadError) as ctx:
            _parse(doc)
        self.assertIn("role 重复", ctx.exception.message)

        doc2 = _valid_comfy_catalog()
        doc2["models"][0]["engine_args"]["convert"][0]["target"] = (
            doc2["models"][0]["engine_args"]["files"][1]["target"]
        )
        with self.assertRaises(CatalogLoadError) as ctx2:
            _parse(doc2)
        self.assertIn("target 重复", ctx2.exception.message)

    def test_rejects_unknown_convert_source_role(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["convert"][0]["source"] = "missing_role"
        with self.assertRaises(CatalogLoadError) as ctx:
            _parse(doc)
        self.assertIn("files[].role", ctx.exception.message)

    def test_rejects_placeholder_convert_sha256(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["convert"][0]["sha256"] = "<待填入>"
        with self.assertRaises(CatalogLoadError) as ctx:
            _parse(doc)
        self.assertIn("64 位", ctx.exception.message)

    def test_b6_rejects_smoke_graph_loader_filename_mismatch(self) -> None:
        for node_key, field_name in (
            ("unet", "unet_name"),
            ("clip", "clip_name"),
            ("vae", "vae_name"),
        ):
            doc = _valid_comfy_catalog()
            doc["models"][0]["engine_args"]["smoke"]["graph"][node_key]["inputs"][field_name] = (
                "nonexistent_weight.safetensors"
            )
            with self.assertRaises(CatalogLoadError) as ctx:
                _parse(doc)
            self.assertIn(field_name, ctx.exception.message)
            self.assertIn("nonexistent_weight.safetensors", ctx.exception.message)

    def test_b6_rejects_smoke_graph_without_save_image(self) -> None:
        doc = _valid_comfy_catalog()
        del doc["models"][0]["engine_args"]["smoke"]["graph"]["save"]
        with self.assertRaises(CatalogLoadError) as ctx:
            _parse(doc)
        self.assertIn("SaveImage", ctx.exception.message)

    def test_b3_kind_binds_save_video_and_extended_loaders_cross_check(self) -> None:
        from manager.catalog_comfy import validate_comfy_graph_loaders

        doc = _valid_comfy_catalog()
        doc["models"][0]["kind"] = "video"
        # kind=="video" with only SaveImage must be rejected!
        with self.assertRaises(CatalogLoadError) as ctx_v:
            _parse(doc)
        self.assertIn("SaveVideo", ctx_v.exception.message)

        # Swap to SaveVideo -> passes!
        doc["models"][0]["engine_args"]["smoke"]["graph"]["save"] = {
            "class_type": "SaveVideo",
            "inputs": {"video": ["vae", 0], "filename_prefix": "", "format": "mp4", "format.codec": "h264"},
        }
        cat = _parse(doc)
        self.assertEqual(cat.models["qwen-image-2.1-uc"].kind, ModelKind.video)

        # kind=="image" with only SaveVideo must be rejected!
        doc["models"][0]["kind"] = "image"
        with self.assertRaises(CatalogLoadError) as ctx_i:
            _parse(doc)
        self.assertIn("SaveImage", ctx_i.exception.message)

        # Shared validate_comfy_graph_loaders covers lora_name + 3 node-scoped loaders without false-positives on generic "name".
        targets = [
            "loras/my_lora.safetensors",
            "geometry_estimation/da3.safetensors",
            "latent_upscale_models/up3d.safetensors",
            "model_patches/cn.safetensors",
        ]
        good_graph = {
            "l": {"class_type": "LoraLoaderModelOnly", "inputs": {"lora_name": "my_lora.safetensors"}},
            "d": {"class_type": "LoadDA3Model", "inputs": {"model_name": "da3.safetensors"}},
            "u": {"class_type": "LatentUpscaleModelLoader", "inputs": {"model_name": "up3d.safetensors"}},
            "c": {"class_type": "ModelPatchLoader", "inputs": {"name": "cn.safetensors"}},
            "other": {"class_type": "CustomMetaNode", "inputs": {"name": "arbitrary_label"}},
        }
        validate_comfy_graph_loaders(good_graph, targets, context="workflow:test.json")

        for bad_nid, bad_field in (("l", "lora_name"), ("d", "model_name"), ("u", "model_name"), ("c", "name")):
            bad_graph = copy.deepcopy(good_graph)
            bad_graph[bad_nid]["inputs"][bad_field] = "undeclared.safetensors"
            with self.assertRaises(CatalogLoadError) as ctx_b:
                validate_comfy_graph_loaders(bad_graph, targets, context="workflow:test.json")
            self.assertIn("undeclared.safetensors", ctx_b.exception.message)

    def test_custom_nodes_and_workflows_whitelist_validation(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["custom_nodes"] = [
            {"name": "h3_router", "source": "comfy_assets/custom_nodes/h3_router"}
        ]
        doc["models"][0]["engine_args"]["workflows"] = [
            {"name": "h3_auto_api.json", "source": "comfy_assets/workflows/h3_auto_api.json"}
        ]
        _parse(doc)

        bad_cases = [
            ("custom_nodes", [{"name": "../bad", "source": "comfy_assets/custom_nodes/h3_router"}]),
            ("custom_nodes", [{"name": "h3_router", "source": "https://github.com/evil/repo"}]),
            ("custom_nodes", [{"name": "h3_router", "source": "manager/evil"}]),
            ("custom_nodes", [{"name": "h3_router", "source": "comfy_assets/custom_nodes/../escape"}]),
            (
                "custom_nodes",
                [
                    {"name": "dup", "source": "comfy_assets/custom_nodes/a"},
                    {"name": "dup", "source": "comfy_assets/custom_nodes/b"},
                ],
            ),
            ("workflows", [{"name": "not_json.txt", "source": "comfy_assets/workflows/h3.json"}]),
            ("workflows", [{"name": "h3.json", "source": "comfy_assets/custom_nodes/h3.json"}]),
        ]
        for field, bad_val in bad_cases:
            d = _valid_comfy_catalog()
            d["models"][0]["engine_args"][field] = bad_val
            with self.assertRaises(CatalogLoadError, msg=f"should reject {field}={bad_val}"):
                _parse(d)


if __name__ == "__main__":
    unittest.main()
