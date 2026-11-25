"""Unit tests for the ComfyUI catalog rules: runtimes, entries, bundled assets, loaders, entry marks."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from comfy_assets.workflows.workflow_format import mark_entry
from manager.catalog import CatalogLoadError, parse_catalog_text
from manager.catalog_comfy import validate_comfy_graph_loaders
from manager.contract import EngineName, ModelKind, ROUTE_PREFIX
from tests.fixtures.catalog import PROJECT_ROOT


def _valid_comfy_catalog() -> dict:
    rev = "a" * 40
    sha1 = "1" * 64
    sha2 = "2" * 64
    sha3 = "3" * 64
    sha_conv = "4" * 64
    return {
        "platform": {"max_machines_per_account": 2},
        "gpus": {"G4": {"vram_gib": 96, "disk_gib": 235, "disk_estimated": True}},
        "engines": {
            "vllm": {"disk_gib": 12},
            "comfyui": {
                "disk_gib": 8,
                "runtimes": {
                    "rt": {
                        "repo": "https://github.com/Comfy-Org/ComfyUI.git",
                        "ref": "0b05cd8a3683cbf0c291b1472bb8b64da41de9ae",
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
                    }
                },
            },
        },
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
                    "runtime": "rt",
                    "extra_args": [],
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


def _parse(doc: dict, project_root: Path = PROJECT_ROOT):
    return parse_catalog_text(json.dumps(doc, ensure_ascii=False, indent=2), project_root)


def _messages(exc: CatalogLoadError) -> str:
    return " | ".join(r.message for r in exc.reasons)


def _reject(test: unittest.TestCase, doc: dict, project_root: Path = PROJECT_ROOT) -> CatalogLoadError:
    with test.assertRaises(CatalogLoadError) as ctx:
        _parse(doc, project_root)
    return ctx.exception


def _workflow(*, entry_class: str | None = None) -> dict:
    """A small API-format workflow using the synthetic model's weights; optionally with an entry node."""
    wf: dict = {
        "unet": {"class_type": "UNETLoader", "inputs": {"unet_name": "qwen-image-2.1-UC-BF16.safetensors"}},
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
    }
    if entry_class is not None:
        wf["router"] = mark_entry({"class_type": entry_class, "inputs": {"prompt": "x"}})
    return wf


class _AssetRoot:
    """A temporary repository root holding comfy_assets/ for the asset rules."""

    def __init__(self, td: str) -> None:
        self.root = Path(td)

    def node(self, name: str, *, init: bool = True) -> dict:
        d = self.root / "comfy_assets" / "custom_nodes" / name
        d.mkdir(parents=True, exist_ok=True)
        if init:
            (d / "__init__.py").write_text("NODE_CLASS_MAPPINGS = {}\n", encoding="utf-8")
        return {"name": name, "source": f"comfy_assets/custom_nodes/{name}"}

    def workflow(self, name: str, doc: dict | str) -> dict:
        d = self.root / "comfy_assets" / "workflows"
        d.mkdir(parents=True, exist_ok=True)
        text = doc if isinstance(doc, str) else json.dumps(doc)
        (d / name).write_text(text, encoding="utf-8")
        return {"name": name, "source": f"comfy_assets/workflows/{name}"}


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
            self.assertIn(f"缺少 {missing_key}", _messages(_reject(self, doc)))

    def test_rejects_wrong_kind_for_comfyui(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["kind"] = "llm"
        self.assertIn("image", _messages(_reject(self, doc)))

    def test_runtime_rules_and_reserved_flags(self) -> None:
        doc = _valid_comfy_catalog()
        doc["engines"]["comfyui"]["runtimes"]["rt"]["ref"] = "v0.42.0"
        (reason,) = _reject(self, doc).reasons
        self.assertIn("运行时 rt 的 ref 必须为 40 位", reason.message)
        self.assertIsNone(reason.entry)

        doc_missing = _valid_comfy_catalog()
        doc_missing["models"][0]["engine_args"]["runtime"] = "other"
        (reason,) = _reject(self, doc_missing).reasons
        self.assertEqual(reason.entry, "qwen-image-2.1-uc")
        self.assertIn("'other' 未在 engines.comfyui.runtimes 中定义", reason.message)

        for flag in ("--models-directory", "--max-upload-size"):
            doc2 = _valid_comfy_catalog()
            doc2["models"][0]["engine_args"]["extra_args"] = [flag, "1"]
            self.assertIn(flag, _messages(_reject(self, doc2)))

    def test_max_upload_mb_optional_positive_integer(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["max_upload_mb"] = 512
        entry = _parse(doc).models["qwen-image-2.1-uc"]
        self.assertEqual(entry.to_plan_entry()["engine_args"]["max_upload_mb"], 512)
        for bad in (0, -1, 1.5, "512", True, None):
            d = _valid_comfy_catalog()
            d["models"][0]["engine_args"]["max_upload_mb"] = bad
            self.assertIn("max_upload_mb 必须为正整数", _messages(_reject(self, d)), bad)

    def test_plan_expands_the_named_runtime(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["extra_args"] = ["--fast"]
        args = _parse(doc).models["qwen-image-2.1-uc"].to_plan_entry()["engine_args"]
        self.assertEqual(
            args["comfyui"],
            {
                "repo": "https://github.com/Comfy-Org/ComfyUI.git",
                "ref": "0b05cd8a3683cbf0c291b1472bb8b64da41de9ae",
                "extra_args": ["--fast"],
            },
        )
        self.assertEqual(args["python"], "3.14")
        self.assertEqual(args["torch"]["index"], "https://download.pytorch.org/whl/cu130")
        self.assertEqual(args["extra_packages"], ["gguf==0.19.0", "huggingface_hub[hf_xet]"])
        self.assertNotIn("runtime", args)
        self.assertNotIn("extra_args", args)
        del doc["models"][0]["engine_args"]["extra_args"]  # absent on create: launches with none
        args_none = _parse(doc).models["qwen-image-2.1-uc"].to_plan_entry()["engine_args"]
        self.assertEqual(args_none["comfyui"]["extra_args"], [])

    def test_rejects_path_traversal_and_absolute_target(self) -> None:
        for bad_target in ("../escape.safetensors", "/etc/passwd", "vae/../../evil.bin"):
            doc = _valid_comfy_catalog()
            doc["models"][0]["engine_args"]["files"][1]["target"] = bad_target
            reasons = _reject(self, doc).reasons
            (row_reason,) = [r for r in reasons if "安全相对路径" in r.message]
            self.assertEqual(row_reason.file_index, 1)

    def test_rejects_invalid_file_sha256_and_revision(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["files"][0]["sha256"] = "<placeholder>"
        doc["models"][0]["engine_args"]["files"][2]["revision"] = "main"
        reasons = _reject(self, doc).reasons
        self.assertEqual([r.file_index for r in reasons], [0, 2])
        self.assertIn("64 位", reasons[0].message)
        self.assertIn("40 位", reasons[1].message)

    def test_rejects_duplicate_roles_and_duplicate_targets(self) -> None:
        doc = _valid_comfy_catalog()
        dup = copy.deepcopy(doc["models"][0]["engine_args"]["files"][1])
        dup["target"] = "text_encoders/other.safetensors"
        doc["models"][0]["engine_args"]["files"].append(dup)
        self.assertIn("role 重复", _messages(_reject(self, doc)))

        doc2 = _valid_comfy_catalog()
        doc2["models"][0]["engine_args"]["convert"][0]["target"] = (
            doc2["models"][0]["engine_args"]["files"][1]["target"]
        )
        self.assertIn("target 重复", _messages(_reject(self, doc2)))

    def test_rejects_unknown_convert_source_role(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["convert"][0]["source"] = "missing_role"
        self.assertIn("files[].role", _messages(_reject(self, doc)))

    def test_rejects_placeholder_convert_sha256(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["engine_args"]["convert"][0]["sha256"] = "<待填入>"
        self.assertIn("64 位", _messages(_reject(self, doc)))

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
            message = _messages(_reject(self, doc))
            self.assertIn(field_name, message)
            self.assertIn("nonexistent_weight.safetensors", message)

    def test_b6_rejects_smoke_graph_without_save_image(self) -> None:
        doc = _valid_comfy_catalog()
        del doc["models"][0]["engine_args"]["smoke"]["graph"]["save"]
        self.assertIn("SaveImage", _messages(_reject(self, doc)))

    def test_b3_kind_binds_save_video_and_extended_loaders_cross_check(self) -> None:
        doc = _valid_comfy_catalog()
        doc["models"][0]["kind"] = "video"
        # kind=="video" with only SaveImage must be rejected!
        self.assertIn("SaveVideo", _messages(_reject(self, doc)))

        # Swap to SaveVideo -> passes!
        doc["models"][0]["engine_args"]["smoke"]["graph"]["save"] = {
            "class_type": "SaveVideo",
            "inputs": {"video": ["vae", 0], "filename_prefix": "", "format": "mp4", "format.codec": "h264"},
        }
        cat = _parse(doc)
        self.assertEqual(cat.models["qwen-image-2.1-uc"].kind, ModelKind.video)

        # kind=="image" with only SaveVideo must be rejected!
        doc["models"][0]["kind"] = "image"
        self.assertIn("SaveImage", _messages(_reject(self, doc)))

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
        self.assertEqual(validate_comfy_graph_loaders(good_graph, targets, context="workflow:test.json"), [])

        for bad_nid, bad_field in (("l", "lora_name"), ("d", "model_name"), ("u", "model_name"), ("c", "name")):
            bad_graph = copy.deepcopy(good_graph)
            bad_graph[bad_nid]["inputs"][bad_field] = "undeclared.safetensors"
            (problem,) = validate_comfy_graph_loaders(bad_graph, targets, context="workflow:test.json")
            self.assertIn("undeclared.safetensors", problem)

    def test_custom_nodes_and_workflows_whitelist_validation(self) -> None:
        bad_cases = [
            ("custom_nodes", [{"name": "../bad", "source": "comfy_assets/custom_nodes/routers"}]),
            ("custom_nodes", [{"name": "routers", "source": "https://github.com/evil/repo"}]),
            ("custom_nodes", [{"name": "routers", "source": "manager/evil"}]),
            ("custom_nodes", [{"name": "routers", "source": "comfy_assets/custom_nodes/../escape"}]),
            (
                "custom_nodes",
                [
                    {"name": "dup", "source": "comfy_assets/custom_nodes/a"},
                    {"name": "dup", "source": "comfy_assets/custom_nodes/b"},
                ],
            ),
            ("workflows", [{"name": "not_json.txt", "source": "comfy_assets/workflows/wf.json"}]),
            ("workflows", [{"name": "wf.json", "source": "comfy_assets/custom_nodes/wf.json"}]),
        ]
        for field, bad_val in bad_cases:
            d = _valid_comfy_catalog()
            d["models"][0]["engine_args"][field] = bad_val
            with self.assertRaises(CatalogLoadError, msg=f"should reject {field}={bad_val}"):
                _parse(d)

    def test_declared_assets_must_exist_in_the_repository(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            assets = _AssetRoot(td)
            doc = _valid_comfy_catalog()
            args = doc["models"][0]["engine_args"]
            args["custom_nodes"] = [assets.node("routers")]
            args["workflows"] = [assets.workflow("wf.json", _workflow())]
            _parse(doc, assets.root)

            args["custom_nodes"] = [assets.node("no_init", init=False), {"name": "gone", "source": "comfy_assets/custom_nodes/gone"}]
            args["workflows"] = [
                {"name": "missing.json", "source": "comfy_assets/workflows/missing.json"},
                assets.workflow("broken.json", "{not json"),
                assets.workflow("list.json", "[]"),
            ]
            messages = [r.message for r in _reject(self, doc, assets.root).reasons]
        self.assertEqual(len(messages), 5, messages)
        self.assertIn("custom_node no_init 在仓库中不存在或缺少 __init__.py", messages[0])
        self.assertIn("custom_node gone 在仓库中不存在或缺少 __init__.py", messages[1])
        self.assertIn("workflow missing.json 在仓库中不存在", messages[2])
        self.assertIn("workflow broken.json 不是有效 JSON", messages[3])
        self.assertIn("workflow list.json 顶层必须是 JSON 对象", messages[4])

    def test_every_declared_workflow_loader_names_match_the_model_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            assets = _AssetRoot(td)
            bad = _workflow()
            bad["vae"]["inputs"]["vae_name"] = "someone_elses_vae.safetensors"
            doc = _valid_comfy_catalog()
            doc["models"][0]["engine_args"]["workflows"] = [
                assets.workflow("ok.json", _workflow()),
                assets.workflow("other.json", bad),
            ]
            (reason,) = _reject(self, doc, assets.root).reasons
        self.assertEqual(reason.entry, "qwen-image-2.1-uc")
        self.assertIn("workflow:other.json", reason.message)
        self.assertIn("vae_name='someone_elses_vae.safetensors'", reason.message)

    def test_at_most_one_entry_workflow_and_its_class_in_the_smoke_graph(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            assets = _AssetRoot(td)
            doc = _valid_comfy_catalog()
            args = doc["models"][0]["engine_args"]
            graph = args["smoke"]["graph"]
            graph["router"] = {"class_type": "ImageRouter", "inputs": {"prompt": "x"}}
            args["workflows"] = [
                assets.workflow("entry.json", _workflow(entry_class="ImageRouter")),
                assets.workflow("plain.json", _workflow()),
            ]
            _parse(doc, assets.root)

            del graph["router"]
            (reason,) = _reject(self, doc, assets.root).reasons
            self.assertIn("smoke.graph 必须使用工作流 entry.json 的入口节点 ImageRouter", reason.message)

            graph["router"] = {"class_type": "ImageRouter", "inputs": {"prompt": "x"}}
            args["workflows"].append(assets.workflow("second.json", _workflow(entry_class="ImageRouter")))
            (reason,) = _reject(self, doc, assets.root).reasons
            self.assertIn("最多只能声明一个带入口节点的工作流，当前有：entry.json、second.json", reason.message)

            two_marks = _workflow(entry_class="ImageRouter")
            two_marks["unet"]["_meta"] = {"colab_entry": True}
            args["workflows"] = [assets.workflow("two.json", two_marks)]
            (reason,) = _reject(self, doc, assets.root).reasons
            self.assertIn("workflow two.json 入口标记无效", reason.message)


if __name__ == "__main__":
    unittest.main()
