"""Unit tests for models.json catalog loading, validation dispatch, and last-good retention."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from manager.catalog import (
    CatalogLoadError,
    CatalogStore,
    ENGINE_VALIDATORS,
    load_catalog,
    parse_catalog_text,
)
from manager.contract import EngineName, ModelKind, ROUTE_PREFIX
from tests.fixtures.catalog import REAL_CATALOG_PATH, load_real_catalog_dict, write_catalog_copy


class TestCatalog(unittest.TestCase):
    def test_load_real_catalog_valid(self) -> None:
        cat = load_catalog(REAL_CATALOG_PATH)
        self.assertEqual(cat.platform.max_machines_per_account, 2)
        self.assertTrue(cat.gpus["G4"].disk_estimated)
        self.assertEqual(cat.gpus["G4"].vram_gib, 96.0)
        self.assertEqual(cat.engines[EngineName.vllm].disk_gib, 12.0)
        self.assertEqual(cat.engines[EngineName.comfyui].disk_gib, 8.0)
        expected_ids = {
            "qwen3.8-27b-uc-1m",
            "qwen3.8-27b-uc-512k",
            "qwen3.8-27b-official-1m",
            "qwen3-8b-fp8",
            "qwen-image-2.1-uc",
            "minimax-h3",
        }
        self.assertEqual(set(cat.models), expected_ids)
        for entry in cat.models.values():
            self.assertEqual(entry.route_prefix, ROUTE_PREFIX[entry.kind])
            if entry.engine == EngineName.vllm:
                assert entry.revision is not None
                self.assertEqual(len(entry.revision), 40)
            elif entry.id == "qwen-image-2.1-uc":
                self.assertIsNone(entry.revision)
                self.assertEqual(entry.engine, EngineName.comfyui)
                self.assertEqual(entry.kind, ModelKind.image)
                self.assertEqual(entry.disk_gib, 66.0)
                self.assertEqual(entry.vram_gib, 60.0)
                self.assertEqual(entry.deploy_deadline_minutes, 60.0)
                self.assertEqual(len(entry.engine_args["files"]), 7)
                self.assertEqual(len(entry.engine_args["smoke"]["graph"]), 19)
                conv = entry.engine_args["convert"][0]
                self.assertEqual(conv["bytes"], 14230284584)
                self.assertEqual(
                    conv["sha256"],
                    "faa442cc1a1724dd1972aadbdad782e998053e97948f9dde4a4fc341bcb6b21f",
                )
            elif entry.id == "minimax-h3":
                self.assertIsNone(entry.revision)
                self.assertEqual(entry.engine, EngineName.comfyui)
                self.assertEqual(entry.kind, ModelKind.video)
                self.assertEqual(entry.disk_gib, 75.0)
                self.assertEqual(entry.vram_gib, 80.0)
                self.assertEqual(entry.deploy_deadline_minutes, 90.0)
                self.assertEqual(entry.engine_args["max_run_minutes"], 60)
                self.assertEqual(len(entry.engine_args["files"]), 11)
                self.assertEqual(
                    sum(int(f["bytes"]) for f in entry.engine_args["files"]),
                    73_663_054_947,
                )
                self.assertEqual(len(entry.engine_args["smoke"]["graph"]), 19)
                self.assertEqual(
                    entry.engine_args["smoke"]["graph"]["save"]["class_type"], "SaveVideo"
                )
            else:
                self.fail(f"unexpected catalog entry: {entry.id}")

        # Decision #13/#17: qwen-image-2.1-uc & minimax-h3 share identical ComfyUI runtime tuple.
        from agent.engines.comfy import _runtime_spec_from_entry
        from comfy_assets.workflows import build_h3_workflow
        from manager import vm
        from manager.catalog_comfy import validate_comfy_graph_loaders

        img_spec = _runtime_spec_from_entry(cat.models["qwen-image-2.1-uc"].to_plan_entry())
        vid_spec = _runtime_spec_from_entry(cat.models["minimax-h3"].to_plan_entry())
        self.assertEqual(img_spec, vid_spec)
        self.assertEqual(vid_spec["ref"], "da8bd08e48deee74d9f6c3bc00aed365b00ec209")

        # Real-repo cross-check: minimax-h3 declared assets exist on disk, match build(), and pass shared loader check.
        project_root = REAL_CATALOG_PATH.parent
        h3_entry = cat.models["minimax-h3"]
        wf_disk = (project_root / h3_entry.engine_args["workflows"][0]["source"]).read_text(
            encoding="utf-8"
        )
        import json

        wf_doc = json.loads(wf_disk)
        self.assertEqual(wf_doc, build_h3_workflow.build())
        declared_targets = [f["target"] for f in h3_entry.engine_args["files"]]
        validate_comfy_graph_loaders(
            wf_doc, declared_targets, context="workflow:h3_auto_api.json", entry_id="minimax-h3"
        )
        extra = vm.collect_comfy_bundle_files(
            project_root,
            {"instances": [{"entry_id": "minimax-h3", "engine": "comfyui", "entry": h3_entry.to_plan_entry()}]},
        )
        self.assertIn("comfy_assets/.manifest.json", extra)
        self.assertIn("comfy_assets/custom_nodes/h3_router/__init__.py", extra)
        self.assertIn("comfy_assets/workflows/h3_auto_api.json", extra)

    def test_json_syntax_error_reports_line(self) -> None:
        bad = '{\n  "platform": {\n    "max_machines_per_account": 1\n  },\n  broken\n}'
        with self.assertRaises(CatalogLoadError) as ctx:
            parse_catalog_text(bad)
        self.assertEqual(ctx.exception.line, 5)
        self.assertIsNone(ctx.exception.entry)

    def test_schema_error_reports_line_and_entry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = write_catalog_copy(
                Path(td) / "models.json",
                lambda d: d["models"][1].pop("disk_gib"),
            )
            with self.assertRaises(CatalogLoadError) as ctx:
                load_catalog(p)
        self.assertEqual(ctx.exception.entry, "qwen3.8-27b-uc-512k")
        self.assertIsNotNone(ctx.exception.line)
        self.assertGreater(ctx.exception.line, 1)

    def test_duplicate_served_name_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            def dup(d: dict) -> None:
                d["models"][1]["served_name"] = d["models"][0]["served_name"]

            p = write_catalog_copy(Path(td) / "models.json", dup)
            with self.assertRaises(CatalogLoadError) as ctx:
                load_catalog(p)
        self.assertEqual(ctx.exception.entry, "qwen3.8-27b-uc-512k")
        self.assertIn("served_name", ctx.exception.message)

    def test_unregistered_engine_rejected(self) -> None:
        saved = ENGINE_VALIDATORS.pop(EngineName.comfyui, None)
        try:
            with tempfile.TemporaryDirectory() as td:
                def use_comfy(d: dict) -> None:
                    d["engines"]["comfyui"] = {"disk_gib": 8}
                    d["models"][0]["engine"] = "comfyui"

                p = write_catalog_copy(Path(td) / "models.json", use_comfy)
                with self.assertRaises(CatalogLoadError) as ctx:
                    load_catalog(p)
            self.assertEqual(ctx.exception.entry, "qwen3.8-27b-uc-1m")
            self.assertIn("校验器", ctx.exception.message)
        finally:
            if saved is not None:
                ENGINE_VALIDATORS[EngineName.comfyui] = saved

    def test_vllm_kind_prefix_and_reserved_flags_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_kind = write_catalog_copy(
                Path(td) / "bad_kind.json",
                lambda d: d["models"][0].__setitem__("kind", ModelKind.image.value),
            )
            with self.assertRaises(CatalogLoadError) as ctx1:
                load_catalog(p_kind)
            self.assertIn("llm", ctx1.exception.message)

            p_flag = write_catalog_copy(
                Path(td) / "bad_flag.json",
                lambda d: d["models"][0]["engine_args"]["extra_args"].extend(["--port", "9000"]),
            )
            with self.assertRaises(CatalogLoadError) as ctx2:
                load_catalog(p_flag)
            self.assertIn("--port", ctx2.exception.message)

    def test_invalid_platform_and_disk_estimated_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = write_catalog_copy(
                Path(td) / "bad_plat.json",
                lambda d: d["platform"].__setitem__("max_machines_per_account", True),
            )
            with self.assertRaises(CatalogLoadError):
                load_catalog(p1)

            p2 = write_catalog_copy(
                Path(td) / "bad_est.json",
                lambda d: d["gpus"]["G4"].__setitem__("disk_estimated", "yes"),
            )
            with self.assertRaises(CatalogLoadError):
                load_catalog(p2)

    def test_store_retains_last_good_on_reload_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = write_catalog_copy(Path(td) / "models.json")
            store = CatalogStore(path)
            first = store.reload()
            self.assertIsNotNone(first)
            self.assertFalse(store.has_error)

            # Corrupt file; last_good models/gpus must remain intact in view().
            path.write_text("{bad json", encoding="utf-8")
            after_err = store.reload()
            self.assertIs(after_err, first)
            self.assertTrue(store.has_error)
            view = store.view()
            self.assertIsNotNone(view.error)
            self.assertEqual(len(view.models), len(load_real_catalog_dict()["models"]))

            # Repair file; error clears.
            write_catalog_copy(path)
            repaired = store.reload()
            self.assertIsNotNone(repaired)
            self.assertFalse(store.has_error)
            self.assertIsNone(store.view().error)

    def test_missing_file_sets_error_without_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = CatalogStore(Path(td) / "missing.json")
            self.assertIsNone(store.reload())
            self.assertTrue(store.has_error)
            view = store.view()
            self.assertIsNotNone(view.error)
            self.assertEqual(view.models, [])


if __name__ == "__main__":
    unittest.main()
