"""Unit tests for models.json catalog loading, the one validator, plans, and last-good retention."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from manager import catalog_doc, placement
from manager.catalog import CatalogLoadError, CatalogStore, load_catalog, parse_catalog_text
from manager.contract import ActionView, CatalogUsageView, EngineName, ModelKind, ROUTE_PREFIX
from tests.fixtures.catalog import (
    PROJECT_ROOT,
    REAL_CATALOG_PATH,
    load_real_catalog_dict,
    own_names,
    write_catalog_copy,
)

PLAN_GOLDEN = PROJECT_ROOT / "tests" / "fixtures" / "plan_golden.json"
# engine_args keys this work changes on purpose in a ComfyUI plan (A3); nothing else may differ.
PLAN_KEYS_CHANGED_ON_PURPOSE: dict[str, set[str]] = {
    "minimax-h3": {"custom_nodes", "smoke", "max_upload_mb"},
    "qwen-image-2.1-uc": {"custom_nodes", "workflows", "smoke"},
}


def _NO_USAGE(_model_id: str) -> tuple[CatalogUsageView, ActionView, ActionView]:
    return CatalogUsageView(), ActionView(allowed=True), ActionView(allowed=True)


def _messages(exc: CatalogLoadError) -> str:
    return " | ".join(r.message for r in exc.reasons)


class TestCatalog(unittest.TestCase):
    def test_load_real_catalog_valid(self) -> None:
        cat = load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT)
        self.assertTrue(cat.gpus["G4"].disk_estimated)
        self.assertEqual(cat.gpus["G4"].vram_gib, 96.0)
        # the shapes the official CLI offers (A100, T4); G4 is not: this account's backend refused it (README §5)
        self.assertEqual({g.id for g in cat.gpus.values() if g.high_mem_offered}, {"A100", "T4"})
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
                self.assertEqual(entry.disk_gib, 68.0)
                self.assertEqual(entry.vram_gib, 20.0)  # the smallest card it was verified on: an L4 (22 GB)
                self.assertEqual(entry.deploy_deadline_minutes, 60.0)
                self.assertEqual(len(entry.engine_args["files"]), 7)
                self.assertEqual(len(entry.engine_args["smoke"]["graph"]), 20)
                self.assertEqual(entry.engine_args["smoke"]["graph"]["router"]["class_type"], "QwenImageRouter")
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

        # Both ComfyUI models name the one runtime; the plan carries it expanded (agent reads it).
        from agent.engines.comfy import _runtime_spec_from_entry
        from comfy_assets.workflows import build_h3_workflow
        from manager import vm
        from manager.catalog_comfy import validate_comfy_graph_loaders

        self.assertEqual(set(cat.runtimes), {"comfyui-cu130"})
        self.assertIs(cat.models["qwen-image-2.1-uc"].runtime, cat.runtimes["comfyui-cu130"])
        self.assertIs(cat.models["minimax-h3"].runtime, cat.runtimes["comfyui-cu130"])
        img_spec = _runtime_spec_from_entry(cat.models["qwen-image-2.1-uc"].to_plan_entry())
        vid_spec = _runtime_spec_from_entry(cat.models["minimax-h3"].to_plan_entry())
        self.assertEqual(img_spec, vid_spec)
        self.assertEqual(vid_spec["ref"], "da8bd08e48deee74d9f6c3bc00aed365b00ec209")

        # Real-repo cross-check: minimax-h3 declared assets exist on disk, match build(), and pass shared loader check.
        project_root = PROJECT_ROOT
        h3_entry = cat.models["minimax-h3"]
        wf_disk = (project_root / h3_entry.engine_args["workflows"][0]["source"]).read_text(
            encoding="utf-8"
        )
        wf_doc = json.loads(wf_disk)
        self.assertEqual(wf_doc, build_h3_workflow.build())
        declared_targets = [f["target"] for f in h3_entry.engine_args["files"]]
        self.assertEqual(
            validate_comfy_graph_loaders(wf_doc, declared_targets, context="workflow:h3_auto_api.json"), []
        )
        extra = vm.collect_comfy_bundle_files(
            project_root,
            {"instances": [{"entry_id": "minimax-h3", "engine": "comfyui", "entry": h3_entry.to_plan_entry()}]},
        )
        self.assertIn("comfy_assets/.manifest.json", extra)
        self.assertIn("comfy_assets/custom_nodes/colab_routers/__init__.py", extra)
        self.assertIn("comfy_assets/workflows/h3_auto_api.json", extra)

    def test_the_high_memory_offer_is_shown_and_an_older_catalogs_keys_still_load(self) -> None:
        def older(d: dict) -> None:  # written before: the cap of every account, and the shape always requested
            d["platform"] = {"max_machines_per_account": 2}
            d["gpus"]["G4"]["high_mem"] = True
            d["gpus"]["A100"]["high_mem"] = False  # the newer key wins where both are written
        with tempfile.TemporaryDirectory() as td:
            path = write_catalog_copy(Path(td) / "older.json", older)
            store = CatalogStore(path, PROJECT_ROOT)
            store.reload()
            self.assertFalse(store.has_error, store.error)
            view = store.view(_NO_USAGE)
            self.assertEqual({g.id for g in view.gpus if g.high_mem_offered}, {"G4", "A100", "T4"})  # the page shows it
            self.assertNotIn("max_machines_per_account", view.model_dump())  # the cap is the account's (README 账号)

    def test_plans_equal_golden_except_keys_changed_on_purpose(self) -> None:
        """A3: plans captured before the runtime migration (tests/fixtures/plan_golden.json)."""
        golden = json.loads(PLAN_GOLDEN.read_text(encoding="utf-8"))["plans"]
        cat = load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT)
        self.assertEqual(set(golden), set(cat.models))
        for model_id, old_plan in golden.items():
            with self.subTest(model=model_id):
                new_plan = placement.instance_plan(
                    machine_id="golden-m1",
                    deployment_id="golden0000000000",
                    gpu=cat.gpus["G4"],
                    entries=[cat.models[model_id]],
                    served=own_names(cat),
                    engines=cat.engines,
                    idle_minutes=30,
                )
                new_plan = json.loads(json.dumps(new_plan))
                new_args = new_plan["instances"][0]["entry"].pop("engine_args")
                old_args = old_plan["instances"][0]["entry"].pop("engine_args")
                self.assertEqual(new_plan, old_plan)
                changed = {k for k in set(new_args) | set(old_args) if new_args.get(k) != old_args.get(k)}
                self.assertEqual(changed, PLAN_KEYS_CHANGED_ON_PURPOSE.get(model_id, set()))
        self.assertEqual(cat.models["minimax-h3"].to_plan_entry()["engine_args"]["max_upload_mb"], 512)
        self.assertNotIn("max_upload_mb", cat.models["qwen-image-2.1-uc"].to_plan_entry()["engine_args"])

    def test_json_syntax_error_reports_line(self) -> None:
        bad = '{\n  "platform": {\n    "max_machines_per_account": 1\n  },\n  broken\n}'
        with self.assertRaises(CatalogLoadError) as ctx:
            parse_catalog_text(bad, PROJECT_ROOT)
        (reason,) = ctx.exception.reasons
        self.assertEqual(reason.line, 5)
        self.assertIsNone(reason.entry)

    def test_schema_error_reports_line_and_entry(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = write_catalog_copy(
                Path(td) / "models.json",
                lambda d: d["models"][1].pop("disk_gib"),
            )
            with self.assertRaises(CatalogLoadError) as ctx:
                load_catalog(p, PROJECT_ROOT)
        (reason,) = ctx.exception.reasons
        self.assertEqual(reason.entry, "qwen3.8-27b-uc-512k")
        self.assertIsNotNone(reason.line)
        self.assertGreater(reason.line, 1)
        self.assertIn("disk_gib", reason.message)

    def test_every_reason_is_reported_at_once(self) -> None:
        def break_three(d: dict) -> None:
            d["gpus"]["G4"]["vram_gib"] = 0
            d["models"][0].pop("name")
            d["models"][3]["engine_args"]["max_model_len"] = -1

        with tempfile.TemporaryDirectory() as td:
            p = write_catalog_copy(Path(td) / "models.json", break_three)
            with self.assertRaises(CatalogLoadError) as ctx:
                load_catalog(p, PROJECT_ROOT)
        reasons = ctx.exception.reasons
        self.assertEqual(len(reasons), 3, _messages(ctx.exception))
        self.assertEqual([r.entry for r in reasons], ["G4", "qwen3.8-27b-uc-1m", "qwen3-8b-fp8"])
        self.assertTrue(all(r.retryable is False and r.file_index is None for r in reasons))
        self.assertIn("另有 2 项问题", ctx.exception.summary)

    def test_duplicate_served_name_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            def dup(d: dict) -> None:
                d["models"][1]["served_name"] = d["models"][0]["served_name"]

            p = write_catalog_copy(Path(td) / "models.json", dup)
            with self.assertRaises(CatalogLoadError) as ctx:
                load_catalog(p, PROJECT_ROOT)
        (reason,) = ctx.exception.reasons
        self.assertEqual(reason.entry, "qwen3.8-27b-uc-512k")
        self.assertIn("served_name", reason.message)

    def test_vllm_kind_prefix_reserved_flags_and_40hex_revision_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p_kind = write_catalog_copy(
                Path(td) / "bad_kind.json",
                lambda d: d["models"][0].__setitem__("kind", ModelKind.image.value),
            )
            with self.assertRaises(CatalogLoadError) as ctx1:
                load_catalog(p_kind, PROJECT_ROOT)
            self.assertIn("llm", _messages(ctx1.exception))

            p_flag = write_catalog_copy(
                Path(td) / "bad_flag.json",
                lambda d: d["models"][0]["engine_args"]["extra_args"].extend(["--port", "9000"]),
            )
            with self.assertRaises(CatalogLoadError) as ctx2:
                load_catalog(p_flag, PROJECT_ROOT)
            self.assertIn("--port", _messages(ctx2.exception))

            for revision in ("main", "v1.0", "ABCDEF" + "0" * 34, "a" * 39):
                p_rev = write_catalog_copy(
                    Path(td) / "bad_rev.json",
                    lambda d, r=revision: d["models"][2].__setitem__("revision", r),
                )
                with self.assertRaises(CatalogLoadError, msg=revision) as ctx3:
                    load_catalog(p_rev, PROJECT_ROOT)
                (reason,) = ctx3.exception.reasons
                self.assertEqual(reason.entry, "qwen3.8-27b-official-1m")
                self.assertIn("40 位", reason.message)

    def test_old_inline_runtime_shape_rejected_naming_the_entry(self) -> None:
        def inline(d: dict) -> None:
            runtime = d["engines"]["comfyui"]["runtimes"]["comfyui-cu130"]
            args = d["models"][5]["engine_args"]
            del args["runtime"]
            args["comfyui"] = {"repo": runtime["repo"], "ref": runtime["ref"], "extra_args": []}
            args["python"] = runtime["python"]
            args["torch"] = runtime["torch"]
            args["extra_packages"] = runtime["extra_packages"]

        with tempfile.TemporaryDirectory() as td:
            p = write_catalog_copy(Path(td) / "models.json", inline)
            with self.assertRaises(CatalogLoadError) as ctx:
                load_catalog(p, PROJECT_ROOT)
        (reason,) = ctx.exception.reasons
        self.assertEqual(reason.entry, "minimax-h3")
        self.assertIn("条目 minimax-h3 使用了旧的内联运行时格式", reason.message)
        self.assertIn("engines.comfyui.runtimes", reason.message)

    def test_invalid_gpu_flags_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p2 = write_catalog_copy(
                Path(td) / "bad_est.json",
                lambda d: d["gpus"]["G4"].__setitem__("disk_estimated", "yes"),
            )
            with self.assertRaises(CatalogLoadError):
                load_catalog(p2, PROJECT_ROOT)

            for key in ("high_mem_offered", "high_mem"):
                p3 = write_catalog_copy(Path(td) / "bad_hm.json", lambda d, k=key: d["gpus"]["G4"].__setitem__(k, "yes"))
                with self.assertRaises(CatalogLoadError, msg=key) as bad_hm:
                    load_catalog(p3, PROJECT_ROOT)
                self.assertEqual(_messages(bad_hm.exception), f"GPU G4 的 {key} 必须为布尔值")

    def test_store_retains_last_good_on_reload_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = write_catalog_copy(Path(td) / "models.json")
            store = CatalogStore(path, PROJECT_ROOT)
            first = store.reload()
            self.assertIsNotNone(first)
            self.assertFalse(store.has_error)

            # Corrupt file; last_good models/gpus must remain intact in view().
            path.write_text("{bad json", encoding="utf-8")
            after_err = store.reload()
            self.assertEqual(store.fingerprint, catalog_doc.fingerprint("{bad json"))  # what was read
            self.assertIs(after_err, first)
            self.assertTrue(store.has_error)
            view = store.view(_NO_USAGE)
            self.assertIsNotNone(view.error)
            self.assertEqual(len(view.models), len(load_real_catalog_dict()["models"]))

            # Repair file; error clears.
            write_catalog_copy(path)
            repaired = store.reload()
            self.assertIsNotNone(repaired)
            self.assertFalse(store.has_error)
            self.assertIsNone(store.view(_NO_USAGE).error)

    def test_missing_file_sets_error_without_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = CatalogStore(Path(td) / "missing.json", PROJECT_ROOT)
            self.assertIsNone(store.reload())
            self.assertTrue(store.has_error)
            view = store.view(_NO_USAGE)
            self.assertIsNotNone(view.error)
            self.assertEqual(view.models, [])


if __name__ == "__main__":
    unittest.main()
