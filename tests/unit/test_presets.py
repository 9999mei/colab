"""Unit tests for manager/presets.py CRUD, preset_busy guards, and placement.fit delegation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from manager.catalog import load_catalog
from manager.contract import (
    ApiError,
    AuthStatus,
    ErrorCode,
    FitReasonCode,
    PresetDraft,
    PresetMachineDraft,
)
from manager.placement import AccountFacts
from manager.presets import PresetManager, apply_create_in_doc, apply_update_in_doc, same_draft
from manager.store import JsonStore
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH


def _sample_draft(name: str = "日常对话", gpu: str = "G4", models: list[str] | None = None) -> PresetDraft:
    return PresetDraft(
        name=name,
        idle_minutes=30,
        machines=[
            PresetMachineDraft(
                account="a1@example.test",
                gpu=gpu,
                models=models or ["qwen3-8b-fp8"],
            )
        ],
    )


class TestPresets(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT)

    def test_preset_crud_create_get_update_delete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = PresetManager(JsonStore(Path(td) / "state.json", dict))
            pid = mgr.create(_sample_draft("初始预设"))
            rec = mgr.get(pid)
            self.assertEqual(rec.name, "初始预设")
            self.assertEqual(len(mgr.list_presets()), 1)

            updated = mgr.update(pid, _sample_draft("修改后", gpu="L4"), is_busy_fn=lambda _id: False)
            self.assertEqual(updated.name, "修改后")
            self.assertEqual(updated.machines[0].gpu, "L4")

            mgr.delete(pid, is_busy_fn=lambda _id: False)
            self.assertEqual(mgr.list_presets(), [])

    def test_a_machine_keeps_its_high_memory_choice_and_an_older_preset_reads_as_standard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            store = JsonStore(Path(td) / "state.json", dict)
            mgr = PresetManager(store)
            draft = PresetDraft(name="两台", idle_minutes=30, machines=[
                PresetMachineDraft(account="a1@example.test", gpu="A100", models=["qwen3-8b-fp8"], high_mem=True),
                PresetMachineDraft(account="a1@example.test", gpu="A100", models=["qwen3-8b-fp8"]),
            ])
            pid = mgr.create(draft)
            self.assertEqual([m.high_mem for m in mgr.get(pid).machines], [True, False])
            self.assertTrue(same_draft(mgr.get(pid).to_draft(), draft))
            flipped = draft.model_copy(update={"machines": [draft.machines[1], draft.machines[0]]})
            self.assertFalse(same_draft(flipped, draft))  # the same machines but each in the other shape
            # a preset saved before the choice existed (no high_mem key) is read as the standard shape
            store.update(lambda d: [m.pop("high_mem") for m in d["presets"][pid]["machines"]])
            self.assertEqual([m.high_mem for m in mgr.get(pid).machines], [False, False])

    def test_update_and_delete_blocked_with_409_when_preset_busy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = PresetManager(JsonStore(Path(td) / "state.json", dict))
            pid = mgr.create(_sample_draft("运行中预设"))

            with self.assertRaises(ApiError) as ctx1:
                mgr.update(pid, _sample_draft("想改名"), is_busy_fn=lambda x: x == pid)
            self.assertEqual(ctx1.exception.code, ErrorCode.preset_busy)
            self.assertEqual(mgr.get(pid).name, "运行中预设")

            with self.assertRaises(ApiError) as ctx2:
                mgr.delete(pid, is_busy_fn=lambda x: x == pid)
            self.assertEqual(ctx2.exception.code, ErrorCode.preset_busy)
            self.assertEqual(len(mgr.list_presets()), 1)

    def test_missing_preset_raises_404(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = PresetManager(JsonStore(Path(td) / "state.json", dict))
            with self.assertRaises(ApiError) as ctx:
                mgr.get("p-missing")
            self.assertEqual(ctx.exception.code, ErrorCode.not_found)

    def test_check_delegates_to_placement_fit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            mgr = PresetManager(JsonStore(Path(td) / "state.json", dict))
            acct = AccountFacts(
                email="a1@example.test",
                auth=AuthStatus.ok,
                balance=100.0,
                threshold=10.0,
                eligible_gpus=frozenset({"G4"}),
                unmanaged_count=0,
            )
            ok_res = mgr.check(
                _sample_draft("可放"),
                catalog=self.catalog,
                catalog_error=None,
                accounts={"a1@example.test": acct},
                active_machines=[],
            )
            self.assertTrue(ok_res.ok)

            over_res = mgr.check(
                _sample_draft(
                    "超显存",
                    gpu="G4",
                    models=["qwen3.8-27b-uc-1m", "qwen3.8-27b-official-1m"],
                ),
                catalog=self.catalog,
                catalog_error=None,
                accounts={"a1@example.test": acct},
                active_machines=[],
            )
            self.assertFalse(over_res.ok)
            self.assertIn(FitReasonCode.vram_over, [r.code for r in over_res.reasons])

    def test_same_draft_normalization_and_in_doc_mutators(self) -> None:
        d1 = _sample_draft("日常对话", gpu="G4", models=["qwen3-8b-fp8"])
        d_case = PresetDraft(
            name="日常对话",
            idle_minutes=30,
            machines=[
                PresetMachineDraft(
                    account="  A1@Example.Test ",
                    gpu="G4",
                    models=["qwen3-8b-fp8"],
                )
            ],
        )
        self.assertTrue(same_draft(d1, d_case))
        self.assertFalse(same_draft(d1, _sample_draft("日常对话", gpu="L4", models=["qwen3-8b-fp8"])))
        self.assertFalse(same_draft(d1, _sample_draft("改名", gpu="G4", models=["qwen3-8b-fp8"])))

        doc: dict = {}
        pid = apply_create_in_doc(doc, d1)
        self.assertIn(pid, doc["presets"])
        apply_update_in_doc(doc, pid, _sample_draft("已更新", gpu="L4"))
        self.assertEqual(doc["presets"][pid]["name"], "已更新")
        self.assertEqual(doc["presets"][pid]["machines"][0]["gpu"], "L4")
        with self.assertRaises(ApiError) as ctx:
            apply_update_in_doc(doc, "p-nope", d1)
        self.assertEqual(ctx.exception.code, ErrorCode.not_found)


if __name__ == "__main__":
    unittest.main()
