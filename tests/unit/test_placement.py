"""Unit tests for pure resource-fit checks, VRAM share allocation, and plan generation."""

from __future__ import annotations

import unittest

from manager.catalog import CatalogLoadError, EngineSpec, ModelEntry, load_catalog
from manager.contract import (
    AuthStatus,
    CatalogReasonView,
    EngineName,
    FitReasonCode,
    ModelKind,
    PresetDraft,
    PresetMachineDraft,
)
from manager.placement import (
    AccountFacts,
    ActiveMachineInfo,
    GPU_UTIL_CEILING,
    VllmVramShort,
    fit,
    instance_plan,
    vram_shares,
)
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH


def _ok_account(email: str = "acct1@example.test", **overrides) -> AccountFacts:
    defaults = dict(
        email=email,
        auth=AuthStatus.ok,
        balance=100.0,
        threshold=10.0,
        eligible_gpus=frozenset({"G4", "A100", "L4", "T4"}),
        unmanaged_count=0,
    )
    defaults.update(overrides)
    return AccountFacts(**defaults)


def _draft(machines: list[PresetMachineDraft]) -> PresetDraft:
    return PresetDraft(name="test", idle_minutes=30, machines=machines)


class TestPlacement(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT)

    def test_fit_ok_and_engine_disk_counted_once(self) -> None:
        draft = _draft(
            [
                PresetMachineDraft(
                    account="acct1@example.test",
                    gpu="G4",
                    models=["qwen3.8-27b-uc-1m", "qwen3-8b-fp8"],
                )
            ]
        )
        res = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account()},
            active_machines=[],
        )
        self.assertTrue(res.ok)
        self.assertEqual(res.reasons, [])
        m = res.machines[0]
        self.assertEqual(m.vram.need, 83.0)
        self.assertEqual(m.vram.have, 96.0)
        # Engine disk (12 GiB) counted once + 31 + 10 = 53 GiB.
        self.assertEqual(m.disk.need, 53.0)
        self.assertEqual(m.disk.have, 235.0)
        self.assertTrue(m.disk.estimated)

    def test_reason_catalog_error(self) -> None:
        draft = _draft(
            [PresetMachineDraft(account="acct1@example.test", gpu="G4", models=["qwen3-8b-fp8"])]
        )
        err = CatalogLoadError([CatalogReasonView(message="语法错", line=3)])
        res_none = fit(
            draft,
            catalog=None,
            catalog_error=err,
            accounts={"acct1@example.test": _ok_account()},
            active_machines=[],
        )
        self.assertFalse(res_none.ok)
        self.assertIn(FitReasonCode.catalog_error, [r.code for r in res_none.reasons])

        res_kept = fit(
            draft,
            catalog=self.catalog,
            catalog_error=err,
            accounts={"acct1@example.test": _ok_account()},
            active_machines=[],
        )
        self.assertFalse(res_kept.ok)
        self.assertFalse(res_kept.machines[0].ok)
        self.assertIn(FitReasonCode.catalog_error, [r.code for r in res_kept.reasons])

    def test_reason_unknown_model(self) -> None:
        draft = _draft(
            [PresetMachineDraft(account="acct1@example.test", gpu="G4", models=["no-such-model"])]
        )
        res = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account()},
            active_machines=[],
        )
        self.assertFalse(res.ok)
        self.assertIn(FitReasonCode.unknown_model, [r.code for r in res.machines[0].reasons])

    def test_reason_unknown_account(self) -> None:
        draft = _draft(
            [PresetMachineDraft(account="ghost@example.test", gpu="G4", models=["qwen3-8b-fp8"])]
        )
        res = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account()},
            active_machines=[],
        )
        self.assertFalse(res.ok)
        self.assertIn(FitReasonCode.unknown_account, [r.code for r in res.machines[0].reasons])

    def test_reason_gpu_unknown(self) -> None:
        draft = _draft(
            [PresetMachineDraft(account="acct1@example.test", gpu="RTX9999", models=["qwen3-8b-fp8"])]
        )
        res = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account(eligible_gpus=frozenset({"RTX9999"}))},
            active_machines=[],
        )
        self.assertFalse(res.ok)
        self.assertIsNone(res.machines[0].vram.have)
        self.assertIn(FitReasonCode.gpu_unknown, [r.code for r in res.machines[0].reasons])

    def test_reason_vram_over(self) -> None:
        draft = _draft(
            [
                PresetMachineDraft(
                    account="acct1@example.test",
                    gpu="G4",
                    models=["qwen3.8-27b-uc-1m", "qwen3.8-27b-official-1m"],
                )
            ]
        )
        res = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account()},
            active_machines=[],
        )
        self.assertFalse(res.ok)
        self.assertIn(FitReasonCode.vram_over, [r.code for r in res.machines[0].reasons])

    def test_reason_disk_over(self) -> None:
        # On T4 (disk 78 GiB): 12 + 31 + 31 + 10 = 84 > 78
        draft = _draft(
            [
                PresetMachineDraft(
                    account="acct1@example.test",
                    gpu="T4",
                    models=["qwen3.8-27b-uc-1m", "qwen3.8-27b-official-1m", "qwen3-8b-fp8"],
                )
            ]
        )
        res = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account()},
            active_machines=[],
        )
        self.assertFalse(res.ok)
        self.assertIn(FitReasonCode.disk_over, [r.code for r in res.machines[0].reasons])

    def test_reason_auth_required(self) -> None:
        draft = _draft(
            [PresetMachineDraft(account="acct1@example.test", gpu="G4", models=["qwen3-8b-fp8"])]
        )
        res = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account(auth=AuthStatus.reauth_required)},
            active_machines=[],
        )
        self.assertFalse(res.ok)
        self.assertIn(FitReasonCode.auth_required, [r.code for r in res.machines[0].reasons])

    def test_reason_gpu_ineligible(self) -> None:
        draft = _draft(
            [PresetMachineDraft(account="acct1@example.test", gpu="H100", models=["qwen3-8b-fp8"])]
        )
        res = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account(eligible_gpus=frozenset({"G4"}))},
            active_machines=[],
        )
        self.assertFalse(res.ok)
        self.assertIn(FitReasonCode.gpu_ineligible, [r.code for r in res.machines[0].reasons])

    def test_reason_balance_unknown_and_balance_low(self) -> None:
        draft = _draft(
            [PresetMachineDraft(account="acct1@example.test", gpu="G4", models=["qwen3-8b-fp8"])]
        )
        res_unk = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account(balance=None)},
            active_machines=[],
        )
        self.assertIn(FitReasonCode.balance_unknown, [r.code for r in res_unk.machines[0].reasons])

        res_low = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account(balance=10.0, threshold=10.0)},
            active_machines=[],
        )
        self.assertIn(FitReasonCode.balance_low, [r.code for r in res_low.machines[0].reasons])

    def test_reason_account_facts_unknown(self) -> None:
        draft = _draft(
            [PresetMachineDraft(account="acct1@example.test", gpu="G4", models=["qwen3-8b-fp8"])]
        )
        res = fit(
            draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account(unmanaged_count=None)},
            active_machines=[],
        )
        self.assertFalse(res.ok)
        self.assertIn(
            FitReasonCode.account_facts_unknown, [r.code for r in res.machines[0].reasons]
        )

    def test_reason_account_limit_three_term_sum(self) -> None:
        from dataclasses import replace
        from manager.catalog import PlatformSpec

        cat_lim1 = replace(self.catalog, platform=PlatformSpec(max_machines_per_account=1))
        one_draft = _draft(
            [PresetMachineDraft(account="acct1@example.test", gpu="G4", models=["qwen3-8b-fp8"])]
        )
        # 1) unmanaged(1) + active(0) + planned(1) = 2 > 1
        r1 = fit(
            one_draft,
            catalog=cat_lim1,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account(unmanaged_count=1)},
            active_machines=[],
        )
        self.assertIn(FitReasonCode.account_limit, [r.code for r in r1.machines[0].reasons])

        # 2) unmanaged(0) + active(1) + planned(1) = 2 > 1
        r2 = fit(
            one_draft,
            catalog=cat_lim1,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account(unmanaged_count=0)},
            active_machines=[
                ActiveMachineInfo("m0", "acct1@example.test", "p0", "旧预设", frozenset({"other"}))
            ],
        )
        self.assertIn(FitReasonCode.account_limit, [r.code for r in r2.machines[0].reasons])

        # 3) unmanaged(0) + active(0) + planned(2 on same account) = 2 > 1
        two_draft = _draft(
            [
                PresetMachineDraft(
                    account="acct1@example.test", gpu="G4", models=["qwen3.8-27b-uc-1m"]
                ),
                PresetMachineDraft(
                    account="acct1@example.test", gpu="G4", models=["qwen3-8b-fp8"]
                ),
            ]
        )
        r3 = fit(
            two_draft,
            catalog=cat_lim1,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account()},
            active_machines=[],
        )
        self.assertIn(FitReasonCode.account_limit, [r.code for r in r3.machines[0].reasons])

        # 4) Partial redeploy starting_indices=[1] with machine 0 already active on acct1, machine 1 on acct2 -> ok
        partial_draft = _draft(
            [
                PresetMachineDraft(
                    account="acct1@example.test", gpu="G4", models=["qwen3.8-27b-uc-1m"]
                ),
                PresetMachineDraft(
                    account="acct2@example.test", gpu="G4", models=["qwen3-8b-fp8"]
                ),
            ]
        )
        r4 = fit(
            partial_draft,
            catalog=self.catalog,
            catalog_error=None,
            accounts={
                "acct1@example.test": _ok_account("acct1@example.test"),
                "acct2@example.test": _ok_account("acct2@example.test"),
            },
            active_machines=[
                ActiveMachineInfo(
                    "p1-m1", "acct1@example.test", "p1", "预设A", frozenset({"qwen3.8-27b"})
                )
            ],
            starting_indices=[1],
        )
        self.assertTrue(r4.ok)

    def test_reason_model_taken_and_model_duplicated(self) -> None:
        draft_taken = _draft(
            [
                PresetMachineDraft(
                    account="acct1@example.test", gpu="G4", models=["qwen3.8-27b-uc-1m"]
                )
            ]
        )
        r_taken = fit(
            draft_taken,
            catalog=self.catalog,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account()},
            active_machines=[
                ActiveMachineInfo(
                    "m-other", "acct2@example.test", "p9", "日常对话", frozenset({"qwen3.8-27b"})
                )
            ],
        )
        self.assertFalse(r_taken.ok)
        taken_reasons = [r for r in r_taken.machines[0].reasons if r.code == FitReasonCode.model_taken]
        self.assertEqual(len(taken_reasons), 1)
        self.assertIn("日常对话", taken_reasons[0].message)

        draft_dup = _draft(
            [
                PresetMachineDraft(account="acct1@example.test", gpu="G4", models=["qwen3-8b-fp8"]),
                PresetMachineDraft(account="acct2@example.test", gpu="G4", models=["qwen3-8b-fp8"]),
            ]
        )
        r_dup = fit(
            draft_dup,
            catalog=self.catalog,
            catalog_error=None,
            accounts={
                "acct1@example.test": _ok_account("acct1@example.test"),
                "acct2@example.test": _ok_account("acct2@example.test"),
            },
            active_machines=[],
        )
        self.assertFalse(r_dup.ok)
        self.assertIn(FitReasonCode.model_duplicated, [r.code for r in r_dup.machines[0].reasons])

    def test_vram_shares_single_and_multi_vllm(self) -> None:
        e27 = self.catalog.models["qwen3.8-27b-uc-1m"]
        e8 = self.catalog.models["qwen3-8b-fp8"]

        single = vram_shares([e27], 96.0)
        self.assertAlmostEqual(single[e27.id], GPU_UTIL_CEILING, places=4)

        dual = vram_shares([e27, e8], 96.0)
        self.assertAlmostEqual(dual[e27.id] + dual[e8.id], GPU_UTIL_CEILING, places=3)
        self.assertAlmostEqual(dual[e27.id] / dual[e8.id], 65.0 / 18.0, places=3)

    def test_vram_shares_mixed_with_non_vllm(self) -> None:
        vllm_e = self.catalog.models["qwen3-8b-fp8"]  # 18 GiB
        comfy_e = ModelEntry(
            id="img-demo",
            name="Img Demo",
            kind=ModelKind.image,
            engine=EngineName.comfyui,
            served_name="img-demo",
            route_prefix="/image",
            vram_gib=60.0,
            disk_gib=55.0,
            repo="org/img",
            revision="0" * 40,
            engine_args={},
        )
        shares = vram_shares([vllm_e, comfy_e], 96.0)
        self.assertAlmostEqual(shares[comfy_e.id], 60.0 / 96.0, places=4)
        self.assertAlmostEqual(shares[vllm_e.id], GPU_UTIL_CEILING - (60.0 / 96.0), places=4)

        # NB-2: when non-vLLM exhausts GPU_UTIL_CEILING, fail loudly instead of emitting 0.0.
        huge_comfy = ModelEntry(
            id="img-huge",
            name="Img Huge",
            kind=ModelKind.image,
            engine=EngineName.comfyui,
            served_name="img-huge",
            route_prefix="/image",
            vram_gib=90.0,
            disk_gib=55.0,
            repo="org/img",
            revision="0" * 40,
            engine_args={},
        )
        tiny_vllm = ModelEntry(
            **{**vllm_e.__dict__, "vram_gib": 4.0}
        )
        with self.assertRaises(VllmVramShort) as short:
            vram_shares([tiny_vllm, huge_comfy], 96.0)
        self.assertEqual((short.exception.need_gib, short.exception.give_gib), (4.0, 0.0))  # nothing left at all
        self.assertIn("只能给它们 0.0 GB", str(short.exception))

    def test_a_language_model_that_would_get_less_than_its_figure_is_refused_with_the_numbers(self) -> None:
        # A100 (40 GB): the image model's 20 GB leave 0.92 x 40 - 20 = 16.8 GB for qwen3-8b-fp8's 18 GB.
        draft = _draft([PresetMachineDraft(account="acct1@example.test", gpu="A100", models=["qwen-image-2.1-uc", "qwen3-8b-fp8"])])
        res = fit(draft, catalog=self.catalog, catalog_error=None, accounts={"acct1@example.test": _ok_account()}, active_machines=[])
        self.assertFalse(res.ok)
        self.assertEqual(
            [(r.code, r.message) for r in res.machines[0].reasons],
            [(FitReasonCode.vram_over, "机器 1 语言模型显存需要 18 GB，这张 40 GB 的卡按 92% 上限减去同机其他模型的 20 GB 后只能给它们 16.8 GB")],
        )
        # Without a language model the card alone bounds a machine, as before: the image model alone fits.
        alone = _draft([PresetMachineDraft(account="acct1@example.test", gpu="A100", models=["qwen-image-2.1-uc"])])
        self.assertTrue(fit(alone, catalog=self.catalog, catalog_error=None, accounts={"acct1@example.test": _ok_account()}, active_machines=[]).ok)

    def test_language_models_may_take_exactly_what_the_ceiling_leaves(self) -> None:
        llm = self.catalog.models["qwen3-8b-fp8"]
        at = GPU_UTIL_CEILING * 96.0  # 88.32 on a G4
        self.assertAlmostEqual(vram_shares([ModelEntry(**{**llm.__dict__, "vram_gib": at})], 96.0)[llm.id], GPU_UTIL_CEILING, places=4)
        with self.assertRaises(VllmVramShort):
            vram_shares([ModelEntry(**{**llm.__dict__, "vram_gib": at + 0.01})], 96.0)

    def test_partial_redeploy_ignores_non_starting_sibling_account_errors(self) -> None:
        draft = _draft(
            [
                PresetMachineDraft(
                    account="acct1@example.test", gpu="G4", models=["qwen3.8-27b-uc-1m"]
                ),
                PresetMachineDraft(
                    account="acct2@example.test", gpu="G4", models=["qwen3-8b-fp8"]
                ),
            ]
        )
        # Sibling machine 0 (not starting) has both low balance / expired auth, while starting machine 1 is healthy.
        for bad_sibling in (
            _ok_account("acct1@example.test", balance=1.0, threshold=10.0),
            _ok_account("acct1@example.test", auth=AuthStatus.reauth_required),
        ):
            res = fit(
                draft,
                catalog=self.catalog,
                catalog_error=None,
                accounts={
                    "acct1@example.test": bad_sibling,
                    "acct2@example.test": _ok_account("acct2@example.test"),
                },
                active_machines=[
                    ActiveMachineInfo(
                        "p1-m1", "acct1@example.test", "p1", "预设A", frozenset({"qwen3.8-27b"})
                    )
                ],
                starting_indices=[1],
            )
            self.assertTrue(res.ok)
            self.assertEqual(res.reasons, [])
            self.assertTrue(res.machines[0].ok)
            self.assertEqual(res.machines[0].reasons, [])
            # Display metrics for non-starting sibling are still computed accurately.
            self.assertEqual(res.machines[0].vram.need, 65.0)
            self.assertEqual(res.machines[0].vram.have, 96.0)
            self.assertEqual(res.machines[0].disk.need, 43.0)

    def test_instance_plan_structure_and_deadline(self) -> None:
        e27 = self.catalog.models["qwen3.8-27b-uc-1m"]
        e8_slow = ModelEntry(
            **{**self.catalog.models["qwen3-8b-fp8"].__dict__, "deploy_deadline_minutes": 45.0}
        )
        plan = instance_plan(
            machine_id="p1-m1",
            deployment_id="dep12345678",
            gpu=self.catalog.gpus["G4"],
            entries=[e27, e8_slow],
            engines=self.catalog.engines,
            idle_minutes=30,
        )
        self.assertEqual(plan["deployment_id"], "dep12345678")
        self.assertEqual(plan["deploy_deadline_s"], 2700)
        self.assertEqual(plan["engines_disk_gib"], {"vllm": 12.0})
        self.assertEqual(plan["disk_need_gib"], 53.0)
        self.assertEqual(len(plan["instances"]), 2)
        total_share = sum(i["vram_share"] for i in plan["instances"])
        self.assertAlmostEqual(total_share, GPU_UTIL_CEILING, places=3)

    def test_order_entries_and_instance_plan_places_vllm_before_comfyui(self) -> None:
        from manager.placement import order_entries

        vllm_a = self.catalog.models["qwen3.8-27b-uc-1m"]
        vllm_b = self.catalog.models["qwen3-8b-fp8"]
        comfy_e = ModelEntry(
            id="qwen-image-2.1-uc",
            name="Qwen Image",
            kind=ModelKind.image,
            engine=EngineName.comfyui,
            served_name="qwen-image-2.1",
            route_prefix="/image",
            vram_gib=60.0,
            disk_gib=66.0,
            engine_args={},
            deploy_deadline_minutes=60.0,
        )
        # Input puts ComfyUI first; order_entries must place vLLM first while preserving relative order.
        ordered = order_entries([comfy_e, vllm_b, vllm_a])
        self.assertEqual([e.id for e in ordered], [vllm_b.id, vllm_a.id, comfy_e.id])

        engines = dict(self.catalog.engines)
        engines[EngineName.comfyui] = EngineSpec(name=EngineName.comfyui, disk_gib=8.0)
        plan = instance_plan(
            machine_id="p1-m1",
            deployment_id="dep-mix-1",
            gpu=self.catalog.gpus["G4"],
            entries=[comfy_e, vllm_b],
            engines=engines,
            idle_minutes=30,
        )
        self.assertEqual([i["entry_id"] for i in plan["instances"]], [vllm_b.id, comfy_e.id])
        self.assertEqual(plan["deploy_deadline_s"], 3600)
        self.assertAlmostEqual(plan["instances"][0]["vram_share"], 0.295, places=4)
        self.assertAlmostEqual(plan["instances"][1]["vram_share"], 0.625, places=4)

    def test_fit_rejects_mixed_vllm_when_non_vllm_exhausts_ceiling_with_vram_over(self) -> None:
        from manager.catalog import Catalog

        huge_comfy = ModelEntry(
            id="img-huge",
            name="Img Huge",
            kind=ModelKind.image,
            engine=EngineName.comfyui,
            served_name="img-huge",
            route_prefix="/image",
            vram_gib=90.0,
            disk_gib=50.0,
            engine_args={},
        )
        tiny_vllm = ModelEntry(
            **{**self.catalog.models["qwen3-8b-fp8"].__dict__, "id": "tiny-vllm", "served_name": "tiny-vllm", "vram_gib": 4.0}
        )
        # Total VRAM 90 + 4 = 94 <= 96 GiB, yet non_vllm_ratio = 90/96 = 0.9375 >= 0.92!
        models = {**self.catalog.models, huge_comfy.id: huge_comfy, tiny_vllm.id: tiny_vllm}
        by_served = {**self.catalog.models_by_served, huge_comfy.served_name: huge_comfy, tiny_vllm.served_name: tiny_vllm}
        engines = {**self.catalog.engines, EngineName.comfyui: EngineSpec(name=EngineName.comfyui, disk_gib=8.0)}
        cat = Catalog(
            platform=self.catalog.platform,
            gpus=self.catalog.gpus,
            engines=engines,
            models=models,
            models_by_served=by_served,
            model_order=self.catalog.model_order + (huge_comfy.id, tiny_vllm.id),
            runtimes=self.catalog.runtimes,
        )
        draft = _draft(
            [PresetMachineDraft(account="acct1@example.test", gpu="G4", models=[huge_comfy.id, tiny_vllm.id])]
        )
        res = fit(
            draft,
            catalog=cat,
            catalog_error=None,
            accounts={"acct1@example.test": _ok_account("acct1@example.test")},
            active_machines=[],
        )
        self.assertFalse(res.ok)
        self.assertIn(FitReasonCode.vram_over, [r.code for r in res.reasons])
        self.assertIn("语言模型显存需要 4 GB，这张 96 GB 的卡按 92% 上限减去同机其他模型的 90 GB 后只能给它们 0.0 GB",
                      [r.message for r in res.reasons][0])


if __name__ == "__main__":
    unittest.main()
