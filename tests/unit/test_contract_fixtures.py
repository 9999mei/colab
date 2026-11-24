"""Contract consistency tests across StateView UI fixtures and agent.protocol (2 tests)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent import protocol
from agent.status import StatusStore
from manager import vm
from manager.contract import (
    IdleView,
    InstanceState,
    MachineAlert,
    MachinePhase,
    PresetStatus,
    ResourcesView,
    StateView,
    StepState,
    TodoKind,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATES_DIR = PROJECT_ROOT / "tests" / "fixtures" / "states"


class TestContractFixtures(unittest.TestCase):
    def test_all_ui_state_fixtures_validate_against_state_view_and_cover_contract_enums(
        self,
    ) -> None:
        fixture_files = sorted(STATES_DIR.glob("*.json"))
        self.assertGreaterEqual(len(fixture_files), 13)

        seen_phases: set[MachinePhase] = set()
        seen_alerts: set[MachineAlert] = set()
        seen_todos: set[TodoKind] = set()
        seen_preset_statuses: set[PresetStatus] = set()

        for path in fixture_files:
            view = StateView.model_validate_json(path.read_text(encoding="utf-8"))
            for m in view.machines:
                seen_phases.add(m.phase)
                if m.alert is not None:
                    seen_alerts.add(m.alert.kind)
            for t in view.todo:
                seen_todos.add(t.kind)
            for p in view.presets:
                seen_preset_statuses.add(p.status)

        self.assertEqual(seen_phases, set(MachinePhase))
        self.assertEqual(seen_alerts, set(MachineAlert))
        self.assertEqual(seen_todos, set(TodoKind))
        self.assertEqual(seen_preset_statuses, set(PresetStatus))

    def test_vm_protocol_keys_and_enums_align_with_contract(self) -> None:
        keys = vm.protocol_keys()
        self.assertEqual(keys["status"], protocol.STATUS_KEYS)
        self.assertEqual(keys["step"], protocol.STEP_KEYS)
        self.assertEqual(keys["instance"], protocol.INSTANCE_KEYS)
        self.assertEqual(keys["resources"], protocol.RESOURCES_KEYS)
        self.assertEqual(keys["idle"], protocol.IDLE_KEYS)

        # ResourcesView matches agent.protocol.RESOURCES_KEYS 1:1.
        self.assertEqual(set(ResourcesView.model_fields.keys()), set(protocol.RESOURCES_KEYS))
        # Idle protocol keys provide the inputs translated into IdleView by deploy.build_machine_views.
        self.assertTrue({"minutes", "idle_seconds"}.issubset(set(protocol.IDLE_KEYS)))
        self.assertTrue({"minutes", "idle_seconds"}.issubset(set(IdleView.model_fields.keys())))
        self.assertEqual(protocol.IDLE_KEYS, frozenset({"minutes", "idle_seconds", "kind", "since"}))

        # Step states and instance states reported by agent must be subsets of contract enums.
        self.assertTrue(set(protocol.STEP_STATES).issubset({s.value for s in StepState}))
        self.assertTrue(set(protocol.INSTANCE_STATES).issubset({s.value for s in InstanceState}))

        # End-to-end check: a real StatusStore document parses cleanly via vm.parse_status().
        with tempfile.TemporaryDirectory() as td:
            store = StatusStore(
                Path(td) / "status.json",
                deployment_id="dep-check",
                steps=[{"key": "install:vllm", "state": "done", "progress": None}],
                instances=[
                    {
                        "entry_id": "qwen3-8b-fp8",
                        "port": 8001,
                        "state": "ready",
                        "error": None,
                        "busy": False,
                        "activity": None,
                        "view": None,
                    }
                ],
                idle_minutes=30,
            )
            store.heartbeat(
                resources={
                    "vram_used_gib": 18.0,
                    "vram_total_gib": 96.0,
                    "ram_used_gib": 12.0,
                    "ram_total_gib": 64.0,
                    "disk_used_gib": 20.0,
                    "disk_total_gib": 235.0,
                    "at": 1_700_000_000.0,
                },
                idle={"minutes": 30, "idle_seconds": 10.0, "kind": "serving_idle", "since": 1_699_999_990.0},
            )
            parsed = vm.parse_status(json.dumps(store.snapshot()))
            self.assertEqual(parsed.deployment_id, "dep-check")
            ResourcesView.model_validate(parsed.resources)

    def test_image_test_result_union_and_instance_view_optional_fields(self) -> None:
        from pydantic import TypeAdapter, ValidationError
        from manager.contract import (
            ImageTestResult,
            InstanceView,
            LlmTestResult,
            ModelKind,
            TestResult,
            VideoTestResult,
        )

        adapter = TypeAdapter(TestResult)
        llm_res = adapter.validate_python(
            {"kind": "llm", "reply": "接口正常", "ttft_s": 0.5, "tok_per_s": 40.0}
        )
        self.assertIsInstance(llm_res, LlmTestResult)
        img_res = adapter.validate_python(
            {"kind": "image", "width": 64, "height": 48, "elapsed_s": 1.25}
        )
        self.assertIsInstance(img_res, ImageTestResult)
        self.assertEqual((img_res.width, img_res.height), (64, 48))

        vid_res = adapter.validate_python(
            {"kind": "video", "width": 64, "height": 48, "bytes_size": 2048, "elapsed_s": 0.9}
        )
        self.assertIsInstance(vid_res, VideoTestResult)
        self.assertEqual((vid_res.width, vid_res.height, vid_res.bytes_size), (64, 48, 2048))

        with self.assertRaises(ValidationError):
            adapter.validate_python({"kind": "image", "width": 0, "height": 48, "elapsed_s": 1.0})
        with self.assertRaises(ValidationError):
            adapter.validate_python(
                {"kind": "video", "width": 64, "height": 48, "bytes_size": 0, "elapsed_s": 1.0}
            )

        inst = InstanceView(
            entry_id="qwen-image-2.1-uc",
            name="Qwen Image",
            kind=ModelKind.image,
            served_name="qwen-image-2.1",
            state=InstanceState.ready,
            compute_backend="cuda",
            images_done=3,
        )
        dumped = inst.model_dump(mode="json")
        self.assertEqual(dumped["compute_backend"], "cuda")
        self.assertEqual(dumped["images_done"], 3)

    def test_uiv2_contract_models_and_resources_bounds(self) -> None:
        from pydantic import ValidationError
        from manager.contract import (
            ClearEndedResponse,
            DeployRequest,
            DeployResponse,
            MachineView,
            PresetCheckRequest,
            PresetDraft,
            PresetMachineDraft,
        )

        # ResourcesView validates legacy 7-key and new 9-key dicts and enforces bounds.
        base_res = {
            "vram_used_gib": 10.0,
            "vram_total_gib": 40.0,
            "ram_used_gib": 12.0,
            "ram_total_gib": 80.0,
            "disk_used_gib": 30.0,
            "disk_total_gib": 235.0,
            "at": 1_700_000_000.0,
        }
        r_leg = ResourcesView.model_validate(base_res)
        self.assertIsNone(r_leg.cpu_percent)
        self.assertIsNone(r_leg.cpu_cores)

        r_full = ResourcesView.model_validate({**base_res, "cpu_percent": 55.5, "cpu_cores": 12})
        self.assertEqual((r_full.cpu_percent, r_full.cpu_cores), (55.5, 12))

        for bad in ({"cpu_percent": -1.0}, {"cpu_percent": 100.1}, {"cpu_percent": float("nan")}, {"cpu_cores": 0}):
            with self.assertRaises(ValidationError):
                ResourcesView.model_validate({**base_res, **bad})

        # PresetCheckRequest.to_draft() returns a pure PresetDraft.
        chk = PresetCheckRequest(
            name="临时测试",
            idle_minutes=30,
            machines=[PresetMachineDraft(account="a@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
            source_preset_id="p-1",
            update_preset=False,
        )
        pure = chk.to_draft()
        self.assertIs(type(pure), PresetDraft)
        self.assertEqual(pure.name, "临时测试")

        dep_req = DeployRequest(draft=pure, source_preset_id="p-1", update_preset=True)
        self.assertTrue(dep_req.update_preset)
        self.assertEqual(DeployResponse(machine_ids=["m1"]).preset_id, None)
        self.assertEqual(ClearEndedResponse(cleared=2).cleared, 2)

        mv = MachineView(
            id="adhoc-m1-abcd",
            preset_id=None,
            preset_name="临时测试",
            index=0,
            account="a@example.test",
            gpu="G4",
            session_name="cm-adhoc-m1-abcd1234",
            phase=MachinePhase.ended,
            ended_at=1_700_000_123.0,
        )
        self.assertIsNone(mv.preset_id)
        self.assertEqual(mv.ended_at, 1_700_000_123.0)


if __name__ == "__main__":
    unittest.main()
