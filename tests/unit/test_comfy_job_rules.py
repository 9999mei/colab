"""The one ComfyUI job rule (agent/protocol.py): smoke jobs in every state, and a job's media output."""

from __future__ import annotations

import unittest

from agent import protocol
from manager import vm


def _job(status: str, **extra) -> dict:
    return {"id": "j1", "status": status, "priority": 1, "create_time": 1, **extra}


class TestComfyJobRules(unittest.TestCase):
    def test_smoke_job_by_workflow_id_in_every_state(self) -> None:
        for status in ("pending", "in_progress", "completed", "failed", "cancelled"):
            for prefix in ("agentsmoke_ab12cd34", "consolesmoke_0a1b2c3d"):
                with self.subTest(status=status, prefix=prefix):
                    self.assertTrue(protocol.is_smoke_job(_job(status, workflow_id=prefix)))
            with self.subTest(status=status, user=True):
                self.assertFalse(protocol.is_smoke_job(_job(status, workflow_id="9f2c-user-workflow")))
                self.assertFalse(protocol.is_smoke_job(_job(status)))

    def test_smoke_job_by_output_name_when_untagged(self) -> None:
        by_preview = _job("completed", preview_output={"filename": "consolesmoke_0a1b2c3d_00001_.png", "type": "output"})
        by_output = _job(
            "completed",
            outputs={"9": {"audio": [{"filename": "agentsmoke_ab12cd34_00001_.flac"}]}},
        )
        user = _job("completed", outputs={"9": {"images": [{"filename": "QwenImage/t2i_00001_.png"}]}})
        self.assertTrue(protocol.is_smoke_job(by_preview))
        self.assertTrue(protocol.is_smoke_job(by_output))
        self.assertFalse(protocol.is_smoke_job(user))

    def test_media_output_prefers_preview_then_media_keys(self) -> None:
        self.assertEqual(
            protocol.job_media_output(_job("completed", preview_output={"filename": "a.png", "subfolder": "s"})),
            {"filename": "a.png", "subfolder": "s", "type": "output"},
        )
        video = _job("completed", outputs={"1": {"text": ["x"]}, "2": {"images": [{"filename": "H3/t2v_00001_.mp4", "type": "output"}]}})
        self.assertEqual(protocol.job_media_output(video), {"filename": "H3/t2v_00001_.mp4", "subfolder": "", "type": "output"})
        self.assertIsNone(protocol.job_media_output(_job("completed", outputs={"1": {"audio": [{"filename": "a.flac"}]}})))
        self.assertIsNone(protocol.job_media_output(_job("pending")))

    def test_smoke_prompt_body_carries_the_tag_the_rule_reads(self) -> None:
        body = protocol.smoke_prompt_body({"1": {"class_type": "SaveImage", "inputs": {}}}, "agentsmoke_ab12cd34")
        self.assertEqual(body["extra_data"], {"extra_pnginfo": {"workflow": {"id": "agentsmoke_ab12cd34"}}})
        # What ComfyUI's job list reports for that prompt (comfy_execution/jobs.py:130-139).
        workflow_id = body["extra_data"]["extra_pnginfo"]["workflow"]["id"]
        self.assertTrue(protocol.is_smoke_job(_job("pending", workflow_id=workflow_id)))
        with self.assertRaises(ValueError):
            protocol.smoke_prompt_body({}, "usersubmit_1")

    def test_manager_uses_the_same_rule_through_vm(self) -> None:
        self.assertIs(vm.is_smoke_job, protocol.is_smoke_job)
        self.assertIs(vm.job_media_output, protocol.job_media_output)
        self.assertIs(vm.smoke_prompt_body, protocol.smoke_prompt_body)
        self.assertEqual(vm.COMFY_MANIFEST_ARCNAME, "comfy_assets/.manifest.json")


if __name__ == "__main__":
    unittest.main()
