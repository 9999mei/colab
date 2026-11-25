"""Unit tests for comfy_assets/workflows/workflow_format.py (entry-node and stage marks)."""

from __future__ import annotations

import json
import unittest

from comfy_assets.workflows.workflow_format import (
    ENTRY_KEY,
    STAGE_KEY,
    EntryRef,
    WorkflowFormatError,
    find_entry,
    mark_entry,
    set_stage,
    stages,
)


def _wf() -> dict:
    return {
        "router": {"class_type": "QwenImageRouter", "inputs": {"prompt": ""}, "_meta": {"title": "Router"}},
        "encode": {"class_type": "TextEncodeQwenImage21", "inputs": {}},
        "sample": {"class_type": "KSampler", "inputs": {}, "_meta": {"title": "Sample"}},
        "save": {"class_type": "SaveImage", "inputs": {}},
    }


class TestWorkflowFormat(unittest.TestCase):
    def test_mark_and_find_entry_keeps_title_and_survives_json(self) -> None:
        wf = _wf()
        self.assertIsNone(find_entry(wf))
        mark_entry(wf["router"])
        self.assertEqual(wf["router"]["_meta"], {"title": "Router", ENTRY_KEY: True})
        mark_entry(wf["encode"])  # node without _meta gets one
        wf["encode"]["_meta"].pop(ENTRY_KEY)
        reloaded = json.loads(json.dumps(wf))
        self.assertEqual(find_entry(reloaded), EntryRef(node_id="router", class_type="QwenImageRouter"))

    def test_more_than_one_entry_or_bad_mark_is_an_error(self) -> None:
        wf = _wf()
        mark_entry(wf["router"])
        mark_entry(wf["sample"])
        with self.assertRaises(WorkflowFormatError) as ctx:
            find_entry(wf)
        self.assertIn("router, sample", str(ctx.exception))

        bad = _wf()
        bad["router"]["_meta"][ENTRY_KEY] = "yes"
        with self.assertRaises(WorkflowFormatError):
            find_entry(bad)

        no_class = _wf()
        del no_class["router"]["class_type"]
        mark_entry(no_class["router"])
        with self.assertRaises(WorkflowFormatError):
            find_entry(no_class)

        with self.assertRaises(WorkflowFormatError):
            find_entry({"x": ["not", "a", "node"]})

    def test_stages_in_first_appearance_order(self) -> None:
        wf = _wf()
        set_stage(wf["router"], "准备素材")
        set_stage(wf["encode"], "编码提示词")
        set_stage(wf["sample"], "采样")
        set_stage(wf["save"], "编码提示词")  # repeated name keeps its first position
        order, by_node = stages(wf)
        self.assertEqual(order, ["准备素材", "编码提示词", "采样"])
        self.assertEqual(by_node, {"router": "准备素材", "encode": "编码提示词", "sample": "采样", "save": "编码提示词"})
        self.assertEqual(wf["sample"]["_meta"], {"title": "Sample", STAGE_KEY: "采样"})

        with self.assertRaises(WorkflowFormatError):
            set_stage(wf["save"], " ")
        broken = _wf()
        broken["save"]["_meta"] = {STAGE_KEY: 3}
        with self.assertRaises(WorkflowFormatError):
            stages(broken)


if __name__ == "__main__":
    unittest.main()
