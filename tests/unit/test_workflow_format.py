"""Unit tests for comfy_assets/workflows/workflow_format.py (entry-node, stage, and weight marks; the graph for an
instance that has other files or lacks some)."""

from __future__ import annotations

import copy
import json
import unittest

from comfy_assets.workflows.workflow_format import (
    ENTRY_KEY,
    STAGE_KEY,
    WEIGHT_KEY,
    EntryRef,
    WeightRef,
    WorkflowFormatError,
    find_entry,
    mark_entry,
    mark_weight,
    prune_roles,
    set_stage,
    stages,
    weights,
    with_weights,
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


def _link(node_id: str, index: int = 0) -> list:
    return [node_id, index]


def _loaders() -> dict:
    """The shape of the bundled graphs: an entry, one required loader, two optional loaders each behind a lazy
    switch (a picks between them), a second switch that falls back to the entry's own value, and an output."""
    wf = {
        "entry": {"class_type": "Router", "inputs": {"pick_a": True, "use": True, "text": "hi"}, "_meta": {}},
        "base": {"class_type": "CLIPLoader", "inputs": {"clip_name": "base.safetensors"}},
        "loader_a": {"class_type": "UNETLoader", "inputs": {"unet_name": "a.safetensors"}},
        "loader_b": {"class_type": "UNETLoader", "inputs": {"unet_name": "b.safetensors"}},
        "use_a": {"class_type": "Use", "inputs": {"model": _link("loader_a"), "clip": _link("base")}},
        "use_b": {"class_type": "Use", "inputs": {"model": _link("loader_b"), "clip": _link("base")}},
        "pick": {"class_type": "ComfySwitchNode", "inputs": {"switch": _link("entry"), "on_true": _link("use_a"), "on_false": _link("use_b")}},
        "final": {"class_type": "ComfySwitchNode", "inputs": {"switch": _link("entry", 1), "on_true": _link("pick"), "on_false": _link("entry", 2)}},
        "save": {"class_type": "SaveImage", "inputs": {"images": _link("final")}},
    }
    mark_entry(wf["entry"])
    mark_weight(wf["base"], "base", "clip_name", "基础")
    mark_weight(wf["loader_a"], "a", "unet_name", "模型 A")
    mark_weight(wf["loader_b"], "b", "unet_name", "模型 B")
    return wf


class TestWeightMarks(unittest.TestCase):
    def test_marks_are_read_back_with_the_file_the_workflow_names(self) -> None:
        wf = json.loads(json.dumps(_loaders()))  # as it is stored and read
        self.assertEqual(
            weights(wf),
            [
                WeightRef("base", "CLIPLoader", "base", "clip_name", "基础", "base.safetensors"),
                WeightRef("loader_a", "UNETLoader", "a", "unet_name", "模型 A", "a.safetensors"),
                WeightRef("loader_b", "UNETLoader", "b", "unet_name", "模型 B", "b.safetensors"),
            ],
        )
        self.assertEqual(wf["loader_a"]["_meta"][WEIGHT_KEY], {"role": "a", "input": "unet_name", "label": "模型 A"})
        self.assertEqual(weights({"x": {"class_type": "SaveImage", "inputs": {}}}), [])

    def test_a_mark_that_cannot_be_used_is_an_error(self) -> None:
        wf = _loaders()
        for role, field, label in (("", "unet_name", "x"), ("r", " ", "x"), ("r", "unet_name", ""), ("r", "missing", "x")):
            with self.subTest(role=role, input=field, label=label), self.assertRaises(WorkflowFormatError):
                mark_weight(wf["loader_a"], role, field, label)
        linked = _loaders()
        linked["loader_a"]["inputs"]["unet_name"] = _link("base")  # the file name must be a literal
        with self.assertRaises(WorkflowFormatError):
            mark_weight(linked["loader_a"], "a", "unet_name", "x")

        for broken in ({"role": "a"}, {"role": "a", "input": "unet_name", "label": 3}, "a", {"role": "a", "input": "nope", "label": "x"}):
            bad = _loaders()
            bad["loader_a"]["_meta"][WEIGHT_KEY] = broken
            with self.subTest(mark=broken), self.assertRaises(WorkflowFormatError):
                weights(bad)
        twice = _loaders()
        mark_weight(twice["loader_b"], "a", "unet_name", "模型 B")  # one role on two loaders
        with self.assertRaisesRegex(WorkflowFormatError, "more than one node"):
            weights(twice)

    def test_with_weights_changes_only_the_named_roles_in_a_copy(self) -> None:
        wf = _loaders()
        before = copy.deepcopy(wf)
        mapped = with_weights(wf, {"a": "local-a.safetensors", "base": "local-base.safetensors"})
        self.assertEqual(wf, before)
        self.assertEqual(
            {nid: mapped[nid]["inputs"] for nid in ("base", "loader_a", "loader_b")},
            {"base": {"clip_name": "local-base.safetensors"}, "loader_a": {"unet_name": "local-a.safetensors"}, "loader_b": {"unet_name": "b.safetensors"}},
        )
        self.assertEqual({k: v for k, v in mapped.items() if k not in ("base", "loader_a")}, {k: v for k, v in wf.items() if k not in ("base", "loader_a")})
        with self.assertRaisesRegex(WorkflowFormatError, "no loader for role"):
            with_weights(wf, {"nope": "x.safetensors"})


class TestPruneRoles(unittest.TestCase):
    def test_a_switch_that_loses_one_branch_answers_with_the_other_for_both(self) -> None:
        wf = _loaders()
        before = copy.deepcopy(wf)
        pruned = prune_roles(wf, {"a"})
        self.assertEqual(wf, before)  # a copy
        self.assertEqual(set(wf) - set(pruned), {"loader_a", "use_a"})
        self.assertEqual(pruned["pick"]["inputs"], {"switch": _link("entry"), "on_true": _link("use_b"), "on_false": _link("use_b")})
        self.assertEqual(pruned["final"], wf["final"])
        self.assertEqual(prune_roles(wf, {"b"})["pick"]["inputs"], {"switch": _link("entry"), "on_true": _link("use_a"), "on_false": _link("use_a")})
        self.assertEqual(prune_roles(wf, set()), wf)

    def test_a_switch_that_loses_both_branches_goes_and_its_user_falls_back(self) -> None:
        pruned = prune_roles(_loaders(), {"a", "b"})
        # base fed only the removed nodes: with nothing left to feed, it goes too
        self.assertEqual(set(_loaders()) - set(pruned), {"loader_a", "loader_b", "use_a", "use_b", "pick", "base"})
        self.assertEqual(pruned["final"]["inputs"], {"switch": _link("entry", 1), "on_true": _link("entry", 2), "on_false": _link("entry", 2)})
        self.assertEqual(prune_roles(_loaders(), {"a"})["base"], _loaders()["base"])  # what a node that stays uses stays
        for node in pruned.values():  # no link points at a removed node
            for value in node["inputs"].values():
                self.assertTrue(not isinstance(value, list) or value[0] in pruned)

    def test_a_node_that_fed_only_removed_nodes_goes_too_but_the_entry_stays(self) -> None:
        wf = _loaders()
        wf["prep"] = {"class_type": "Resize", "inputs": {"image": _link("entry", 3)}}  # feeds only the optional branch a
        wf["use_a"]["inputs"]["image"] = _link("prep")
        self.assertEqual(set(wf) - set(prune_roles(wf, {"a"})), {"loader_a", "use_a", "prep"})
        # an entry whose values reached the output only through removed nodes is still the workflow's entry
        lone = {
            "entry": {"class_type": "Router", "inputs": {"text": "hi"}, "_meta": {}},
            "loader_a": {"class_type": "UNETLoader", "inputs": {"unet_name": "a.safetensors"}},
            "use_a": {"class_type": "Use", "inputs": {"model": _link("loader_a"), "text": _link("entry")}},
            "fallback": {"class_type": "Empty", "inputs": {}},
            "pick": {"class_type": "ComfySwitchNode", "inputs": {"switch": True, "on_true": _link("use_a"), "on_false": _link("fallback")}},
            "save": {"class_type": "SaveImage", "inputs": {"images": _link("pick")}},
        }
        mark_entry(lone["entry"])
        mark_weight(lone["loader_a"], "a", "unet_name", "模型 A")
        self.assertEqual(list(prune_roles(lone, {"a"})), ["entry", "fallback", "pick", "save"])

    def test_what_the_workflow_needs_cannot_be_dropped(self) -> None:
        with_output = _loaders()
        with_output["raw"] = {"class_type": "SaveImage", "inputs": {"images": _link("base")}}  # an output that needs the loader
        with self.assertRaisesRegex(WorkflowFormatError, "'raw'"):
            prune_roles(with_output, {"base"})
        only_branch = _loaders()
        del only_branch["pick"]["inputs"]["on_false"]  # a switch with a single wired branch cannot answer without it
        pruned = prune_roles(only_branch, {"a"})
        self.assertNotIn("pick", pruned)
        with self.assertRaisesRegex(WorkflowFormatError, "no loader for role"):
            prune_roles(_loaders(), {"nope"})
        entry_fed = _loaders()
        entry_fed["entry"]["inputs"]["model"] = _link("loader_a")  # the entry would depend on a loader
        with self.assertRaisesRegex(WorkflowFormatError, "'entry'"):
            prune_roles(entry_fed, {"a"})


if __name__ == "__main__":
    unittest.main()
