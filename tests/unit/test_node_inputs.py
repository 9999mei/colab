"""A11: every bundled node used in a catalog smoke graph or a built workflow gets exactly the inputs its
definition declares, with literal values its definition accepts, and links within its outputs.

A parameter change that the catalog or a workflow did not follow fails here, not after a 60-90
minute deployment.
"""

from __future__ import annotations

import unittest
from collections.abc import Mapping
from typing import Any

from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from comfy_assets.workflows import build_h3_workflow, build_qwen_image_workflow
from tests.fixtures.catalog import load_real_catalog_dict


def _graphs() -> dict[str, Mapping[str, Any]]:
    graphs: dict[str, Mapping[str, Any]] = {
        "workflow h3_auto_api.json": build_h3_workflow.build(),
        "workflow qwen_image_auto_api.json": build_qwen_image_workflow.build(),
    }
    for model in load_real_catalog_dict()["models"]:
        smoke = model["engine_args"].get("smoke")
        if smoke:
            graphs[f"smoke of {model['id']}"] = smoke["graph"]
    return graphs


def _is_link(value: Any) -> bool:
    return isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and isinstance(value[1], int)


def _literal_problem(kind: Any, opts: Mapping[str, Any], value: Any) -> str | None:
    if isinstance(kind, list):
        return None if value in kind else f"{value!r} is not one of {kind}"
    if kind == "BOOLEAN":
        return None if isinstance(value, bool) else f"{value!r} is not a boolean"
    if kind == "STRING":
        return None if isinstance(value, str) else f"{value!r} is not a string"
    if kind in ("INT", "FLOAT"):
        numeric = (int,) if kind == "INT" else (int, float)
        if isinstance(value, bool) or not isinstance(value, numeric):
            return f"{value!r} is not {kind}"
        if "min" in opts and value < opts["min"] or "max" in opts and value > opts["max"]:
            return f"{value!r} is outside [{opts.get('min')}, {opts.get('max')}]"
        return None
    return f"no literal check for input type {kind!r}"


def _node_problems(graph: Mapping[str, Any], node_id: str, node: Mapping[str, Any]) -> list[str]:
    cls = NODE_CLASS_MAPPINGS[node["class_type"]]
    declared = cls.INPUT_TYPES()["required"]
    given = node["inputs"]
    problems = [f"missing input {name}" for name in declared if name not in given]
    problems += [f"undeclared input {name}" for name in given if name not in declared]
    for name, value in given.items():
        if name not in declared:
            continue
        if _is_link(value):
            problems.append(f"{name} must be a literal on the entry node, got link {value}")
            continue
        problem = _literal_problem(declared[name][0], declared[name][1], value)
        if problem:
            problems.append(f"{name}: {problem}")
    return [f"{node_id} ({node['class_type']}): {p}" for p in problems]


def _link_problems(graph: Mapping[str, Any]) -> list[str]:
    """Links that leave a bundled node must point at one of its outputs."""
    problems: list[str] = []
    for node_id, node in graph.items():
        for name, value in node["inputs"].items():
            if not _is_link(value) or value[0] not in graph:
                continue
            source = graph[value[0]]
            cls = NODE_CLASS_MAPPINGS.get(source["class_type"])
            if cls is not None and not 0 <= value[1] < len(cls.RETURN_TYPES):
                problems.append(f"{node_id}.{name} links to output {value[1]} of {value[0]} ({source['class_type']})")
    return problems


class TestNodeInputs(unittest.TestCase):
    def test_bundled_nodes_get_exactly_their_declared_inputs(self) -> None:
        checked = 0
        for label, graph in _graphs().items():
            for node_id, node in graph.items():
                if node["class_type"] not in NODE_CLASS_MAPPINGS:
                    continue
                checked += 1
                with self.subTest(graph=label, node=node_id):
                    self.assertEqual(_node_problems(graph, node_id, node), [])
            with self.subTest(graph=label, check="links"):
                self.assertEqual(_link_problems(graph), [])
        # Both workflows and both ComfyUI smoke graphs run through a bundled entry node.
        self.assertEqual(checked, 4)

    def test_a_definition_change_the_graph_did_not_follow_is_reported(self) -> None:
        graph = build_qwen_image_workflow.build()
        router = graph["router"]
        router["inputs"]["aspect_ratio"] = "5:4"
        del router["inputs"]["seed"]
        router["inputs"]["mode"] = "auto"
        problems = _node_problems(graph, "router", router)
        self.assertEqual(
            problems,
            [
                "router (QwenImageRouter): missing input seed",
                "router (QwenImageRouter): undeclared input mode",
                "router (QwenImageRouter): aspect_ratio: '5:4' is not one of "
                "['1:1', '16:9', '9:16', '4:3', '3:4', '3:2', '2:3']",
            ],
        )


if __name__ == "__main__":
    unittest.main()
