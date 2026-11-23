"""Unit tests for agent vLLM engine command construction, step derivation, and metrics parsing."""

from __future__ import annotations

import unittest
from pathlib import Path

from agent.engines.vllm import VllmEngine, build_serve_command, parse_vllm_metrics
from agent.plan import parse_plan
from manager.catalog import load_catalog
from manager.placement import instance_plan
from tests.fixtures.catalog import REAL_CATALOG_PATH


class TestAgentVllm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog(REAL_CATALOG_PATH)

    def test_vllm_command_uses_plan_port_served_name_and_vram_share(self) -> None:
        raw = instance_plan(
            machine_id="p1-m1",
            deployment_id="dep1",
            gpu=self.catalog.gpus["G4"],
            entries=[self.catalog.models["qwen3.8-27b-uc-1m"]],
            engines=self.catalog.engines,
            idle_minutes=30,
        )
        plan = parse_plan(raw)
        inst = plan.instances[0]
        cmd, env = build_serve_command(inst, Path("/content/models/qwen3.8-27b-uc-1m"))
        self.assertEqual(cmd[:3], ["vllm", "serve", "/content/models/qwen3.8-27b-uc-1m"])
        self.assertIn("--served-model-name", cmd)
        self.assertEqual(cmd[cmd.index("--served-model-name") + 1], "qwen3.8-27b")
        self.assertEqual(cmd[cmd.index("--port") + 1], "8001")
        self.assertEqual(cmd[cmd.index("--gpu-memory-utilization") + 1], "0.9200")
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "1000000")
        self.assertIn("--enable-prefix-caching", cmd)
        self.assertEqual(env.get("VLLM_ALLOW_LONG_MAX_MODEL_LEN"), "1")

    def test_vllm_steps_derivation_for_multi_instance(self) -> None:
        raw = instance_plan(
            machine_id="p1-m1",
            deployment_id="dep1",
            gpu=self.catalog.gpus["G4"],
            entries=[
                self.catalog.models["qwen3.8-27b-uc-1m"],
                self.catalog.models["qwen3-8b-fp8"],
            ],
            engines=self.catalog.engines,
            idle_minutes=30,
        )
        plan = parse_plan(raw)
        steps = VllmEngine().steps(list(plan.instances))
        keys = [s["key"] for s in steps]
        self.assertEqual(
            keys,
            [
                "install:vllm",
                "download:qwen3.8-27b-uc-1m",
                "download:qwen3-8b-fp8",
                "start:qwen3.8-27b-uc-1m",
                "start:qwen3-8b-fp8",
            ],
        )

    def test_parse_vllm_metrics_busy_and_cache_hit(self) -> None:
        sample = """
# HELP vllm:num_requests_running Number of running requests
vllm:num_requests_running{engine="0"} 2.0
vllm:num_requests_waiting{engine="0"} 1.0
vllm:kv_cache_usage_perc{engine="0"} 0.35
vllm:prefix_cache_queries_total{engine="0"} 200.0
vllm:prefix_cache_hits_total{engine="0"} 150.0
"""
        m = parse_vllm_metrics(sample)
        self.assertTrue(m["busy"])
        self.assertEqual(m["view"]["running"], 2.0)
        self.assertEqual(m["view"]["waiting"], 1.0)
        self.assertAlmostEqual(m["view"]["kv_cache_perc"], 0.35)
        self.assertAlmostEqual(m["view"]["prefix_cache_hit_ratio"], 0.75)

        idle_sample = """
vllm:num_requests_running 0
vllm:num_requests_waiting 0
vllm:kv_cache_usage_perc 0.0
"""
        m_idle = parse_vllm_metrics(idle_sample)
        self.assertFalse(m_idle["busy"])
        self.assertEqual(m_idle["view"]["prefix_cache_hit_ratio"], 0.0)


if __name__ == "__main__":
    unittest.main()
