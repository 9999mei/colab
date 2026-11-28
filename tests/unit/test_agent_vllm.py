"""Unit tests for agent vLLM engine command construction, step derivation, and metrics parsing."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

from agent.engines.vllm import (
    COMPLETE_MARKER,
    VllmEngine,
    build_serve_command,
    parse_vllm_metrics,
    vllm_cache_dirname,
)
from agent.plan import parse_plan
from manager.catalog import load_catalog
from manager.placement import instance_plan
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH, own_names


class _FakeResp:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestAgentVllm(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT)

    def test_vllm_command_uses_plan_port_served_name_and_vram_share(self) -> None:
        raw = instance_plan(
            machine_id="p1-m1",
            deployment_id="dep1",
            gpu=self.catalog.gpus["G4"],
            entries=[self.catalog.models["qwen3.8-27b-uc-1m"]],
            served=own_names(self.catalog),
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
            served=own_names(self.catalog),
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

    def test_decision13_variants_share_fixed_cache_dir_and_skip_redownload(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            eng = VllmEngine(models_root=Path(td))
            p1 = parse_plan(
                instance_plan(
                    machine_id="p1-m1",
                    deployment_id="dep1",
                    gpu=self.catalog.gpus["G4"],
                    entries=[self.catalog.models["qwen3.8-27b-uc-1m"]],
                    served=own_names(self.catalog),
                    engines=self.catalog.engines,
                    idle_minutes=30,
                )
            )
            p2 = parse_plan(
                instance_plan(
                    machine_id="p1-m2",
                    deployment_id="dep2",
                    gpu=self.catalog.gpus["G4"],
                    entries=[self.catalog.models["qwen3.8-27b-uc-512k"]],
                    served=own_names(self.catalog),
                    engines=self.catalog.engines,
                    idle_minutes=30,
                )
            )
            # 1M & 512K variants share the exact same repo@revision cache directory.
            d1 = eng.model_dir(p1.instances[0])
            d2 = eng.model_dir(p2.instances[0])
            self.assertEqual(d1, d2)
            self.assertEqual(
                d1.name,
                vllm_cache_dirname(
                    self.catalog.models["qwen3.8-27b-uc-1m"].repo or "",
                    self.catalog.models["qwen3.8-27b-uc-1m"].revision or "",
                ),
            )

            cmds: list[list[str]] = []

            def _fake_run(cmd: list[str], env_extra: dict | None = None) -> None:
                cmds.append(cmd)
                target = Path(cmd[cmd.index("--local-dir") + 1])
                target.mkdir(parents=True, exist_ok=True)
                (target / "model.safetensors").write_bytes(b"weights")

            logs: list[str] = []
            out1 = eng.download(p1.instances[0], _fake_run, logs.append)
            self.assertEqual(len(cmds), 1)
            self.assertTrue((out1 / COMPLETE_MARKER).is_file())

            # Second variant reuses exact cached directory with ZERO hf download calls.
            out2 = eng.download(p2.instances[0], _fake_run, logs.append)
            self.assertEqual(out2, out1)
            self.assertEqual(len(cmds), 1)
            self.assertTrue(any("跳过下载" in m for m in logs))

    def test_decision13_install_skips_when_vllm_and_hf_present(self) -> None:
        cmds: list[list[str]] = []
        logs: list[str] = []
        eng = VllmEngine(which_fn=lambda name: f"/usr/bin/{name}" if name in ("vllm", "hf") else None)
        eng.install(lambda cmd, **kw: cmds.append(cmd), logs.append)
        self.assertEqual(cmds, [])
        self.assertTrue(any("跳过重装" in m for m in logs))

        eng_missing = VllmEngine(which_fn=lambda _name: None)
        eng_missing.install(lambda cmd, **kw: cmds.append(cmd), logs.append)
        self.assertEqual(len(cmds), 2)

    def test_decision13_can_reuse_matches_served_name_and_rejects_mismatch(self) -> None:
        plan = parse_plan(
            instance_plan(
                machine_id="p1-m1",
                deployment_id="dep1",
                gpu=self.catalog.gpus["G4"],
                entries=[self.catalog.models["qwen3-8b-fp8"]],
                served=own_names(self.catalog),
                engines=self.catalog.engines,
                idle_minutes=30,
            )
        )
        inst = plan.instances[0]

        def _url_match(url: str, timeout: float = 5) -> _FakeResp:
            if url.endswith("/health"):
                return _FakeResp(200, b"ok")
            return _FakeResp(200, json.dumps({"data": [{"id": "qwen3-8b"}]}).encode())

        logs: list[str] = []
        eng_ok = VllmEngine(urlopen_fn=_url_match)
        self.assertTrue(eng_ok.can_reuse(inst, logs.append))
        self.assertTrue(any("复用" in m for m in logs))

        def _url_wrong(url: str, timeout: float = 5) -> _FakeResp:
            if url.endswith("/health"):
                return _FakeResp(200, b"ok")
            return _FakeResp(200, json.dumps({"data": [{"id": "other-model"}]}).encode())

        eng_bad = VllmEngine(urlopen_fn=_url_wrong)
        with self.assertRaises(RuntimeError) as ctx:
            eng_bad.can_reuse(inst, logs.append)
        self.assertIn("other-model", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
