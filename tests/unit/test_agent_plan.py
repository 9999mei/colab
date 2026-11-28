"""Unit tests for VM plan parsing, port assignment, and sequential instance startup."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from agent.engines import Engine
from agent.main import deploy_instances
from agent.plan import InstancePlan, PlanError, load_plan, parse_plan
from agent.protocol import BASE_PORT
from agent.status import StatusStore
from manager.catalog import load_catalog
from manager.placement import instance_plan
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH, own_names
from tests.fixtures.fakes import FakeClock


class _FakeSequentialEngine(Engine):
    name = "vllm"
    # its processes are stand-ins: none is looked up or signalled as a real process
    getpgid_fn = staticmethod(lambda _pid: 0)
    waitid_fn = staticmethod(lambda *_a: object())

    def __init__(self, events: list[str], healthy_after_polls: int = 2) -> None:
        super().__init__()
        self.events = events
        self.healthy_after_polls = healthy_after_polls
        self.health_calls: dict[str, int] = {}

    def steps(self, instances: list[InstancePlan]) -> list[dict[str, Any]]:
        out = [{"key": "install:vllm", "state": "pending", "progress": None}]
        out += [{"key": f"download:{i.entry_id}", "state": "pending", "progress": None} for i in instances]
        out += [{"key": f"start:{i.entry_id}", "state": "pending", "progress": None} for i in instances]
        return out

    def install(self, run_fn, log_fn) -> None:
        self.events.append("install:vllm")

    def download(self, inst: InstancePlan, run_fn, log_fn) -> Path:
        self.events.append(f"download:{inst.entry_id}")
        return Path("/tmp_unused") / inst.entry_id

    def start(self, inst: InstancePlan, model_dir: Path, log_path: Path, popen_fn):
        self.events.append(f"start:{inst.entry_id}")
        return type("_Proc", (), {"pid": 4243, "poll": lambda self: None, "returncode": None,
                                  "send_signal": lambda self, _sig: None, "wait": lambda self, timeout=None: 0})()

    def probe_health(self, inst: InstancePlan) -> str | None:
        n = self.health_calls.get(inst.entry_id, 0) + 1
        self.health_calls[inst.entry_id] = n
        # First check is before start(), then wait loop polls until healthy_after_polls.
        ready = n > self.healthy_after_polls
        if ready:
            self.events.append(f"healthy:{inst.entry_id}")
        return None if ready else "ConnectionRefusedError: not listening yet"

    def measure(self, inst: InstancePlan) -> dict[str, Any]:
        return {"busy": False, "activity": "idle", "view": {}}


class TestAgentPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT)

    def _build_two_instance_plan_dict(self) -> dict[str, Any]:
        return instance_plan(
            machine_id="p1-m1",
            deployment_id="dep00001",
            gpu=self.catalog.gpus["G4"],
            entries=[
                self.catalog.models["qwen3.8-27b-uc-1m"],
                self.catalog.models["qwen3-8b-fp8"],
            ],
            served=own_names(self.catalog),
            engines=self.catalog.engines,
            idle_minutes=30,
        )

    def test_parse_valid_plan_assigns_sequential_ports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "plan.json"
            p.write_text(json.dumps(self._build_two_instance_plan_dict()), encoding="utf-8")
            plan = load_plan(p)
        self.assertEqual(plan.deployment_id, "dep00001")
        self.assertEqual(plan.idle_minutes, 30)
        self.assertEqual(len(plan.instances), 2)
        self.assertEqual(plan.instances[0].port, BASE_PORT)
        self.assertEqual(plan.instances[1].port, BASE_PORT + 1)

    def test_invalid_plan_raises_plan_error(self) -> None:
        raw = self._build_two_instance_plan_dict()
        raw["instances"] = []
        with self.assertRaises(PlanError):
            parse_plan(raw)

        raw2 = self._build_two_instance_plan_dict()
        raw2["instances"][0]["vram_share"] = 1.5
        with self.assertRaises(PlanError):
            parse_plan(raw2)

    def test_sequential_startup_waits_health_before_next_instance(self) -> None:
        plan = parse_plan(self._build_two_instance_plan_dict())
        events: list[str] = []
        eng = _FakeSequentialEngine(events, healthy_after_polls=2)
        clock = FakeClock()

        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            status = StatusStore(
                agent_dir / "status.json",
                deployment_id=plan.deployment_id,
                steps=eng.steps(list(plan.instances)),
                instances=[
                    {
                        "entry_id": i.entry_id,
                        "port": i.port,
                        "state": "pending",
                        "error": None,
                        "busy": False,
                        "activity": None,
                        "view": None,
                    }
                    for i in plan.instances
                ],
                idle_minutes=plan.idle_minutes,
                clock_fn=clock.now,
            )
            deploy_instances(
                plan,
                agent_dir=agent_dir,
                status=status,
                engine_factory=lambda _name: eng,
                sleep_fn=lambda dt: clock.advance(dt),
                clock_fn=clock.now,
            )
            snap = status.snapshot()

        # Instance 0 must become healthy BEFORE instance 1 starts!
        self.assertEqual(
            events,
            [
                "install:vllm",
                "download:qwen3.8-27b-uc-1m",
                "download:qwen3-8b-fp8",
                "start:qwen3.8-27b-uc-1m",
                "healthy:qwen3.8-27b-uc-1m",
                "start:qwen3-8b-fp8",
                "healthy:qwen3-8b-fp8",
            ],
        )
        self.assertEqual(snap["phase"], "ready")
        self.assertTrue(all(i["state"] == "ready" for i in snap["instances"]))

    def test_deploy_deadline_counts_install_and_download_elapsed_time(self) -> None:
        raw = self._build_two_instance_plan_dict()
        raw["deploy_deadline_s"] = 100.0
        raw["instances"] = [raw["instances"][0]]
        plan = parse_plan(raw)
        clock = FakeClock(start=1000.0)
        started_at = clock.now()

        class _SlowPrepareEngine(_FakeSequentialEngine):
            def install(self, run_fn, log_fn) -> None:
                clock.advance(60.0)

            def download(self, inst: InstancePlan, run_fn, log_fn) -> Path:
                clock.advance(50.0)  # Total 110s > 100s deploy_deadline_s!
                return Path("/tmp_unused") / inst.entry_id

            def probe_health(self, inst: InstancePlan) -> str | None:
                return "ConnectionRefusedError: not listening"

        eng = _SlowPrepareEngine([], healthy_after_polls=999)
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            status = StatusStore(
                agent_dir / "status.json",
                deployment_id=plan.deployment_id,
                steps=eng.steps(list(plan.instances)),
                instances=[
                    {
                        "entry_id": i.entry_id,
                        "port": i.port,
                        "state": "pending",
                        "error": None,
                        "busy": False,
                        "activity": None,
                        "view": None,
                    }
                    for i in plan.instances
                ],
                idle_minutes=plan.idle_minutes,
                clock_fn=clock.now,
            )
            with self.assertRaises(TimeoutError):
                deploy_instances(
                    plan,
                    agent_dir=agent_dir,
                    status=status,
                    deploy_started_at=started_at,
                    engine_factory=lambda _name: eng,
                    sleep_fn=lambda dt: clock.advance(dt),
                    clock_fn=clock.now,
                )
            snap = status.snapshot()
            start_step = [s for s in snap["steps"] if s["key"] == "start:qwen3.8-27b-uc-1m"][0]
            self.assertEqual(start_step["state"], "failed")
            self.assertEqual(snap["instances"][0]["state"], "failed")
            # Must not have granted a fresh 100s window after download (clock stayed at 1110.0).
            self.assertEqual(clock.now(), 1110.0)


if __name__ == "__main__":
    unittest.main()
