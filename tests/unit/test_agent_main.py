"""Unit tests for agent/main.py Phase 2 orchestration (convert/smoke/DeterministicFailure/N2)."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from agent.engines import DeterministicFailure, Engine
from agent.main import run_agent
from agent.plan import InstancePlan
from agent.protocol import AGENT_LOG_FILENAME, STATUS_FILENAME


class _DummyProc:
    def __init__(self, exit_code: int | None = None) -> None:
        self.stopped = False
        self.exit_code = exit_code  # set: the process has already ended with this returncode

    def poll(self) -> int | None:
        if self.exit_code is not None:
            return self.exit_code
        return 0 if self.stopped else None

    def terminate(self) -> None:
        self.stopped = True

    def wait(self, timeout: float | None = None) -> int:
        self.stopped = True
        return 0


class _ScriptedEngine(Engine):
    name = "comfyui"

    def __init__(
        self,
        *,
        smoke_fails: bool = False,
        reuse_running: bool = False,
        stuck_after: int | None = None,
        probe_results: tuple[str | None, ...] = (),
        exit_code: int | None = None,
    ) -> None:
        self.smoke_fails = smoke_fails
        self.reuse_running = reuse_running
        self.stuck_after = stuck_after
        self.probe_results = list(probe_results)  # one per probe, in order; then the endpoint answers
        self.probe_calls = 0
        self.exit_code = exit_code
        self.events: list[str] = []
        self.smoke_timeout_seen: float | None = None
        self.stop_calls = 0
        self.measure_calls = 0
        self.state_tag = "persisted"

    def steps(self, instances: list[InstancePlan]) -> list[dict[str, Any]]:
        inst = instances[0]
        return [
            {"key": "install:comfyui", "state": "pending", "progress": None},
            {"key": f"download:{inst.entry_id}", "state": "pending", "progress": None},
            {"key": f"convert:{inst.entry_id}", "state": "pending", "progress": None},
            {"key": f"start:{inst.entry_id}", "state": "pending", "progress": None},
            {"key": f"smoke:{inst.entry_id}", "state": "pending", "progress": None},
        ]

    def install(self, run_fn: Any, log_fn: Any) -> None:
        self.events.append("install")

    def download(self, inst: InstancePlan, run_fn: Any, log_fn: Any) -> Path:
        self.events.append("download")
        return Path("/content/models/comfyui")

    def convert(self, inst: InstancePlan, model_dir: Path, run_fn: Any, log_fn: Any, progress_fn: Any = None) -> None:
        self.events.append("convert")
        if progress_fn:
            progress_fn("50%")

    def can_reuse(self, inst: InstancePlan, log_fn: Any = lambda _m: None) -> bool:
        self.events.append("can_reuse")
        return self.reuse_running

    def start(self, inst: InstancePlan, model_dir: Path, log_path: Path, popen_fn: Any) -> Any:
        self.events.append("start")
        return _DummyProc(self.exit_code)

    def probe_health(self, inst: InstancePlan) -> str | None:
        self.probe_calls += 1
        return self.probe_results.pop(0) if self.probe_results else None

    def smoke(
        self,
        inst: InstancePlan,
        model_dir: Path,
        log_fn: Any,
        progress_fn: Any = None,
        *,
        timeout_s: float | None = None,
        log_path: Path | None = None,
        reused: bool = False,
    ) -> None:
        self.events.append(f"smoke:reused={reused}")
        self.smoke_timeout_seen = timeout_s
        if self.smoke_fails:
            raise DeterministicFailure("smoke graph failed")

    def measure(self, inst: InstancePlan) -> dict[str, Any]:
        self.measure_calls += 1
        if self.stuck_after is not None and self.measure_calls >= self.stuck_after:
            return {
                "busy": False,
                "failed": True,
                "error": "任务 j-stuck 超时卡死",
                "activity": "卡死",
                "view": {"compute_backend": self.state_tag, "images_done": 0, "stuck": True},
            }
        return {
            "busy": False,
            "activity": "空闲",
            "view": {"compute_backend": self.state_tag, "images_done": 2, "stuck": False},
        }

    def stop(self, inst: InstancePlan, proc: Any, log_fn: Any = lambda _m: None) -> None:
        self.stop_calls += 1
        super().stop(inst, proc, log_fn)


def _write_plan(path: Path, *, deploy_deadline_s: int = 3600, smoke_timeout_s: int = 900) -> None:
    plan = {
        "deployment_id": "dep-main-1",
        "machine_id": "p1-m1",
        "idle_minutes": 30,
        "deploy_deadline_s": deploy_deadline_s,
        "gpu": {"id": "CPU", "vram_gib": 0},
        "engines_disk_gib": {"comfyui": 8},
        "disk_need_gib": 10,
        "instances": [
            {
                "entry_id": "qwen-image-2.1-uc",
                "served_name": "qwen-image-2.1",
                "kind": "image",
                "engine": "comfyui",
                "vram_share": 0.625,
                "entry": {
                    "id": "qwen-image-2.1-uc",
                    "engine_args": {"smoke": {"timeout_s": smoke_timeout_s, "graph": {}}},
                },
            }
        ],
    }
    path.write_text(json.dumps(plan), encoding="utf-8")


class TestAgentMainPhase2(unittest.TestCase):
    def test_full_lifecycle_runs_convert_and_smoke_before_ready_and_shares_engine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            plan_p = agent_dir / "plan.json"
            _write_plan(plan_p, deploy_deadline_s=200, smoke_timeout_s=900)
            eng = _ScriptedEngine()
            stop_ev = threading.Event()
            factory_calls = 0

            def _factory(name: str) -> Engine:
                nonlocal factory_calls
                factory_calls += 1
                return eng

            def _sleep(_s: float) -> None:
                if eng.measure_calls >= 1:
                    stop_ev.set()

            rc = run_agent(
                plan_p,
                agent_dir=agent_dir,
                engine_factory=_factory,
                disk_fn=lambda: (200.0, 50.0, 150.0),
                vram_fn=lambda: (0.0, 0.0),
                clock_fn=lambda: 1000.0,
                sleep_fn=_sleep,
                stop_event=stop_ev,
                heartbeat_interval_s=0.01,
            )
            self.assertEqual(rc, 0)
            # Single engine instance created and shared across steps, deploy, measure, stop.
            self.assertEqual(factory_calls, 1)
            self.assertEqual(
                eng.events, ["install", "download", "convert", "can_reuse", "start", "smoke:reused=False"]
            )
            # N2: smoke timeout clamped to remaining deploy_deadline (200s < 900s).
            self.assertEqual(eng.smoke_timeout_seen, 200.0)
            self.assertEqual(eng.stop_calls, 1)

            st = json.loads((agent_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(st["phase"], "ready")
            self.assertEqual(st["instances"][0]["state"], "ready")
            self.assertEqual(st["instances"][0]["view"]["compute_backend"], "persisted")

    def test_smoke_failure_stops_process_immediately_and_sets_deterministic_true(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            plan_p = agent_dir / "plan.json"
            _write_plan(plan_p)
            eng = _ScriptedEngine(smoke_fails=True)
            stop_ev = threading.Event()

            rc = run_agent(
                plan_p,
                agent_dir=agent_dir,
                engine_factory=lambda _n: eng,
                disk_fn=lambda: (200.0, 50.0, 150.0),
                vram_fn=lambda: (0.0, 0.0),
                clock_fn=lambda: 1000.0,
                sleep_fn=lambda _s: stop_ev.set(),
                stop_event=stop_ev,
                heartbeat_interval_s=0.01,
            )
            self.assertEqual(rc, 1)
            # N2: stop() called on smoke failure to free GPU VRAM immediately.
            self.assertEqual(eng.stop_calls, 1)
            st = json.loads((agent_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(st["phase"], "failed")
            self.assertTrue(st["deterministic"])
            self.assertEqual(st["instances"][0]["state"], "failed")
            step_by_key = {s["key"]: s["state"] for s in st["steps"]}
            self.assertEqual(step_by_key["smoke:qwen-image-2.1-uc"], "failed")

    def test_stuck_job_logs_only_once_on_transition_no_spam(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            plan_p = agent_dir / "plan.json"
            _write_plan(plan_p)
            eng = _ScriptedEngine(stuck_after=1)
            stop_ev = threading.Event()
            ticks = 0

            def _sleep(_s: float) -> None:
                nonlocal ticks
                ticks += 1
                if ticks >= 4:
                    stop_ev.set()

            rc = run_agent(
                plan_p,
                agent_dir=agent_dir,
                engine_factory=lambda _n: eng,
                disk_fn=lambda: (200.0, 50.0, 150.0),
                vram_fn=lambda: (0.0, 0.0),
                clock_fn=lambda: 1000.0,
                sleep_fn=_sleep,
                stop_event=stop_ev,
                heartbeat_interval_s=0.01,
            )
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(eng.measure_calls, 4)
            log_text = (agent_dir / AGENT_LOG_FILENAME).read_text(encoding="utf-8")
            self.assertEqual(log_text.count("任务 j-stuck 超时卡死"), 1)
            st = json.loads((agent_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(st["phase"], "failed")
            self.assertEqual(st["instances"][0]["state"], "failed")

    def _watch(self, eng: _ScriptedEngine, rounds: int) -> tuple[dict[str, Any], str]:
        """Deploy to READY, run `rounds` watch rounds, and return the status file and the agent log."""
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            plan_p = agent_dir / "plan.json"
            _write_plan(plan_p)
            stop_ev = threading.Event()
            heartbeat_s = 0.01
            ticks = 0

            def _sleep(s: float) -> None:
                nonlocal ticks
                # Count the watch loop's own sleeps only (the CPU sampler sleeps once on Linux too).
                if s == heartbeat_s:
                    ticks += 1
                if ticks >= rounds:
                    stop_ev.set()

            rc = run_agent(
                plan_p,
                agent_dir=agent_dir,
                engine_factory=lambda _n: eng,
                disk_fn=lambda: (200.0, 50.0, 150.0),
                vram_fn=lambda: (0.0, 0.0),
                clock_fn=lambda: 1000.0,
                sleep_fn=_sleep,
                stop_event=stop_ev,
                heartbeat_interval_s=heartbeat_s,
            )
            self.assertEqual(rc, 0)
            st = json.loads((agent_dir / STATUS_FILENAME).read_text(encoding="utf-8"))
            return st, (agent_dir / AGENT_LOG_FILENAME).read_text(encoding="utf-8")

    def test_a_ready_instance_survives_a_missed_health_probe_and_is_measured_again(self) -> None:
        # The first probe is the start wait (answered); the first watch round misses.
        eng = _ScriptedEngine(probe_results=(None, "TimeoutError: timed out"))
        st, log_text = self._watch(eng, rounds=2)
        self.assertEqual((st["phase"], st["instances"][0]["state"]), ("ready", "ready"))
        self.assertIn("健康检查未响应（第 1 次", log_text)
        self.assertIn("TimeoutError: timed out", log_text)
        self.assertIn("健康检查恢复", log_text)
        self.assertEqual(eng.measure_calls, 1)  # measured only in the round that answered

    def test_a_ready_instance_whose_process_was_killed_fails_with_the_signal(self) -> None:
        eng = _ScriptedEngine(exit_code=-9)
        st, log_text = self._watch(eng, rounds=2)
        self.assertEqual((st["phase"], st["instances"][0]["state"]), ("failed", "failed"))
        self.assertIn("进程已退出（被信号 SIGKILL（9）终止", st["error"])
        self.assertEqual(log_text.count("进程已退出"), 1)
        self.assertEqual(eng.probe_calls, 1)  # the start wait only; an ended process is not probed
        self.assertEqual(eng.measure_calls, 0)

    def test_reused_instance_skips_start_and_does_not_kill_reused_process_on_exit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            plan_p = agent_dir / "plan.json"
            _write_plan(plan_p)
            eng = _ScriptedEngine(reuse_running=True)
            stop_ev = threading.Event()

            rc = run_agent(
                plan_p,
                agent_dir=agent_dir,
                engine_factory=lambda _n: eng,
                disk_fn=lambda: (200.0, 50.0, 150.0),
                vram_fn=lambda: (0.0, 0.0),
                clock_fn=lambda: 1000.0,
                sleep_fn=lambda _s: stop_ev.set(),
                stop_event=stop_ev,
                heartbeat_interval_s=0.01,
            )
            self.assertEqual(rc, 0)
            self.assertNotIn("start", eng.events)
            self.assertIn("smoke:reused=True", eng.events)
            self.assertEqual(eng.stop_calls, 0)


if __name__ == "__main__":
    unittest.main()
