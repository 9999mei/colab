"""Unit tests for agent/main.py Phase 2 orchestration (convert/smoke/DeterministicFailure/N2)."""

from __future__ import annotations

import dataclasses
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from agent import main as agent_main
from agent.engines import DeterministicFailure, Engine
from agent.main import acquire_lock, run_agent
from agent.plan import InstancePlan
from agent.protocol import (
    AGENT_LOG_FILENAME,
    IDLE_MINUTES_FILENAME,
    LOCK_FILENAME,
    RELEASE_AFTER_READY,
    STATUS_FILENAME,
    STOP_REQUEST_FILENAME,
)
from agent.resources import NVIDIA_SMI_TIMEOUT_S
from agent.status import StatusStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _DummyProc:
    def __init__(self, exit_code: int | None = None) -> None:
        self.pid = 4242  # only ever signalled through _ScriptedEngine.killpg_fn, which records
        self.stopped = False
        self.exit_code = exit_code  # set: the process has already ended with this returncode
        self.returncode: int | None = None  # set once reaped (poll / wait), as Popen's

    def poll(self) -> int | None:
        if self.exit_code is not None:
            self.returncode = self.exit_code
        elif self.stopped:
            self.returncode = 0
        return self.returncode

    def terminate(self) -> None:
        self.stopped = True

    def wait(self, timeout: float | None = None) -> int:
        self.stopped = True
        self.returncode = 0 if self.exit_code is None else self.exit_code
        return self.returncode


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
        super().__init__()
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
        self.signals: list[tuple[int, int]] = []  # (process group, signal) sent by Engine.stop
        self.killpg_fn = lambda pgid, sig: self.signals.append((pgid, sig))
        self.getpgid_fn = lambda pid: pid  # every started instance leads its own group (start_new_session)
        self.waitid_fn = lambda *_a: object()  # the main process has exited at once (unreaped)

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


def _write_plan(
    path: Path, *, deploy_deadline_s: int = 3600, smoke_timeout_s: int = 900, gpu: dict[str, Any] | None = None
) -> None:
    plan = {
        "deployment_id": "dep-main-1",
        "machine_id": "p1-m1",
        "idle_minutes": 30,
        "deploy_deadline_s": deploy_deadline_s,
        "gpu": gpu or {"id": "CPU", "vram_gib": 0},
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



@dataclasses.dataclass
class _Run:
    rc: int
    status: dict[str, Any]
    log: str
    unassigned: list[str]
    lock_free_at_stopped: list[bool]
    idle_file: str | None  # the idle-minutes file at the end


def _supervised(
    eng: _ScriptedEngine,
    *,
    requested: str | None = None,
    release_policy: str | None = None,
    port_answers: Any = lambda _port: False,
    vram: tuple[float, float] = (0.0, 16.0),
    gpu: dict[str, Any] | None = None,
    rounds: int = 200,
    tick_s: float = 0.01,
    on_update: Any = None,
    resources_fn: Any = None,
) -> _Run:
    """Run the agent on _write_plan's plan (with `release_policy` when given); once its deployment is ready or
    failed, a stop request naming `requested` is written (as the manager writes it); `on_update(agent_dir, doc)`
    sees every status write. Each round of the agent's loops moves its clock by `tick_s`; the run is ended after
    `rounds` of them if nothing ends it first."""
    with tempfile.TemporaryDirectory() as td:
        agent_dir = Path(td)
        plan_p = agent_dir / "plan.json"
        _write_plan(plan_p, gpu=gpu)
        if release_policy is not None:
            plan = json.loads(plan_p.read_text(encoding="utf-8"))
            plan_p.write_text(json.dumps({**plan, "release_policy": release_policy}), encoding="utf-8")
        stop_ev = threading.Event()
        unassigned: list[str] = []
        lock_free_at_stopped: list[bool] = []
        clock = [1000.0]
        ticks = [0]
        real_update = StatusStore.update

        def spy_update(store: StatusStore, mutator: Any) -> dict[str, Any]:
            doc = real_update(store, mutator)
            request = agent_dir / STOP_REQUEST_FILENAME
            if requested is not None and doc["phase"] in ("ready", "failed") and not request.exists():
                request.write_text(requested + "\n", encoding="utf-8")
            if doc["phase"] == "stopped" and not lock_free_at_stopped:
                fp = acquire_lock(agent_dir / LOCK_FILENAME)
                lock_free_at_stopped.append(fp is not None)
                if fp is not None:
                    fp.close()
            if on_update is not None:
                on_update(agent_dir, doc)
            return doc

        def sleep(seconds: float) -> None:
            if seconds == 0.01:  # a round of one of the agent's loops
                clock[0] += tick_s
                ticks[0] += 1
                if ticks[0] >= rounds:
                    stop_ev.set()
            else:
                clock[0] += seconds
            stop_ev.wait(0.01)  # the heartbeat thread acts meanwhile

        with mock.patch.object(StatusStore, "update", spy_update):
            rc = run_agent(
                plan_p,
                agent_dir=agent_dir,
                engine_factory=lambda _n: eng,
                disk_fn=lambda: (200.0, 50.0, 150.0),
                vram_fn=lambda: vram,
                resources_fn=(lambda: resources_fn(agent_dir)) if resources_fn is not None else lambda: {
                    "vram_used_gib": 0.0, "vram_total_gib": 16.0, "ram_used_gib": 1.0, "ram_total_gib": 16.0,
                    "disk_used_gib": 50.0, "disk_total_gib": 200.0, "at": clock[0],
                },
                unassign_fn=lambda: unassigned.append("unassign"),
                clock_fn=lambda: clock[0],
                sleep_fn=sleep,
                stop_event=stop_ev,
                heartbeat_interval_s=0.01,
                port_answers_fn=port_answers,
            )
        idle = agent_dir / IDLE_MINUTES_FILENAME
        return _Run(
            rc=rc,
            status=json.loads((agent_dir / STATUS_FILENAME).read_text(encoding="utf-8")),
            log=(agent_dir / AGENT_LOG_FILENAME).read_text(encoding="utf-8"),
            unassigned=unassigned,
            lock_free_at_stopped=lock_free_at_stopped,
            idle_file=idle.read_text(encoding="utf-8").strip() if idle.exists() else None,
        )


class TestStopRequest(unittest.TestCase):
    """A stop request (更换模型) ends this deployment's agent without releasing the machine."""

    def _run(
        self,
        eng: _ScriptedEngine,
        *,
        requested: str,
        port_answers: Any = lambda _port: False,
        vram: tuple[float, float] = (0.0, 16.0),
        gpu: dict[str, Any] | None = None,
        rounds: int = 200,
    ) -> tuple[int, dict[str, Any], str, list[str], list[bool]]:
        r = _supervised(eng, requested=requested, port_answers=port_answers, vram=vram, gpu=gpu, rounds=rounds)
        return r.rc, r.status, r.log, r.unassigned, r.lock_free_at_stopped

    def test_a_request_naming_this_deployment_ends_a_ready_agent_and_its_instances(self) -> None:
        eng = _ScriptedEngine()
        rc, st, log_text, unassigned, lock_free = self._run(eng, requested="dep-main-1")
        self.assertEqual(rc, 0)
        self.assertEqual((st["phase"], st["error"]), ("stopped", None))
        self.assertEqual([i["state"] for i in st["instances"]], ["stopped"])
        self.assertEqual(eng.signals, [(4242, signal.SIGTERM), (4242, signal.SIGKILL)])  # the whole group
        self.assertEqual(unassigned, [])  # the machine is not released
        self.assertEqual(lock_free, [True])  # the lock was free once "stopped" could be read
        self.assertIn("收到停止请求", log_text)

    def test_a_request_ends_a_failed_agent_too(self) -> None:
        eng = _ScriptedEngine(smoke_fails=True)
        rc, st, _log, unassigned, _lock = self._run(eng, requested="dep-main-1")
        self.assertEqual((rc, st["phase"], unassigned), (1, "stopped", []))

    def test_a_request_naming_another_deployment_is_ignored(self) -> None:
        eng = _ScriptedEngine()
        rc, st, log_text, _unassigned, _lock = self._run(eng, requested="dep-other", rounds=50)
        self.assertEqual((rc, st["phase"]), (0, "ready"))
        self.assertNotIn("收到停止请求", log_text)

    def test_what_still_answers_or_holds_gpu_memory_is_named(self) -> None:
        eng = _ScriptedEngine()
        rc, st, log_text, _unassigned, _lock = self._run(
            eng, requested="dep-main-1", port_answers=lambda port: port == 8001,
            vram=(3.2, 16.0), gpu={"id": "G4", "vram_gib": 16},
        )
        self.assertEqual((rc, st["phase"]), (0, "stopped"))
        self.assertEqual(st["error"], "端口 8001（qwen-image-2.1-uc）仍有服务应答；显存仍占用 3.2 GiB（>1 GiB）")
        self.assertIn("已按停止请求结束：端口 8001", log_text)


    def test_a_launch_that_finds_a_stop_request_for_its_deployment_does_not_start(self) -> None:
        """A launch the kernel queued behind the agent that request stopped: it takes no lock, writes no state."""
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            _write_plan(agent_dir / "plan.json")
            (agent_dir / STOP_REQUEST_FILENAME).write_text("dep-main-1\n", encoding="utf-8")
            eng = _ScriptedEngine()
            rc = run_agent(agent_dir / "plan.json", agent_dir=agent_dir, engine_factory=lambda _n: eng,
                           unassign_fn=lambda: self.fail("released"))
            self.assertEqual(rc, 0)
            self.assertEqual(eng.events, [])
            self.assertEqual(sorted(p.name for p in agent_dir.iterdir()),
                             [AGENT_LOG_FILENAME, "plan.json", STOP_REQUEST_FILENAME])  # no lock, status or idle file
            self.assertIn("停止请求指向本次部署 dep-main-1：这次启动不运行", (agent_dir / AGENT_LOG_FILENAME).read_text(encoding="utf-8"))

    def test_the_lock_is_released_and_stopped_written_when_ending_an_instance_fails(self) -> None:
        eng = _ScriptedEngine()
        eng.stop = lambda _inst, _proc, _log=None: (_ for _ in ()).throw(OSError("I/O error"))  # type: ignore[method-assign]
        rc, st, _log, _unassigned, lock_free = self._run(eng, requested="dep-main-1")
        self.assertEqual((rc, st["phase"], st["error"]), (0, "stopped", "结束实例时出错：I/O error"))
        self.assertEqual(lock_free, [True])

    def test_the_heartbeat_thread_is_waited_for_as_long_as_nvidia_smi_may_take(self) -> None:
        """The agent ends while its heartbeat thread is inside a sample (nvidia-smi, bounded by its timeout): that
        thread's last status write comes before run_agent returns, never after (the kernel outlives the agent)."""
        self.assertGreater(agent_main.HEARTBEAT_JOIN_S, NVIDIA_SMI_TIMEOUT_S)
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            _write_plan(agent_dir / "plan.json")
            stop = threading.Event()
            entered, sampled = threading.Event(), threading.Event()
            calls = [0]

            def sample() -> dict[str, Any]:
                calls[0] += 1
                if calls[0] == 3:  # a slow nvidia-smi while the agent ends
                    entered.set()
                    stop.wait(5.0)
                    sampled.wait(0.3)
                    sampled.set()
                return {"vram_used_gib": 0.0, "vram_total_gib": 0.0, "ram_used_gib": 1.0, "ram_total_gib": 16.0,
                        "disk_used_gib": 10.0, "disk_total_gib": 200.0, "at": float(calls[0])}

            def end_once_sampling(_s: float) -> None:
                if entered.wait(5.0):
                    stop.set()

            with mock.patch.object(agent_main, "HEARTBEAT_JOIN_S", 2.0):
                run_agent(agent_dir / "plan.json", agent_dir=agent_dir, engine_factory=lambda _n: _ScriptedEngine(),
                          disk_fn=lambda: (200.0, 50.0, 150.0), resources_fn=sample, clock_fn=lambda: 1000.0,
                          sleep_fn=end_once_sampling, stop_event=stop, heartbeat_interval_s=0.01)
            at_return = (agent_dir / STATUS_FILENAME).read_text(encoding="utf-8")
            self.assertTrue(sampled.is_set(), "run_agent returned while its heartbeat was still sampling")
            self.assertEqual(json.loads(at_return)["resources"]["at"], 3.0)  # its last heartbeat is in the file


class TestReleaseAfterReady(unittest.TestCase):
    """release_policy after_ready (更换模型's new deployment): no self-release until every instance is ready."""

    def test_a_deployment_that_fails_is_never_released(self) -> None:
        released = _supervised(_ScriptedEngine(smoke_fails=True), rounds=100, tick_s=1.0)  # 100 s > the 30 s grace
        self.assertEqual(released.unassigned, ["unassign"])  # as any deployment with idle release 30
        kept = _supervised(_ScriptedEngine(smoke_fails=True), release_policy=RELEASE_AFTER_READY, rounds=100, tick_s=1.0)
        self.assertEqual((kept.status["phase"], kept.unassigned, kept.idle_file), ("failed", [], "0"))
        self.assertEqual(kept.status["idle"]["minutes"], 0)

    def test_once_ready_the_plans_minutes_are_in_force_unless_the_manager_wrote_others(self) -> None:
        idle_while_deploying: list[str] = []

        def look(agent_dir: Path, doc: dict[str, Any]) -> None:
            if doc["phase"] == "preparing":
                idle_while_deploying.append((agent_dir / IDLE_MINUTES_FILENAME).read_text(encoding="utf-8").strip())

        armed = _supervised(_ScriptedEngine(), release_policy=RELEASE_AFTER_READY, rounds=50, on_update=look)
        self.assertEqual(set(idle_while_deploying), {"0"})
        self.assertEqual((armed.status["phase"], armed.idle_file, armed.status["idle"]["minutes"]), ("ready", "30", 30))
        self.assertIn("空闲释放 30 分钟开始生效", armed.log)

        def user_writes_15(agent_dir: Path, doc: dict[str, Any]) -> None:
            if doc["phase"] == "preparing" and any(s["state"] == "current" for s in doc["steps"]):
                (agent_dir / IDLE_MINUTES_FILENAME).write_text("15\n", encoding="utf-8")

        kept = _supervised(_ScriptedEngine(), release_policy=RELEASE_AFTER_READY, rounds=50, on_update=user_writes_15)
        self.assertEqual((kept.idle_file, kept.status["idle"]["minutes"]), ("15", 15))
        self.assertIn("空闲释放已在部署期间改为 15 分钟，保留该设置", kept.log)


def _gone(pid: int) -> bool:
    """No such process, or only its exit status is left (a zombie its new parent has not reaped yet)."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:
        return True
    return stat.rsplit(")", 1)[1].split()[0] == "Z"


def _until(condition: Any, within_s: float = 10.0) -> bool:
    give_up_at = time.monotonic() + within_s
    while not condition():
        if time.monotonic() >= give_up_at:
            return False
        time.sleep(0.05)  # polling the process table until the condition holds
    return True


@unittest.skipUnless(sys.platform.startswith("linux"), "the agent runs on Linux; reads /proc")
class TestGroupStop(unittest.TestCase):
    """Engine.stop on real processes: an instance whose main process started a worker of its own."""

    def setUp(self) -> None:
        self.eng = _ScriptedEngine()
        for name in ("getpgid_fn", "killpg_fn", "waitid_fn"):  # the real ones, not the scripted engine's
            delattr(self.eng, name)
        self.log: list[str] = []

    def _instance(self) -> tuple[subprocess.Popen[str], int]:
        """A main process leading its own group (as every engine starts one) and the worker it started."""
        worker = "import time; time.sleep(120)"
        main = ("import subprocess, sys, time; "
                f"w = subprocess.Popen([sys.executable, '-c', {worker!r}]); print(w.pid, flush=True); time.sleep(120)")
        proc = subprocess.Popen([sys.executable, "-c", main], stdout=subprocess.PIPE, text=True, start_new_session=True)
        self.addCleanup(lambda: proc.poll() is None and proc.kill())
        assert proc.stdout is not None
        self.addCleanup(proc.stdout.close)
        worker_pid = int(proc.stdout.readline())
        self.addCleanup(lambda: _gone(worker_pid) or os.kill(worker_pid, signal.SIGKILL))
        self.eng.record_group(proc)
        return proc, worker_pid

    def test_stop_ends_the_main_process_and_its_worker(self) -> None:
        proc, worker = self._instance()
        self.eng.stop(None, proc, self.log.append)  # type: ignore[arg-type]
        self.assertIsNotNone(proc.returncode)
        self.assertTrue(_until(lambda: _gone(worker)), "the worker outlived the stop")
        self.assertEqual(self.log, [])

    def test_a_worker_left_by_a_main_process_that_already_died_is_ended(self) -> None:
        proc, worker = self._instance()
        proc.kill()
        proc.wait()  # reaped, as a health poll reaps it
        self.assertFalse(_gone(worker))
        self.eng.stop(None, proc, self.log.append)  # type: ignore[arg-type]
        self.assertTrue(_until(lambda: _gone(worker)), "the leftover worker was not ended")

    def test_a_group_id_that_another_process_took_is_left_alone(self) -> None:
        other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True)
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        reaped = type("_Reaped", (), {"pid": other.pid, "returncode": -9})()  # an instance that had this pid
        self.eng.record_group(other)  # the number was that instance's group at its spawn
        self.eng.stop(None, reaped, self.log.append)  # type: ignore[arg-type]
        self.assertIsNone(other.poll())
        self.assertEqual(self.log, [f"实例主进程 {other.pid} 已结束，该进程号已属于另一个进程：不向进程组 {other.pid} 发送信号"])


class TestLaunchScript(unittest.TestCase):
    def test_a_launch_imports_the_uploaded_agent_not_the_one_the_kernel_ran_before(self) -> None:
        """agent/launch.py runs in the kernel that may hold an earlier deployment's agent modules (更换模型)."""
        with tempfile.TemporaryDirectory() as td:
            for which in ("old", "new"):
                pkg = Path(td) / which / "agent"
                pkg.mkdir(parents=True)
                (pkg / "__init__.py").write_text("", encoding="utf-8")
                (pkg / "main.py").write_text(f"def main(_plan):\n    print({which!r})\n", encoding="utf-8")
            kernel = "\n".join([
                "import runpy, sys",
                f"sys.path.insert(0, {str(Path(td) / 'old')!r})",
                "import agent.main",  # the earlier deployment's agent, still cached in the kernel
                f"sys.path[0] = {str(Path(td) / 'new')!r}",  # the upload replaced it on disk
                f"runpy.run_path({str(PROJECT_ROOT / 'agent' / 'launch.py')!r})",
            ])
            out = subprocess.run([sys.executable, "-I", "-c", kernel], capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout, "new\n")


if __name__ == "__main__":
    unittest.main()
