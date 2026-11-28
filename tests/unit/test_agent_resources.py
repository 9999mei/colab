"""Unit tests for VM resource parsing (nvidia-smi, /proc/meminfo) and preflight checks."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
from pathlib import Path

from agent.main import run_agent
from agent.plan import parse_plan
from agent.protocol import RESOURCES_KEYS
from agent.resources import (
    CpuSampler,
    VRAM_REPORT_TOLERANCE,
    check_preflight,
    compute_cpu_percent,
    parse_meminfo,
    parse_nvidia_smi,
    parse_proc_stat,
    run_preflight,
    sample_resources,
)
from manager.catalog import GpuSpec, load_catalog
from manager.placement import instance_plan
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH, own_names
from tests.fixtures.fakes import FakeClock


class TestAgentResources(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT)

    def _plan(self):
        return parse_plan(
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

    def test_parse_nvidia_smi_and_meminfo(self) -> None:
        used, total = parse_nvidia_smi("86630, 98304\n")
        self.assertAlmostEqual(used, 84.6, places=1)
        self.assertAlmostEqual(total, 96.0, places=1)

        meminfo = (
            "MemTotal:       188743680 kB\n"
            "MemFree:         20000000 kB\n"
            "MemAvailable:   146800640 kB\n"
        )
        ram_used, ram_total = parse_meminfo(meminfo)
        self.assertAlmostEqual(ram_total, 180.0, places=1)
        self.assertAlmostEqual(ram_used, 40.0, places=1)

    def test_preflight_passes_when_disk_and_vram_sufficient(self) -> None:
        plan = self._plan()
        self.assertIsNone(check_preflight(plan, disk_free_gib=120.0, vram_total_gib=96.0))

    def test_preflight_deterministic_failure_on_low_disk_or_vram(self) -> None:
        plan = self._plan()
        # Plan disk_need_gib = 12 + 31 = 43 GiB
        err_disk = check_preflight(plan, disk_free_gib=30.0, vram_total_gib=96.0)
        self.assertIsNotNone(err_disk)
        self.assertIn("磁盘", err_disk)

        err_vram = check_preflight(plan, disk_free_gib=120.0, vram_total_gib=15.0)
        self.assertIsNotNone(err_vram)
        self.assertIn("显存", err_vram)

    def test_preflight_vram_report_tolerance_and_model_vram_floor(self) -> None:
        """Regression C16-1: tolerate ECC/GiB nvidia-smi delta, reject low-tier GPU & undersized VRAM."""
        # Real measured backfill in models.json: L4 22 GiB, A100 235 GiB (not estimated).
        self.assertEqual(self.catalog.gpus["L4"].vram_gib, 22.0)
        self.assertEqual(self.catalog.gpus["A100"].disk_gib, 235.0)
        self.assertFalse(self.catalog.gpus["A100"].disk_estimated)
        self.assertAlmostEqual(VRAM_REPORT_TOLERANCE, 0.92, places=4)

        # Real Colab L4 reports 23034 MiB (22.49 GiB): passes against both catalog L4 (22) and nominal 24.
        _, l4_actual = parse_nvidia_smi("0, 23034\n")
        self.assertAlmostEqual(l4_actual, 22.49, places=2)
        l4_plan = parse_plan(
            instance_plan(
                machine_id="p-l4",
                deployment_id="dep-l4",
                gpu=self.catalog.gpus["L4"],
                entries=[self.catalog.models["qwen3-8b-fp8"]],
                served=own_names(self.catalog),
                engines=self.catalog.engines,
                idle_minutes=30,
            )
        )
        self.assertIsNone(check_preflight(l4_plan, disk_free_gib=120.0, vram_total_gib=l4_actual))
        l4_nominal24 = parse_plan(
            instance_plan(
                machine_id="p-l4-24",
                deployment_id="dep-l4-24",
                gpu=GpuSpec(id="L4", vram_gib=24.0, disk_gib=166.0, disk_estimated=True),
                entries=[self.catalog.models["qwen3-8b-fp8"]],
                served=own_names(self.catalog),
                engines=self.catalog.engines,
                idle_minutes=30,
            )
        )
        self.assertIsNone(check_preflight(l4_nominal24, disk_free_gib=120.0, vram_total_gib=l4_actual))

        # Real H100 (79.65 < 80) and G4 (95.59 < 96) also pass tolerance.
        h100_plan = parse_plan(
            instance_plan(
                machine_id="p-h100",
                deployment_id="dep-h100",
                gpu=self.catalog.gpus["H100"],
                entries=[self.catalog.models["qwen3.8-27b-uc-1m"]],
                served=own_names(self.catalog),
                engines=self.catalog.engines,
                idle_minutes=30,
            )
        )
        self.assertIsNone(check_preflight(h100_plan, disk_free_gib=120.0, vram_total_gib=79.65))
        g4_dual_plan = parse_plan(
            instance_plan(
                machine_id="p-g4",
                deployment_id="dep-g4",
                gpu=self.catalog.gpus["G4"],
                entries=[
                    self.catalog.models["qwen3.8-27b-uc-1m"],
                    self.catalog.models["qwen3-8b-fp8"],
                ],
                served=own_names(self.catalog),
                engines=self.catalog.engines,
                idle_minutes=30,
            )
        )
        self.assertIsNone(check_preflight(g4_dual_plan, disk_free_gib=150.0, vram_total_gib=95.59))

        # Lower-tier mis-allocation (T4 15.0 GiB on L4 plan) is still rejected even for a tiny model.
        raw_l4_small = instance_plan(
            machine_id="p-l4-small",
            deployment_id="dep-l4-small",
            gpu=self.catalog.gpus["L4"],
            entries=[self.catalog.models["qwen3-8b-fp8"]],
            served=own_names(self.catalog),
            engines=self.catalog.engines,
            idle_minutes=30,
        )
        raw_l4_small["instances"][0]["entry"]["vram_gib"] = 10.0
        err_low_tier = check_preflight(
            parse_plan(raw_l4_small), disk_free_gib=120.0, vram_total_gib=15.0
        )
        self.assertIsNotNone(err_low_tier)
        self.assertIn("显存", err_low_tier or "")

        # Even if GPU passes 0.92 tolerance (90.0 >= 96*0.92=88.32), declared model sum (92.0) > actual rejects.
        raw_g4_tight = instance_plan(
            machine_id="p-g4-tight",
            deployment_id="dep-g4-tight",
            gpu=self.catalog.gpus["G4"],
            entries=[
                self.catalog.models["qwen3.8-27b-uc-1m"],
                self.catalog.models["qwen3-8b-fp8"],
            ],
            served=own_names(self.catalog),
            engines=self.catalog.engines,
            idle_minutes=30,
        )
        raw_g4_tight["instances"][1]["entry"]["vram_gib"] = 27.0  # 65 + 27 = 92 > 90.0
        err_model_floor = check_preflight(
            parse_plan(raw_g4_tight), disk_free_gib=150.0, vram_total_gib=90.0
        )
        self.assertIsNotNone(err_model_floor)
        self.assertIn("显存", err_model_floor or "")
        self.assertIn("92.0", err_model_floor or "")

    def test_run_preflight_cpu_skips_vram_and_wraps_nvidia_smi_error(self) -> None:
        raw_cpu = instance_plan(
            machine_id="cpu-m1",
            deployment_id="dep-cpu",
            gpu=self.catalog.gpus["G4"],
            entries=[self.catalog.models["qwen3-8b-fp8"]],
            served=own_names(self.catalog),
            engines=self.catalog.engines,
            idle_minutes=15,
        )
        raw_cpu["gpu"] = {"id": "CPU", "vram_gib": 0}
        cpu_plan = parse_plan(raw_cpu)
        self.assertTrue(cpu_plan.is_cpu)

        def broken_nvidia_smi():
            raise FileNotFoundError("nvidia-smi not found")

        # 1. CPU plan skips nvidia-smi completely when disk is sufficient.
        self.assertIsNone(
            run_preflight(
                cpu_plan,
                disk_fn=lambda: (10.0, 100.0, 90.0),
                vram_fn=broken_nvidia_smi,
            )
        )

        # 2. Disk is checked before nvidia-smi (e.g. R1-7 oversized disk on CPU VM).
        gpu_plan = self._plan()
        err_disk_first = run_preflight(
            gpu_plan,
            disk_fn=lambda: (90.0, 100.0, 10.0),
            vram_fn=broken_nvidia_smi,
        )
        self.assertIsNotNone(err_disk_first)
        self.assertIn("磁盘", err_disk_first or "")

        # 3. On GPU plan with enough disk, nvidia-smi error becomes deterministic failure (no crash).
        err_smi = run_preflight(
            gpu_plan,
            disk_fn=lambda: (10.0, 200.0, 190.0),
            vram_fn=broken_nvidia_smi,
        )
        self.assertIsNotNone(err_smi)
        self.assertIn("nvidia-smi", err_smi or "")

        # 4. End-to-end run_agent records deterministic=True in status.json instead of crashing.
        with tempfile.TemporaryDirectory() as td:
            agent_dir = Path(td)
            plan_p = agent_dir / "plan.json"
            raw_gpu = instance_plan(
                machine_id="p1-m1",
                deployment_id="dep-gpu",
                gpu=self.catalog.gpus["G4"],
                entries=[self.catalog.models["qwen3-8b-fp8"]],
                served=own_names(self.catalog),
                engines=self.catalog.engines,
                idle_minutes=15,
            )
            plan_p.write_text(json.dumps(raw_gpu), encoding="utf-8")
            stop = threading.Event()
            clock = FakeClock()

            def stop_on_sleep(_dt: float) -> None:
                stop.set()

            rc = run_agent(
                plan_p,
                agent_dir=agent_dir,
                disk_fn=lambda: (10.0, 200.0, 190.0),
                vram_fn=broken_nvidia_smi,
                resources_fn=lambda: {
                    "vram_used_gib": 0.0, "vram_total_gib": 0.0,
                    "ram_used_gib": 1.0, "ram_total_gib": 16.0,
                    "disk_used_gib": 10.0, "disk_total_gib": 200.0, "at": clock.now(),
                },
                clock_fn=clock.now,
                sleep_fn=stop_on_sleep,
                stop_event=stop,
                heartbeat_interval_s=0.01,
            )
            self.assertEqual(rc, 1)
            st = json.loads((agent_dir / "status.json").read_text(encoding="utf-8"))
            self.assertEqual(st["phase"], "failed")
            self.assertTrue(st["deterministic"])
            self.assertIn("nvidia-smi", st["error"])

    def test_run_agent_joins_heartbeat_thread_before_returning(self) -> None:
        """Regression B-1: hb_thread must exit before run_agent returns so temp dirs never race."""
        for _ in range(5):
            with tempfile.TemporaryDirectory() as td:
                agent_dir = Path(td)
                plan_p = agent_dir / "plan.json"
                raw_gpu = instance_plan(
                    machine_id="p1-m1",
                    deployment_id="dep-join",
                    gpu=self.catalog.gpus["G4"],
                    entries=[self.catalog.models["qwen3-8b-fp8"]],
                    served=own_names(self.catalog),
                    engines=self.catalog.engines,
                    idle_minutes=15,
                )
                plan_p.write_text(json.dumps(raw_gpu), encoding="utf-8")
                stop = threading.Event()
                clock = FakeClock()
                hb_entered = threading.Event()

                def slow_resources() -> dict[str, float]:
                    hb_entered.set()
                    time.sleep(0.05)
                    return {
                        "vram_used_gib": 0.0, "vram_total_gib": 0.0,
                        "ram_used_gib": 1.0, "ram_total_gib": 16.0,
                        "disk_used_gib": 10.0, "disk_total_gib": 200.0, "at": clock.now(),
                    }

                def stop_on_sleep(_dt: float) -> None:
                    hb_entered.wait(timeout=1.0)
                    stop.set()

                rc = run_agent(
                    plan_p,
                    agent_dir=agent_dir,
                    disk_fn=lambda: (10.0, 200.0, 190.0),
                    vram_fn=lambda: (_ for _ in ()).throw(FileNotFoundError("no smi")),
                    resources_fn=slow_resources,
                    clock_fn=clock.now,
                    sleep_fn=stop_on_sleep,
                    stop_event=stop,
                    heartbeat_interval_s=0.01,
                )
                self.assertEqual(rc, 1)
                alive_hb = [t for t in threading.enumerate() if t.name == "agent-heartbeat" and t.is_alive()]
                self.assertEqual(alive_hb, [], "agent-heartbeat thread still alive after run_agent returned!")

    def test_cpu_sampler_proc_stat_delta_cores_and_fallback(self) -> None:
        """ST-1: /proc/stat parsing, delta_total<=0 -> 0.0, clamp, CpuSampler zero-block & fallback."""
        # Standard 10-column Linux /proc/stat line: guest/guest_nice (cols 8..9) excluded from total.
        stat0 = "cpu  100 0 50 800 50 0 0 0 999 999\ncpu0 50 0 25 400 25 0 0 0 0 0\n"
        # idle = 800 + 50 = 850, total = 100+0+50+800+50+0+0+0 = 1000
        self.assertEqual(parse_proc_stat(stat0), (850, 1000))
        with self.assertRaises(ValueError):
            parse_proc_stat("intr 123\n")

        # delta_total <= 0 returns 0.0 (no ZeroDivisionError); out-of-range deltas clamp to [0.0, 100.0].
        self.assertEqual(compute_cpu_percent((850, 1000), (850, 1000)), 0.0)
        self.assertEqual(compute_cpu_percent((850, 1000), (800, 900)), 0.0)
        self.assertEqual(compute_cpu_percent((850, 1000), (800, 1200)), 100.0)  # idle decreased -> clamped 100.0
        self.assertEqual(compute_cpu_percent((850, 1000), (1100, 1100)), 0.0)  # idle grew > total -> clamped 0.0

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            stat_p = base / "stat"
            mem_p = base / "meminfo"
            mem_p.write_text("MemTotal: 10485760 kB\nMemAvailable: 5242880 kB\n", encoding="utf-8")

            # Snapshots: s0 -> s1 (busy 50/200 = 25.0%), s1 -> s2 (busy 150/200 = 75.0%)
            snapshots = [
                "cpu  100 0 50 800 50 0 0 0\n",  # idle=850, total=1000
                "cpu  150 0 50 950 50 0 0 0\n",  # idle=1000 (+150), total=1200 (+200) -> 25.0%
                "cpu  250 0 100 1000 50 0 0 0\n",  # idle=1050 (+50), total=1400 (+200) -> 75.0%
            ]
            stat_p.write_text(snapshots[0], encoding="utf-8")
            sleeps: list[float] = []

            def fake_sleep(dt: float) -> None:
                sleeps.append(dt)
                stat_p.write_text(snapshots[1], encoding="utf-8")

            sampler = CpuSampler(
                stat_path=stat_p,
                cpu_count_fn=lambda: 12,
                first_sample_interval_s=0.1,
                sleep_fn=fake_sleep,
            )
            # First sample uses short interval once and yields immediate percentage + core count.
            pct1, cores1 = sampler.sample()
            self.assertEqual(sleeps, [0.1])
            self.assertEqual((pct1, cores1), (25.0, 12))

            # Second sample via sample_resources is zero-blocking (no additional sleep).
            stat_p.write_text(snapshots[2], encoding="utf-8")
            res = sample_resources(
                vram_fn=lambda: (10.0, 40.0),
                meminfo_path=mem_p,
                disk_path=base,
                cpu_sampler=sampler,
                clock_fn=lambda: 1700000000.0,
            )
            self.assertEqual(sleeps, [0.1])
            self.assertEqual(set(res.keys()), set(RESOURCES_KEYS))
            self.assertEqual(res["cpu_percent"], 75.0)
            self.assertEqual(res["cpu_cores"], 12)

            # Missing /proc/stat degrades gracefully to (None, cores) without raising.
            broken = CpuSampler(stat_path=base / "missing_stat", cpu_count_fn=lambda: 8, sleep_fn=lambda _: None)
            self.assertEqual(broken.sample(), (None, 8))


if __name__ == "__main__":
    unittest.main()
