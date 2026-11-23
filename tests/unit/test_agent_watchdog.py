"""Unit tests for VM watchdog decide(), idle-minutes single source, status non-regression, and release retry."""

from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path

from agent.protocol import DETERMINISTIC_GRACE_S, UNASSIGN_RETRY_INTERVAL_S
from agent.status import StatusStore
from agent.watchdog import Watchdog, init_idle_minutes_file, read_idle_minutes, release_loop
from tests.fixtures.fakes import FakeClock


class TestAgentWatchdog(unittest.TestCase):
    def test_serving_idle_releases_after_n_minutes_and_resets_when_busy(self) -> None:
        wd = Watchdog(deploy_started_at=1000.0)
        # Idle starts at t=2000
        d1 = wd.decide(
            now=2000.0, idle_minutes=15, deploy_deadline_s=1800,
            phase="ready", all_ready=True, any_busy=False, any_failed=False, deterministic_failure=False,
        )
        self.assertFalse(d1.should_release)
        self.assertEqual(d1.idle_view["kind"], "serving_idle")

        # 14 minutes later -> still not released
        d2 = wd.decide(
            now=2000.0 + 14 * 60, idle_minutes=15, deploy_deadline_s=1800,
            phase="ready", all_ready=True, any_busy=False, any_failed=False, deterministic_failure=False,
        )
        self.assertFalse(d2.should_release)

        # Request arrives -> resets idle timer
        d_busy = wd.decide(
            now=2000.0 + 14.5 * 60, idle_minutes=15, deploy_deadline_s=1800,
            phase="ready", all_ready=True, any_busy=True, any_failed=False, deterministic_failure=False,
        )
        self.assertFalse(d_busy.should_release)
        self.assertIsNone(d_busy.idle_view["kind"])

        # Idle restarts at t=3000 -> releases at t=3900
        wd.decide(
            now=3000.0, idle_minutes=15, deploy_deadline_s=1800,
            phase="ready", all_ready=True, any_busy=False, any_failed=False, deterministic_failure=False,
        )
        d_rel = wd.decide(
            now=3000.0 + 15 * 60, idle_minutes=15, deploy_deadline_s=1800,
            phase="ready", all_ready=True, any_busy=False, any_failed=False, deterministic_failure=False,
        )
        self.assertTrue(d_rel.should_release)
        self.assertEqual(d_rel.reason, "idle")

    def test_not_serving_ignores_deploy_period_until_deadline_or_failure(self) -> None:
        # Part A: long install/download before deadline (deploy_deadline_s=1800, idle_minutes=15)
        wd = Watchdog(deploy_started_at=1000.0)
        # 25 minutes into deploy (1500s < 1800s deadline, > 15*60=900s!) -> MUST NOT trigger!
        d_prep = wd.decide(
            now=2500.0, idle_minutes=15, deploy_deadline_s=1800,
            phase="preparing", all_ready=False, any_busy=False, any_failed=False, deterministic_failure=False,
        )
        self.assertFalse(d_prep.should_release)
        self.assertIsNone(d_prep.idle_view["kind"])
        self.assertIsNone(d_prep.idle_view["idle_seconds"])

        # Deadline hits at t=2800 -> timer starts from deadline (2800), NOT 1000!
        d_dl = wd.decide(
            now=2800.0, idle_minutes=15, deploy_deadline_s=1800,
            phase="preparing", all_ready=False, any_busy=False, any_failed=False, deterministic_failure=False,
        )
        self.assertFalse(d_dl.should_release)
        self.assertEqual(d_dl.idle_view["kind"], "not_serving")
        self.assertEqual(d_dl.idle_view["since"], 2800.0)

        # 15 min after deadline (t=3700) -> releases!
        d_rel = wd.decide(
            now=2800.0 + 900.0, idle_minutes=15, deploy_deadline_s=1800,
            phase="preparing", all_ready=False, any_busy=False, any_failed=False, deterministic_failure=False,
        )
        self.assertTrue(d_rel.should_release)
        self.assertEqual(d_rel.reason, "not_serving")

        # Part B: instance failure before deadline starts not_serving immediately at failure time.
        wd2 = Watchdog(deploy_started_at=1000.0)
        d_fail = wd2.decide(
            now=1200.0, idle_minutes=15, deploy_deadline_s=1800,
            phase="failed", all_ready=False, any_busy=False, any_failed=True, deterministic_failure=False,
        )
        self.assertFalse(d_fail.should_release)
        self.assertEqual(d_fail.idle_view["since"], 1200.0)
        d_fail_rel = wd2.decide(
            now=1200.0 + 900.0, idle_minutes=15, deploy_deadline_s=1800,
            phase="failed", all_ready=False, any_busy=False, any_failed=True, deterministic_failure=False,
        )
        self.assertTrue(d_fail_rel.should_release)

    def test_idle_zero_disables_all_self_release_including_failures(self) -> None:
        wd = Watchdog(deploy_started_at=1000.0)
        for kwargs in (
            dict(phase="ready", all_ready=True, any_busy=False, any_failed=False, deterministic_failure=False),
            dict(phase="failed", all_ready=False, any_busy=False, any_failed=True, deterministic_failure=False),
            dict(phase="failed", all_ready=False, any_busy=False, any_failed=True, deterministic_failure=True),
        ):
            d = wd.decide(now=100_000.0, idle_minutes=0, deploy_deadline_s=1800, **kwargs)
            self.assertFalse(d.should_release)
            self.assertEqual(d.idle_view["minutes"], 0)

    def test_deterministic_failure_waits_30s_then_releases(self) -> None:
        wd = Watchdog(deploy_started_at=1000.0)
        d0 = wd.decide(
            now=1010.0, idle_minutes=30, deploy_deadline_s=1800,
            phase="failed", all_ready=False, any_busy=False, any_failed=False, deterministic_failure=True,
        )
        self.assertFalse(d0.should_release)

        d_mid = wd.decide(
            now=1010.0 + DETERMINISTIC_GRACE_S - 1.0, idle_minutes=30, deploy_deadline_s=1800,
            phase="failed", all_ready=False, any_busy=False, any_failed=False, deterministic_failure=True,
        )
        self.assertFalse(d_mid.should_release)

        d_go = wd.decide(
            now=1010.0 + DETERMINISTIC_GRACE_S, idle_minutes=30, deploy_deadline_s=1800,
            phase="failed", all_ready=False, any_busy=False, any_failed=False, deterministic_failure=True,
        )
        self.assertTrue(d_go.should_release)
        self.assertEqual(d_go.reason, "deterministic_failure")

    def test_release_loop_retries_every_60s_until_success(self) -> None:
        attempts = 0
        errors: list[str] = []
        sleeps: list[float] = []

        def flaky_unassign() -> None:
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise RuntimeError(f"fail #{attempts}")

        release_loop(
            flaky_unassign,
            on_error=lambda exc: errors.append(str(exc)),
            sleep_fn=lambda dt: sleeps.append(dt),
        )
        self.assertEqual(attempts, 3)
        self.assertEqual(len(errors), 2)
        self.assertEqual(sleeps, [UNASSIGN_RETRY_INTERVAL_S, UNASSIGN_RETRY_INTERVAL_S])

    def test_idle_minutes_file_authoritative_and_status_monotonic(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            idle_path = Path(td) / "idle-minutes"
            # Initialized from plan when missing.
            self.assertEqual(init_idle_minutes_file(idle_path, 30), 30)
            # Manager updates the file at runtime -> re-init preserves file value.
            idle_path.write_text("60\n", encoding="utf-8")
            self.assertEqual(init_idle_minutes_file(idle_path, 30), 60)
            self.assertEqual(read_idle_minutes(idle_path, 30), 60)

            # Concurrent StatusStore writes must not corrupt JSON or regress releasing -> preparing.
            clock = FakeClock(start=5000.0)
            store = StatusStore(
                Path(td) / "status.json",
                deployment_id="dep1",
                steps=[],
                instances=[],
                idle_minutes=60,
                clock_fn=clock.now,
            )
            store.update(lambda st: st.__setitem__("phase", "releasing"))

            def worker() -> None:
                for _ in range(30):
                    store.heartbeat(idle={"minutes": 60, "idle_seconds": 1.0, "kind": None, "since": None})

            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            # Attempt backward phase write while heartbeats run concurrently.
            store.update(lambda st: st.__setitem__("phase", "preparing"))
            for t in threads:
                t.join()

            snap = store.snapshot()
            self.assertEqual(snap["phase"], "releasing")
            self.assertGreaterEqual(snap["updated_at"], 5000.0)


if __name__ == "__main__":
    unittest.main()
