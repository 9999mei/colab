"""Unit tests for agent/health.py (when a running instance is failed), its probe, and process-exit wording."""

from __future__ import annotations

import unittest
import urllib.error
from typing import Any

from agent.engines import probe_http_health
from agent.health import UNRESPONSIVE_LIMIT_S, InstanceHealth
from agent.proc_exit import describe_exit

T0 = 1000.0
MISS = "TimeoutError: timed out"


class _Probe:
    """A scripted health probe that records how often it was called."""

    def __init__(self, *results: str | None) -> None:
        self._results = list(results)
        self.calls = 0

    def __call__(self) -> str | None:
        self.calls += 1
        return self._results.pop(0)


class TestInstanceHealth(unittest.TestCase):
    def test_a_missed_probe_while_the_process_runs_is_logged_and_tolerated(self) -> None:
        health = InstanceHealth("qwen-image-2.1-uc", answered_at=T0)
        miss = health.observe(now=T0 + 15, exit_code=None, probe=_Probe(MISS))
        self.assertIsNone(miss.failed)
        self.assertFalse(miss.answered)
        self.assertIn("健康检查未响应（第 1 次，已约 15 秒，进程未退出", miss.note or "")
        self.assertIn(MISS, miss.note or "")
        back = health.observe(now=T0 + 30, exit_code=None, probe=_Probe(None))
        self.assertTrue(back.answered)
        self.assertIsNone(back.failed)
        self.assertIn("健康检查恢复（此前连续 1 次未响应", back.note or "")
        quiet = health.observe(now=T0 + 45, exit_code=None, probe=_Probe(None))
        self.assertEqual((quiet.answered, quiet.failed, quiet.note), (True, None, None))

    def test_silence_through_the_limit_fails_the_instance_as_stuck_and_it_stays_failed(self) -> None:
        health = InstanceHealth("qwen-image-2.1-uc", answered_at=T0)
        t = T0
        while t + 15 < T0 + UNRESPONSIVE_LIMIT_S:
            t += 15
            self.assertIsNone(health.observe(now=t, exit_code=None, probe=_Probe(MISS)).failed)
        stuck = health.observe(now=T0 + UNRESPONSIVE_LIMIT_S, exit_code=None, probe=_Probe(MISS))
        self.assertIn(f"健康检查连续 {UNRESPONSIVE_LIMIT_S:.0f} 秒未响应", stuck.failed or "")
        self.assertIn("判定卡死", stuck.failed or "")
        self.assertIn(MISS, stuck.failed or "")
        late = _Probe(None)
        after = health.observe(now=T0 + UNRESPONSIVE_LIMIT_S + 15, exit_code=None, probe=late)
        self.assertEqual(after.failed, stuck.failed)
        self.assertEqual(late.calls, 0)

    def test_an_ended_process_fails_the_instance_at_once_with_its_signal_unprobed(self) -> None:
        for code, expected in ((-9, "SIGKILL（9）"), (1, "退出码 1")):
            with self.subTest(code=code):
                probe = _Probe(None)
                verdict = InstanceHealth("e", answered_at=T0).observe(now=T0 + 15, exit_code=code, probe=probe)
                self.assertIn("实例 e 的进程已退出", verdict.failed or "")
                self.assertIn(expected, verdict.failed or "")
                self.assertEqual(probe.calls, 0)


class TestDescribeExit(unittest.TestCase):
    def test_an_exit_code_and_a_signal_are_told_apart(self) -> None:
        self.assertEqual(describe_exit(0), "退出码 0")
        self.assertEqual(describe_exit(-15), "被信号 SIGTERM（15）终止")
        self.assertIn("内存不足", describe_exit(-9))
        self.assertEqual(describe_exit(-200), "被信号 200 终止")


class _Resp:
    def __init__(self, status: int) -> None:
        self.status = status

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None


class TestProbeHttpHealth(unittest.TestCase):
    def test_the_probe_reports_what_it_saw(self) -> None:
        def raising(exc: Exception):
            def _open(_url: str, timeout: float) -> Any:
                raise exc

            return _open

        url = "http://127.0.0.1:8001/system_stats"
        self.assertIsNone(probe_http_health(lambda _u, timeout: _Resp(200), url))
        self.assertEqual(probe_http_health(lambda _u, timeout: _Resp(204), url), "HTTP 204")
        self.assertEqual(probe_http_health(raising(TimeoutError("timed out")), url), MISS)
        refused = probe_http_health(raising(urllib.error.URLError(ConnectionRefusedError(111, "refused"))), url)
        self.assertTrue((refused or "").startswith("URLError: "))


if __name__ == "__main__":
    unittest.main()
