"""Unit tests for tests/real/generate_jobs.py: the real tests treat the 生成 job list as the page does."""

from __future__ import annotations

import unittest
from typing import Any

from tests.fixtures.fakes import FakeClock
from tests.real.generate_jobs import submit_job, wait_job

BASE = "/api/generate/m1/qwen-image-2.1-uc"
LATE = (504, {"error": {"code": "upstream_timeout", "message": "读取实例任务列表失败：实例 15 秒内未应答（GET /api/jobs）"}})
BROKEN = (502, {"error": {"code": "upstream", "message": "读取实例任务列表失败：实例不可达"}})


def _jobs(*pairs: tuple[str, str]) -> tuple[int, dict[str, Any]]:
    return 200, {"jobs": [{"id": jid, "status": status, "error": None, "media": None} for jid, status in pairs]}


class _Manager:
    """Scripted answers to the 生成 endpoints; each call takes 15 s of the clock, as a late list does."""

    def __init__(self, gets: list[tuple[int, Any]], post: tuple[int, Any] = (200, {"prompt_id": "p-new", "number": 1})) -> None:
        self.gets, self.post = list(gets), post
        self.posts = 0
        self.clock = FakeClock()
        self.logs: list[str] = []

    def call(self, method: str, path: str, body: Any = None) -> tuple[int, Any]:
        assert path == BASE + "/jobs", path
        self.clock.advance(15.0)
        if method == "POST":
            self.posts += 1
            return self.post
        return self.gets.pop(0)

    def kw(self) -> dict[str, Any]:
        return {"timeout_s": 900.0, "poll_s": 2.0, "log": self.logs.append, "clock": self.clock.now, "sleep": self.clock.advance}


class TestGenerateJobs(unittest.TestCase):
    def test_a_job_list_the_instance_answers_late_is_waited_through_and_logged_with_its_silence(self) -> None:
        mgr = _Manager([_jobs(("p1", "in_progress")), LATE, LATE, _jobs(("p1", "completed"))])
        job = wait_job(mgr.call, BASE, "p1", "t2i", **mgr.kw())
        self.assertEqual(job["status"], "completed")
        self.assertEqual(len(mgr.logs), 3)
        self.assertIn("job list not answered in time (读取实例任务列表失败：实例 15 秒内未应答（GET /api/jobs）); the instance has been silent 17s", mgr.logs[0])
        self.assertIn("the instance has been silent 34s", mgr.logs[1])
        self.assertIn("job list answered again after 51s of silence", mgr.logs[2])

    def test_any_other_failed_answer_fails_the_step(self) -> None:
        mgr = _Manager([_jobs(("p1", "in_progress")), BROKEN])
        with self.assertRaises(AssertionError) as failed:
            wait_job(mgr.call, BASE, "p1", "t2i", **mgr.kw())
        self.assertIn("job list: HTTP 502", str(failed.exception))

    def test_a_submit_answered_late_is_looked_for_in_the_job_list_and_never_sent_twice(self) -> None:
        mgr = _Manager([_jobs(("old", "completed")), LATE, _jobs(("old", "completed")), _jobs(("p-late", "pending"), ("old", "completed"))],
                       post=(504, {"error": {"code": "upstream_timeout", "message": "提交到实例失败：实例 15 秒内未应答（POST /prompt）"}}))
        self.assertEqual(submit_job(mgr.call, BASE, {"params": {}}, "edit", **mgr.kw()), "p-late")
        self.assertEqual(mgr.posts, 1)
        self.assertIn("the submit was not answered in time", mgr.logs[0])
        self.assertEqual(mgr.logs[-1], "生成 edit: the submit was queued as p-late")

    def test_a_submit_that_fails_otherwise_is_not_retried(self) -> None:
        mgr = _Manager([_jobs()], post=BROKEN)
        with self.assertRaises(AssertionError) as failed:
            submit_job(mgr.call, BASE, {"params": {}}, "edit", **mgr.kw())
        self.assertIn("HTTP 502", str(failed.exception))
        self.assertEqual(mgr.posts, 1)


if __name__ == "__main__":
    unittest.main()
