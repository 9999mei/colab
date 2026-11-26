"""The 生成 page's job handling as the real tests drive it (manager/web/generate.js refreshJobs and submit).

A job list the instance did not answer in time (the manager's 504 upstream_timeout) is what the page
tolerates: it keeps its last list and asks again. The tests keep waiting within the job's own time limit
and log each such answer with how long the instance has been silent, so a run records it. A submit the
instance did not answer in time may still be queued: it is looked for in the job list, as the page tells
the user to do, and never sent twice. Any other non-200 answer fails.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Any

Call = Callable[..., tuple[int, Any]]
FINAL = ("completed", "failed", "cancelled")


def timed_out(status: int, doc: Any) -> bool:
    """The manager's answer for an instance that did not answer within its bound."""
    err = doc.get("error") if isinstance(doc, dict) else None
    return status == 504 and isinstance(err, dict) and err.get("code") == "upstream_timeout"


def _answered_lists(
    call: Call, base: str, case: str, *, timeout_s: float, poll_s: float,
    log: Callable[[str], None], clock: Callable[[], float], sleep: Callable[[float], None],
) -> Iterator[list[dict[str, Any]]]:
    """Each job list the instance answered, until timeout_s; a late one is logged and waited through."""
    deadline = clock() + timeout_s
    last_answer, silent_since = clock(), None
    while True:
        status, doc = call("GET", base + "/jobs")
        now = clock()
        if timed_out(status, doc):
            silent_since = last_answer if silent_since is None else silent_since
            log(f"生成 {case}: job list not answered in time ({doc['error']['message']}); "
                f"the instance has been silent {now - silent_since:.0f}s, waiting on within {timeout_s:.0f}s")
        else:
            assert status == 200, f"生成 {case}: job list: HTTP {status} {doc}"
            if silent_since is not None:
                log(f"生成 {case}: job list answered again after {now - silent_since:.0f}s of silence")
            last_answer, silent_since = now, None
            yield doc["jobs"]
        if clock() >= deadline:
            return
        sleep(poll_s)  # polling the job list, as the page does


def submit_job(
    call: Call, base: str, body: dict[str, Any], case: str, *, timeout_s: float, poll_s: float,
    log: Callable[[str], None], clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
) -> str:
    """The prompt id of one submit; never sent twice."""
    polls = dict(timeout_s=timeout_s, poll_s=poll_s, log=log, clock=clock, sleep=sleep)
    before = next(_answered_lists(call, base, case, **polls), None)
    assert before is not None, f"生成 {case}: the job list never answered within {timeout_s:.0f}s before the submit"
    known = {job["id"] for job in before}
    status, sub = call("POST", base + "/jobs", body)
    if status == 200:
        return str(sub["prompt_id"])
    assert timed_out(status, sub), f"生成 {case}: HTTP {status} {sub}"
    log(f"生成 {case}: the submit was not answered in time ({sub['error']['message']}); looking for it in the job list")
    for jobs in _answered_lists(call, base, case, **polls):
        new = [job for job in jobs if job["id"] not in known]
        if new:
            assert len(new) == 1, f"生成 {case}: {len(new)} new jobs after one submit: {new}"
            log(f"生成 {case}: the submit was queued as {new[0]['id']}")
            return str(new[0]["id"])
    raise AssertionError(f"生成 {case}: the submit was not answered in time and no new job appeared within {timeout_s:.0f}s; not sent again")


def wait_job(
    call: Call, base: str, prompt_id: str, case: str, *, timeout_s: float, poll_s: float,
    log: Callable[[str], None], clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """The job once it is final (completed, failed, or cancelled), within timeout_s."""
    for jobs in _answered_lists(call, base, case, timeout_s=timeout_s, poll_s=poll_s, log=log, clock=clock, sleep=sleep):
        job = next((j for j in jobs if j["id"] == prompt_id), None)
        if job is not None and job["status"] in FINAL:
            return job
    raise AssertionError(f"生成 {case}: job {prompt_id} did not finish in {timeout_s:.0f}s")
