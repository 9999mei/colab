"""The paid real runs' safety (tests/real/paid.py), proven at zero units with Colab replaced by a stand-in:

- every exit path releases (normal end, failed check, SIGTERM, SIGHUP, the budget stop), even when the
  output stream is dead (a closed terminal); interrupts during the release are ignored;
- the release stops the run's machines through the manager, waits until its `colab new` has ended, and
  keeps the account empty for a settle window, so an assignment the server completes after its client was
  stopped is caught before the proof;
- the budget stop uses the larger of the balance's fall and rate x time since assignment; a read that
  fails or is slower than its bound is a failed read (tight limit); a balance that does not fall under a
  confirmed rate is tolerated for a while, then stops the run as "not updating";
- an account that already has an assignment is refused; a run that cannot empty the account says that a
  VM may still be assigned and how to release it by hand;
- the deployment is requested only once the manager's page shows the account facts its check needs, and
  a refusal is reported in full, readable, and without the account's address.

The one path no code can cover: an abrupt kill (SIGKILL, power loss) during allocation or upload, before
the VM's agent runs. Then run ./qwen.sh and release the VM under 账号 -> 未受管理机器, or end it in
Colab's session list.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import http.server
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from agent.plan import parse_plan
from agent.resources import VRAM_REPORT_TOLERANCE, check_preflight
from manager import placement
from manager.contract import MachinePhase, PresetDraft, PresetMachineDraft
from manager.gateway import ThreadingHTTPServer
from tests.real import PROJECT_ROOT, build_real_app, paid, safe_account_label
from tests.fixtures.catalog import own_names
from tests.fixtures.fakes import FakeColabAccount
from tests.real import test_real_video_gpu as video_checks
from tests.real.paid import MAX_FAILED_READS, PaidSession, RunStopped, Timing, approved_ceiling, choose_gpu, deploy_and_wait

FAST = Timing(check_s=0.02, read_timeout_s=0.2, release_allowance_s=0.0, settle_s=0.6, quiet_settle_s=0.05,
              list_interval_s=0.02, children_wait_s=3.0, stale_tolerance_s=60.0)
ACCOUNT = "paid@example.test"


def _assignment(endpoint: str) -> Any:
    return SimpleNamespace(endpoint=endpoint, accelerator="G4")


class _App:
    """The manager's DeployManager as the session uses it: records and the product stop path."""

    def __init__(self, records: list[Any], on_stop: Any = None) -> None:
        self.deploy = self
        self.records = records
        self.on_stop = on_stop
        self.stopped: list[tuple[str, float]] = []

    def list_records(self) -> list[Any]:
        return list(self.records)

    def stop_machine(self, mid: str, *, reason: str, async_run: bool) -> None:
        self.stopped.append((mid, time.monotonic()))
        next(r for r in self.records if r.id == mid).phase = MachinePhase.ended
        if self.on_stop is not None:
            self.on_stop()


class _DeadStream(io.TextIOBase):
    """stdout after the terminal closed: every write fails."""

    def write(self, _text: str) -> int:
        raise BrokenPipeError(32, "Broken pipe")


class TestPaidSession(unittest.TestCase):
    def _patched(self, colab: FakeColabAccount) -> FakeColabAccount:
        patcher = mock.patch.object(paid, "colab_lib", colab)
        patcher.start()
        self.addCleanup(patcher.stop)
        return colab

    def _session(self, ceiling: float = 7.0, timing: Timing = FAST) -> PaidSession:
        return PaidSession("T", Path("cred"), ceiling, account=ACCOUNT, timing=timing)

    # ------------------------------------------------------------------ finding 1: late assignment

    def test_an_assignment_completed_after_the_stop_is_released_before_the_proof(self) -> None:
        name = f"cm-paid-{os.getpid()}-alloc"
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "new", "-s", name])
        self.addCleanup(child.kill)
        colab = self._patched(FakeColabAccount([100.0], assigned=False))
        gone: list[float] = []

        def product_cancel() -> None:
            # The manager's cancel ends `colab new` a moment later; the server completes the assign after that.
            def end() -> None:
                child.kill()
                child.wait()
                gone.append(time.monotonic())
                colab.late = (time.monotonic() + 0.2, _assignment("m-s-late"))
            threading.Timer(0.3, end).start()

        app = _App([SimpleNamespace(id="m1", phase=MachinePhase.allocating, session_name=name)], on_stop=product_cancel)
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(AssertionError):
            with self._session() as session:
                session.attach(app)
                raise AssertionError("a check failed while the GPU request was in flight")
        stopped_at = app.stopped[0][1]
        self.assertEqual([m for m, _ in app.stopped], ["m1"])
        self.assertTrue(gone, "the allocation process was never ended")
        self.assertGreaterEqual(min(t for t in colab.list_times if t > stopped_at), gone[0], "listed while `colab new` still ran")
        self.assertEqual(colab.unassigned, ["m-s-late"])
        text = out.getvalue()
        self.assertLess(text.index("unassigned m-s-late"), text.index("PROOF"))

    def test_an_allocation_that_failed_on_its_own_still_gets_the_long_window(self) -> None:
        """`colab new` timed out by itself (the record is alloc_failed, nothing is allocating at the exit),
        and the server completes the assignment after the short window would have ended."""
        colab = self._patched(FakeColabAccount([100.0], assigned=False))
        app = _App([SimpleNamespace(id="m1", phase=MachinePhase.alloc_failed, session_name=f"cm-paid-{os.getpid()}-timeout")])
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(AssertionError):
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})) as session:
                session.attach(app)
                colab.late = (time.monotonic() + 0.2, _assignment("m-s-orphan"))  # quiet window: 0.05 s
                raise AssertionError("the deployment failed: allocation timed out")
        self.assertEqual(colab.unassigned, ["m-s-orphan"])
        self.assertLess(out.getvalue().index("unassigned m-s-orphan"), out.getvalue().index("PROOF"))

    def test_an_allocation_the_run_started_itself_is_waited_for_and_gets_the_long_window(self) -> None:
        """No manager attached (tests/real/test_real_switch_cpu.py): the run names its session before `colab new`."""
        name = f"cm-paid-{os.getpid()}-own"
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "new", "-s", name],
                                 start_new_session=True)  # as manager.allocation starts `colab new`
        self.addCleanup(child.kill)
        colab = self._patched(FakeColabAccount([100.0], assigned=False))
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(AssertionError):
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})) as session:
                session.started_allocation(name)
                colab.late = (time.monotonic() + 0.2, _assignment("m-s-own"))  # the quiet window is 0.05 s
                raise AssertionError("a check failed while its own `colab new` ran")
        self.assertIsNotNone(child.poll(), "its `colab new` was not waited for and ended")
        self.assertEqual(colab.unassigned, ["m-s-own"])
        text = out.getvalue()
        self.assertLess(text.index("unassigned m-s-own"), text.index("PROOF"))
        self.assertIn(f"for {FAST.settle_s:g} s", text)

    def test_a_stop_during_the_wait_between_allocation_attempts_ends_in_the_proof(self) -> None:
        """No `colab new` runs while the manager waits to retry; its stop cancels the wait, and the long
        window and the proof follow."""
        colab = self._patched(FakeColabAccount([100.0], assigned=False))
        app = _App([SimpleNamespace(id="m1", phase=MachinePhase.allocating, session_name=f"cm-paid-{os.getpid()}-waiting")])
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(KeyboardInterrupt):
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})) as session:
                session.attach(app)
                raise KeyboardInterrupt  # Ctrl-C while the manager waits 180 s before its next attempt
        self.assertEqual([m for m, _ in app.stopped], ["m1"])
        self.assertIn(f"for {FAST.settle_s:g} s", out.getvalue())
        self.assertEqual(colab.unassigned, [])

    # ------------------------------------------------------------------ finding 2: stale balance, slow read

    def test_an_assignment_with_a_rate_of_0_is_an_unconfirmed_read(self) -> None:
        colab = self._patched(FakeColabAccount([100.0], rate=0.0))  # stale balance, rate stuck at 0
        colab.count = 1
        with self.assertRaises(RunStopped) as stop:
            with self._session():
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 4)
        self.assertIn(f"{MAX_FAILED_READS} unconfirmed balance reads", stop.exception.reason)
        self.assertIn("rate of 0", stop.exception.reason)

    def test_the_pre_check_refuses_an_assignment_with_a_rate_of_0(self) -> None:
        colab = self._patched(FakeColabAccount([100.0], rate=0.0))
        colab.count = 1
        with self.assertRaises(RunStopped) as stop:
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})) as session:
                session.require_room(25, "the next steps")
        self.assertEqual(stop.exception.code, 4)
        self.assertIn("rate of 0", stop.exception.reason)

    def test_a_rate_that_drops_does_not_shrink_the_estimate(self) -> None:
        colab = self._patched(FakeColabAccount([100.0 - i * 0.0001 for i in range(5000)]))  # the balance barely moves
        colab.rates = [3600.0, 3600.0, 36.0]  # 1 unit/s, then reported 100 times lower
        started = time.monotonic()
        with self.assertRaises(RunStopped) as stop:
            with self._session(ceiling=2.0):
                threading.Event().wait(10)
        self.assertIn("estimate from the balance and the rate", stop.exception.reason)
        self.assertLess(time.monotonic() - started, 6)

    def test_spend_follows_the_rate_when_the_balance_lags(self) -> None:
        self._patched(FakeColabAccount([100.0 - i * 0.0001 for i in range(5000)], rate=3600.0))  # 1 unit/s, balance barely moves
        started = time.monotonic()
        with self.assertRaises(RunStopped) as stop:
            with self._session(ceiling=2.0):
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 4)
        self.assertIn("estimate from the balance and the rate", stop.exception.reason)
        self.assertLess(time.monotonic() - started, 6)

    def test_a_stale_balance_within_the_tolerance_does_not_stop_the_run_but_the_rate_still_does(self) -> None:
        self._patched(FakeColabAccount([100.0], rate=3600.0))  # the balance never moves; the confirmed rate is 1 unit/s
        out = io.StringIO()
        started = time.monotonic()
        with redirect_stdout(out), self.assertRaises(RunStopped) as stop:
            with self._session(ceiling=2.0):  # stale tolerance 60 s
                threading.Event().wait(10)
        self.assertIn("estimate from the balance and the rate", stop.exception.reason)
        self.assertLess(time.monotonic() - started, 6)  # at the ceiling (about 2 s), long before 60 s
        self.assertIn("balance last moved", out.getvalue())

    def test_a_stale_balance_beyond_the_tolerance_stops_the_run(self) -> None:
        self._patched(FakeColabAccount([100.0], rate=6.0))
        with self.assertRaises(RunStopped) as stop:
            with self._session(timing=Timing(**{**FAST.__dict__, "stale_tolerance_s": 0.3})):
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 4)
        self.assertIn("the balance is not updating", stop.exception.reason)

    def test_a_slow_balance_read_is_bounded_and_is_a_failed_check(self) -> None:
        colab = self._patched(FakeColabAccount([100.0], assigned=False))
        colab.read_delay = 3.0  # far beyond read_timeout_s
        started = time.monotonic()
        with self.assertRaises(RunStopped) as stop:
            with self._session():
                threading.Event().wait(10)
        self.assertIn(f"{MAX_FAILED_READS} unconfirmed balance reads", stop.exception.reason)
        # MAX_FAILED_READS x (check_s + read_timeout_s) = 10 x 0.22 s, not 10 x 3 s, and not the 60 s
        # tolerance of a stale balance
        self.assertLess(time.monotonic() - started, 6)

    def test_the_ceiling_stops_the_run_and_unassigns_at_once(self) -> None:
        colab = self._patched(FakeColabAccount([100.0, 100.0, 99.0, 96.0, 92.0]))
        started = time.monotonic()
        with self.assertRaises(RunStopped) as stop:
            with self._session():
                colab.live.append(_assignment("m-s-run"))
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 4)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual((colab.unassigned[:1], colab.live), (["m-s-run"], []))

    # ------------------------------------------------------------------ finding 3: dead output stream

    def test_a_closed_terminal_cannot_stop_the_release(self) -> None:
        colab = self._patched(FakeColabAccount([100.0]))
        with mock.patch("sys.stdout", _DeadStream()), self.assertRaises(RunStopped) as stop:
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})):
                colab.live.append(_assignment("m-s-hup"))
                os.kill(os.getpid(), signal.SIGHUP)
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 129)
        self.assertEqual((colab.unassigned, colab.live), (["m-s-hup"], []))

    # ------------------------------------------------------------------ other exit paths

    def test_sigterm_releases_ignores_further_interrupts_and_ends_with_143(self) -> None:
        colab = self._patched(FakeColabAccount([100.0]))
        before = signal.getsignal(signal.SIGTERM)

        def interrupted_again() -> None:  # a second Ctrl-C and SIGTERM while the release runs
            os.kill(os.getpid(), signal.SIGINT)
            os.kill(os.getpid(), signal.SIGTERM)

        app = _App([SimpleNamespace(id="m1", phase=MachinePhase.running, session_name="cm-paid-running")], on_stop=interrupted_again)
        with self.assertRaises(RunStopped) as stop:
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})) as session:
                session.attach(app)
                colab.live.append(_assignment("m-s-term"))
                os.kill(os.getpid(), signal.SIGTERM)
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 143)
        self.assertEqual((colab.unassigned, colab.live), (["m-s-term"], []))
        self.assertIs(signal.getsignal(signal.SIGTERM), before)

    def test_a_late_watchdog_stop_cannot_change_a_passed_run(self) -> None:
        colab = self._patched(FakeColabAccount([100.0, 0.0]))  # the watchdog's read would pass the ceiling ...
        colab.hold = threading.Event()
        with self._session(timing=Timing(**{**FAST.__dict__, "quiet_settle_s": 0.0})):
            self.assertTrue(colab.reading.wait(5))  # ... the read is in flight when the run finishes
        colab.hold.set()  # ... and its answer comes only after the release is over
        try:
            time.sleep(0.5)  # a stray interrupt from the watchdog would land here
        except KeyboardInterrupt:
            self.fail("a stop decided after the run finished interrupted the caller")

    def test_a_failed_check_releases(self) -> None:
        colab = self._patched(FakeColabAccount([100.0]))
        with self.assertRaises(AssertionError):
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})):
                colab.live.append(_assignment("m-s-fail"))
                raise AssertionError("a check failed")
        self.assertEqual((colab.unassigned, colab.live), (["m-s-fail"], []))

    def test_an_account_with_an_assignment_is_refused_untouched(self) -> None:
        colab = self._patched(FakeColabAccount([100.0]))
        colab.live.append(_assignment("m-s-other"))
        with self.assertRaises(RunStopped) as stop:
            with self._session():
                self.fail("the run must not start")
        self.assertEqual(stop.exception.code, 5)
        self.assertEqual((colab.unassigned, len(colab.live)), ([], 1))

    def test_an_assignment_that_stays_says_a_vm_may_remain_and_how_to_release_it(self) -> None:
        colab = self._patched(FakeColabAccount([100.0]))
        colab.unassign_works = False
        with self.assertRaises(RuntimeError) as failed:
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})):
                colab.live.append(_assignment("m-s-stuck"))
        self.assertIn("A VM MAY STILL BE ASSIGNED", str(failed.exception))
        self.assertIn("未受管理机器", str(failed.exception))

    def test_an_account_that_cannot_be_listed_says_a_vm_may_remain(self) -> None:
        colab = self._patched(FakeColabAccount([100.0]))
        colab.list_error = OSError("listing unavailable")
        with self.assertRaises(RuntimeError) as failed:
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})):
                pass
        self.assertIn("A VM MAY STILL BE ASSIGNED", str(failed.exception))
        self.assertIn("could not be listed", str(failed.exception))

    def test_a_step_that_would_pass_the_ceiling_does_not_start(self) -> None:
        self._patched(FakeColabAccount([100.0, 99.0], rate=30.0))
        with self.assertRaises(RunStopped) as stop:
            with self._session(ceiling=13.0, timing=Timing(**{**FAST.__dict__, "check_s": 60.0})) as session:
                session.require_room(25, "the next steps")  # 1 spent + 30/h for 25 min > 13
        self.assertEqual(stop.exception.code, 4)

    def test_the_approved_ceiling_can_be_lowered_never_raised(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PAID_TEST_UNITS", None)
            self.assertEqual(approved_ceiling("PAID_TEST_UNITS", 13.0), 13.0)
            os.environ["PAID_TEST_UNITS"] = "5"
            self.assertEqual(approved_ceiling("PAID_TEST_UNITS", 13.0), 5.0)
            for raw in ("13.5", "0"):
                os.environ["PAID_TEST_UNITS"] = raw
                with self.assertRaises(ValueError):
                    approved_ceiling("PAID_TEST_UNITS", 13.0)



STATES = Path(__file__).resolve().parents[1] / "fixtures" / "states"
EMAIL = "someone.name@example.test"


class _Manager:
    """The manager's page API as deploy_and_wait uses it: its state shows the preset refused for unfetched
    account facts until `facts_after_s` after start, and a deploy request before that is refused (409)."""

    def __init__(self, facts_after_s: float, refuse_with: list[dict[str, str]] | None = None,
                 allocation: list[tuple[float, int, bool]] | None = None, deploying_s: float = 0.0,
                 alloc_failure: str | None = None, ends_as: dict[str, Any] | None = None, release_s: float = 0.0) -> None:
        self.base = json.loads((STATES / "unmanaged.json").read_text(encoding="utf-8"))
        self.running = json.loads((STATES / "run.json").read_text(encoding="utf-8"))["machines"][0]
        self.started = time.monotonic()
        self.facts_after_s = facts_after_s
        self.refuse_with = refuse_with
        # The manager's allocation after the deploy request: (seconds, attempt, wait reason) in order; an
        # attempt in flight (None) shows no retry time, a waiting one shows when the manager retries and why.
        self.allocation = allocation or []
        self.deploying_s = deploying_s  # after the allocation: deploying this long, then running
        self.alloc_failure = alloc_failure  # after the allocation: alloc_failed with this message instead
        self.ends_as = ends_as  # after deploying: these machine fields instead of running
        self.release_s = release_s  # after a stop: releasing this long, then ended
        self.deployed = False
        self.refusals = 0
        self.deploy_at: float | None = None
        self.stops: list[float] = []

    def facts_in(self) -> bool:
        return time.monotonic() - self.started >= self.facts_after_s

    def unfetched(self) -> list[dict[str, str]]:
        return [
            {"code": "balance_unknown", "message": f"机器 1 账号 {EMAIL} 尚未获取余额"},
            {"code": "account_facts_unknown", "message": f"机器 1 账号 {EMAIL} 尚未取得成功的会话列表"},
        ]

    def state(self) -> dict[str, Any]:
        state = copy.deepcopy(self.base)
        if not self.facts_in():
            preset = state["presets"][0]
            preset["fit"]["ok"], preset["fit"]["reasons"] = False, self.unfetched()
            preset["deploy"] = {"allowed": False, "reason": self.unfetched()[0]["message"], "starts": []}
        if self.deployed:
            state["machines"] = [self.machine()]
        return state

    def machine(self) -> dict[str, Any]:
        machine = copy.deepcopy(self.running)
        if self.stops:
            machine["phase"] = "ended" if time.monotonic() - self.stops[0] >= self.release_s else "releasing"
            return machine
        elapsed = time.monotonic() - (self.deploy_at or 0.0)
        for seconds, attempt, wait_reason in self.allocation:
            if elapsed < seconds:
                machine["phase"] = "allocating"
                machine["allocating"] = {"attempt": attempt, "next_retry_at": time.time() + 180 if wait_reason else None,
                                         "deadline_at": time.time() + 7200, "wait_reason": wait_reason}
                return machine
            elapsed -= seconds
        if self.alloc_failure is not None:
            machine["phase"], machine["failure"] = "alloc_failed", {"message": self.alloc_failure, "kind": "deploy",
                                                                    "kept_billing": False}
        elif elapsed < self.deploying_s:
            machine["phase"] = "deploying"
        elif self.ends_as is not None:
            machine.update(self.ends_as)
        return machine

    def stop(self) -> tuple[int, dict[str, Any]]:
        self.stops.append(time.monotonic())
        return 202, {}

    def deploy(self) -> tuple[int, dict[str, Any]]:
        reasons = self.refuse_with if self.refuse_with is not None else (None if self.facts_in() else self.unfetched())
        if reasons:
            self.refusals += 1
            message = "部署前检查未通过：" + "；".join(r["message"] for r in reasons)
            return 409, {"error": {"code": "deploy_refused", "message": message, "details": {"ok": False, "reasons": reasons}}}
        self.deployed, self.deploy_at = True, time.monotonic()
        return 202, {"machine_ids": [self.running["id"]]}


class TestDeployAndWait(unittest.TestCase):
    def _serve(self, manager: _Manager) -> int:
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args: Any) -> None:
                return

            def _send(self, status: int, doc: Any) -> None:
                raw = json.dumps(doc, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:
                if self.path == "/api/state":
                    self._send(200, manager.state())
                else:  # the machine's log
                    self._send(200, {"lines": [], "next": 0})

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self._send(*(manager.stop() if self.path.endswith("/stop") else manager.deploy()))

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return int(httpd.server_address[1])

    def _deploy(self, manager: _Manager, **kw: Any) -> str:
        return self._deploy_logged(manager, **kw)[0]

    def _deploy_logged(self, manager: _Manager, plan_deadline_s: float = 30.0, **kw: Any) -> tuple[str, str]:
        session = PaidSession("T", Path("cred"), 7.0, account=EMAIL)
        app = SimpleNamespace(presets=SimpleNamespace(create=lambda _draft: "p1"),
                              deploy=SimpleNamespace(get_record=lambda _mid: SimpleNamespace(plan={"deploy_deadline_s": plan_deadline_s})))
        draft = PresetDraft(name="facts", idle_minutes=15, machines=[PresetMachineDraft(account=EMAIL, gpu="G4", models=["qwen-image-2.1-uc"])])
        out = io.StringIO()
        with redirect_stdout(out):
            mid = deploy_and_wait(session, app, self._serve(manager), draft, **kw)
        return mid, out.getvalue()

    def test_the_deploy_waits_for_the_account_facts_the_check_needs(self) -> None:
        manager = _Manager(facts_after_s=1.5)  # the monitor's first fetches land 1.5 s after start
        self.assertEqual(self._deploy(manager), "p1-m1")
        self.assertEqual(manager.refusals, 0)
        self.assertGreaterEqual(manager.deploy_at - manager.started, 1.5)

    def test_facts_that_never_arrive_fail_naming_them_without_the_address(self) -> None:
        with self.assertRaises(AssertionError) as failed:
            self._deploy(_Manager(facts_after_s=float("inf")), facts_wait_s=1.5)
        text = str(failed.exception)
        self.assertIn("never fetched the balance, the session list", text)
        self.assertIn(safe_account_label(EMAIL), text)
        self.assertNotIn(EMAIL, text)

    def test_out_of_stock_twice_then_assigned_waits_through_the_managers_retries(self) -> None:
        manager = _Manager(facts_after_s=0.0, allocation=[(0.3, 1, None), (0.4, 1, "no_capacity"), (0.3, 2, None), (0.4, 2, "no_capacity"), (0.3, 3, None)])
        mid, log = self._deploy_logged(manager, poll_s=0.05)
        self.assertEqual((mid, manager.stops), ("p1-m1", []))
        for line in ("allocation attempt 1: started", "allocation attempt 1: out of stock", "the manager tries again in",
                     "allocation attempt 2: out of stock", "allocation attempt 3: started", "allocation attempt 3: assigned"):
            self.assertIn(line, log)

    def test_out_of_stock_on_every_allowed_attempt_stops_the_run(self) -> None:
        script = [step for n in range(1, paid.MAX_ALLOC_ATTEMPTS + 1) for step in ((0.2, n, None), (0.3 if n < paid.MAX_ALLOC_ATTEMPTS else 30.0, n, "no_capacity"))]
        manager = _Manager(facts_after_s=0.0, allocation=script)
        with redirect_stdout(io.StringIO()), self.assertRaises(RunStopped) as stop:
            self._deploy(manager, poll_s=0.05)
        self.assertEqual(stop.exception.code, 3)
        self.assertIn(f"not assigned in {paid.MAX_ALLOC_ATTEMPTS} of the manager's attempts", stop.exception.reason)
        self.assertIn(f"({paid.MAX_ALLOC_ATTEMPTS} out of stock;", stop.exception.reason)
        self.assertEqual(len(manager.stops), 1)
        last_wait_began = manager.deploy_at + sum(seconds for seconds, _n, _oos in script[:-1])
        self.assertGreaterEqual(manager.stops[0], last_wait_began)  # only once the last allowed attempt failed

    def test_a_wait_after_a_network_error_is_not_called_out_of_stock(self) -> None:
        manager = _Manager(facts_after_s=0.0, allocation=[(0.3, 1, None), (0.4, 1, "network"), (0.3, 2, None), (0.4, 2, "server_error"),
                                                          (0.3, 3, None), (0.4, 3, "no_capacity"), (0.3, 4, None)])
        mid, log = self._deploy_logged(manager, poll_s=0.05)
        self.assertEqual(mid, "p1-m1")
        for line in ("allocation attempt 1: network error", "allocation attempt 2: server error (502/504)",
                     "allocation attempt 3: out of stock", "allocation attempt 4: assigned"):
            self.assertIn(line, log)
        self.assertNotIn("allocation attempt 1: out of stock", log)

    def test_the_stop_after_the_allowed_attempts_says_what_each_ended_in(self) -> None:
        reasons = ["network", "no_capacity", "server_error"]
        script = [step for n in range(1, 4) for step in ((0.2, n, None), (0.3 if n < 3 else 30.0, n, reasons[n - 1]))]
        manager = _Manager(facts_after_s=0.0, allocation=script)
        with redirect_stdout(io.StringIO()), self.assertRaises(RunStopped) as stop:
            self._deploy(manager, max_alloc_attempts=3, poll_s=0.05)
        self.assertIn("not assigned in 3 of the manager's attempts", stop.exception.reason)
        self.assertIn("(1 out of stock, 1 network error, 1 server error (502/504);", stop.exception.reason)

    def test_the_deadline_counts_from_assignment_with_the_plans_own_deadline(self) -> None:
        # 1.2 s of allocation, 0.3 s of deploying: within the plan's 0.2 s + 0.3 s from assignment, though
        # not from the deploy request
        manager = _Manager(facts_after_s=0.0, allocation=[(0.4, 1, None), (0.4, 1, "no_capacity"), (0.4, 2, None)], deploying_s=0.3)
        mid, log = self._deploy_logged(manager, plan_deadline_s=0.2, boot_allowance_s=0.3, poll_s=0.05)
        self.assertEqual(mid, "p1-m1")
        self.assertIn("the plan allows 0s", log)

    def test_deploying_past_the_plans_deadline_fails(self) -> None:
        manager = _Manager(facts_after_s=0.0, allocation=[(0.2, 1, None)], deploying_s=30.0)
        with self.assertRaises(AssertionError) as failed:
            self._deploy(manager, plan_deadline_s=0.2, boot_allowance_s=0.3, poll_s=0.05)
        self.assertIn("not running by the plan's deadline", str(failed.exception))

    def test_the_managers_whole_window_ending_is_out_of_stock(self) -> None:
        window_end = "2 小时内未申请到 G4（共 3 次申请：3 次没货（503））"
        manager = _Manager(facts_after_s=0.0, allocation=[(0.3, 1, None), (0.4, 1, "no_capacity"), (0.3, 2, None), (0.4, 2, "no_capacity"), (0.3, 3, None)],
                           alloc_failure=window_end)
        with redirect_stdout(io.StringIO()), self.assertRaises(RunStopped) as stop:  # a 181 s window ends after 1 s
            self._deploy(manager, max_alloc_attempts=None, alloc_window_s=paid.RETRY_INTERVAL_S + 1.0, poll_s=0.05)
        self.assertEqual(stop.exception.code, 3)
        self.assertIn("through the manager's whole allocation window", stop.exception.reason)
        self.assertEqual(manager.stops, [])  # nothing to stop: the manager ended the allocation itself

    def test_an_allocation_that_fails_before_the_window_ends_is_a_failure(self) -> None:
        manager = _Manager(facts_after_s=0.0, allocation=[(0.2, 1, None)], alloc_failure="412 会话数达上限或临时限流")
        with self.assertRaises(AssertionError) as failed:
            self._deploy(manager, max_alloc_attempts=None, poll_s=0.05)
        self.assertIn("412", str(failed.exception))

    def test_a_deployment_whose_release_failed_ends_the_wait_with_both_reasons(self) -> None:
        # A launch that never ran is released at once; that release failing is the end, not more deploying.
        ends = {"phase": "release_failed", "failure": {"message": "远端 agent 3 次启动均未运行", "deterministic": True,
                                                       "kind": "deploy", "kept_billing": False},
                "release_error": "会话 m-s-1 仍在服务器列表中，未确认释放"}
        manager = _Manager(facts_after_s=0.0, allocation=[(0.1, 1, None)], deploying_s=0.2, ends_as=ends)
        t0 = time.monotonic()
        with redirect_stdout(io.StringIO()), self.assertRaises(AssertionError) as failed:
            self._deploy(manager, plan_deadline_s=3.0, boot_allowance_s=3.0, poll_s=0.05)
        self.assertLess(time.monotonic() - t0, 3.0)  # at once, not at the plan's deadline plus the boot allowance
        text = str(failed.exception)
        self.assertIn("ended in release_failed", text)
        self.assertIn("failure: 远端 agent 3 次启动均未运行", text)
        self.assertIn("release error: 会话 m-s-1 仍在服务器列表中，未确认释放", text)

    def test_the_stop_and_the_account_share_one_deadline_taken_at_the_stop(self) -> None:
        # The machine ends 0.4 s after the stop; the account still lists it until `gone_s` after the stop.
        session = PaidSession("T", Path("cred"), 7.0, account=EMAIL)
        for gone_s, passes in ((0.5, True), (0.9, False)):
            with self.subTest(gone_s=gone_s):
                manager = _Manager(facts_after_s=0.0, release_s=0.4)
                manager.deployed = True
                port = self._serve(manager)
                stop_at = time.monotonic()
                listed = lambda _cred: ["assignment"] if time.monotonic() - stop_at < gone_s else []  # noqa: E731
                with redirect_stdout(io.StringIO()), mock.patch.object(paid.colab_lib, "list_assignments", listed):
                    deadline = stop_at + 0.6  # one deadline for both, as the run takes it at the stop
                    video_checks._stop_through_manager(session, port, manager.running["id"], deadline, poll_s=0.05)
                    if passes:
                        paid.no_assignment_left(session, deadline, poll_s=0.05)
                    else:
                        with self.assertRaises(AssertionError) as late:
                            paid.no_assignment_left(session, deadline, poll_s=0.05)
                        self.assertIn("at the deadline", str(late.exception))

    def test_a_refusal_is_reported_in_full_readably_and_without_the_address(self) -> None:
        reasons = [
            {"code": "balance_low", "message": f"机器 1 账号 {EMAIL} 余额 9.5 不高于阈值 10，部署后可能很快被自动释放，请先充值或调低阈值"},
            {"code": "account_limit", "message": f"机器 1 账号 {EMAIL} 已有 2 台未结束的机器，达到单账号并发上限 2 台，先停止一台再部署"},
        ]
        with self.assertRaises(AssertionError) as failed:
            self._deploy(_Manager(facts_after_s=0.0, refuse_with=reasons))
        text = str(failed.exception)
        for reason in reasons:
            self.assertIn(reason["message"].replace(EMAIL, safe_account_label(EMAIL)), text)
        self.assertNotIn(EMAIL, text)
        self.assertNotIn("\\x", text)



class TestGpuChoice(unittest.TestCase):
    MODEL = "qwen-image-2.1-uc"  # catalog VRAM 20 GB: fits the L4 (22 GB), not the T4 (15 GB)

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.run_dir = Path(self._td.name) / "run"
        self.run_dir.mkdir()
        self.repo_digest = hashlib.sha256((PROJECT_ROOT / "models.json").read_bytes()).hexdigest()
        self.addCleanup(lambda: self.assertEqual(hashlib.sha256((PROJECT_ROOT / "models.json").read_bytes()).hexdigest(), self.repo_digest))

    def _choose(self, gpu: str | None) -> Any:
        with mock.patch.dict(os.environ, {} if gpu is None else {"PAID_TEST_GPU": gpu}):
            if gpu is None:
                os.environ.pop("PAID_TEST_GPU", None)
            return choose_gpu("PAID_TEST_GPU", [self.MODEL], self.run_dir)

    def test_the_default_g4_uses_the_repository_catalog(self) -> None:
        choice = self._choose(None)
        self.assertEqual((choice.gpu, choice.run_vram_gib, choice.catalog_path), ("G4", None, PROJECT_ROOT / "models.json"))
        self.assertEqual(choice.catalog_vram_gib, {self.MODEL: 20.0})
        self.assertEqual(list(self.run_dir.iterdir()), [])

    def test_on_an_l4_the_image_run_uses_the_product_catalog_as_it_is(self) -> None:
        choice = self._choose("L4")
        self.assertEqual((choice.gpu, choice.run_vram_gib, choice.catalog_path), ("L4", None, PROJECT_ROOT / "models.json"))
        self.assertEqual(choice.notice(), f"GPU L4; the catalog's VRAM figures ({self.MODEL} 20 GB) fit its 22 GB")
        self.assertNotIn("RUN-ONLY", choice.notice())
        self.assertEqual(list(self.run_dir.iterdir()), [])

    def test_a_run_can_name_its_own_default_gpu(self) -> None:
        # The language-model run's default is the L4; its catalog entry (18 GB) fits the L4's 22 GB as it is.
        with mock.patch.dict(os.environ):
            os.environ.pop("PAID_TEST_GPU", None)
            choice = choose_gpu("PAID_TEST_GPU", ["qwen3-8b-fp8"], self.run_dir, default="L4")
        self.assertEqual((choice.gpu, choice.run_vram_gib, choice.catalog_path), ("L4", None, PROJECT_ROOT / "models.json"))
        self.assertEqual(choice.notice(), "GPU L4; the catalog's VRAM figures (qwen3-8b-fp8 18 GB) fit its 22 GB")
        self.assertEqual(list(self.run_dir.iterdir()), [])

    def test_an_unknown_gpu_is_refused_before_anything_is_written(self) -> None:
        with self.assertRaises(ValueError) as refused:
            self._choose("X100")
        self.assertIn("A100", str(refused.exception))
        self.assertEqual(list(self.run_dir.iterdir()), [])

    def test_on_a_smaller_gpu_the_manager_the_plan_and_the_agent_all_see_the_run_only_figure(self) -> None:
        choice = self._choose("T4")
        fit = 15 * VRAM_REPORT_TOLERANCE  # 13.8: the least VRAM the agent's own preflight accepts for a T4
        self.assertAlmostEqual(choice.run_vram_gib[self.MODEL], fit)
        self.assertEqual(choice.catalog_path.parent, self.run_dir)
        self.assertIn("RUN-ONLY VRAM FIGURES", choice.notice())
        self.assertIn("possible and valid outcome", choice.notice())

        app, _srv = build_real_app(paid.run_config(self.run_dir, choice), offline=True)  # as the paid tests build it
        catalog = app.catalog_store.last_good
        self.assertAlmostEqual(catalog.models[self.MODEL].vram_gib, fit)  # what the manager loads
        plan = placement.instance_plan(machine_id="m", deployment_id="d", gpu=catalog.gpus["T4"],
                                       entries=[catalog.models[self.MODEL]], served=own_names(catalog),
                                       engines=catalog.engines, idle_minutes=15)
        self.assertAlmostEqual(plan["instances"][0]["entry"]["vram_gib"], fit)  # what the plan sends
        self.assertIsNone(check_preflight(parse_plan(plan), disk_free_gib=1000.0, vram_total_gib=fit))  # the agent

        with self.assertRaises(ValueError):  # the repository figure is refused by the same placement, as before
            placement.vram_shares([dataclasses.replace(catalog.models[self.MODEL], vram_gib=20.0)], 15.0)

    def test_both_models_on_one_g4_get_run_only_figures_the_manager_the_plan_and_the_agent_accept(self) -> None:
        pair = ["qwen-image-2.1-uc", "minimax-h3"]  # 20 + 80 GB in the catalog; the G4 has 96
        with mock.patch.dict(os.environ, {"PAID_TEST_GPU": "G4"}):
            choice = choose_gpu("PAID_TEST_GPU", pair, self.run_dir)
        budget = 96 * VRAM_REPORT_TOLERANCE  # 88.32: the least VRAM the agent's preflight accepts for a G4
        self.assertEqual(choice.run_vram_gib, {"qwen-image-2.1-uc": 17.6, "minimax-h3": 70.6})  # in proportion
        self.assertLessEqual(sum(choice.run_vram_gib.values()), budget)
        app, _srv = build_real_app(paid.run_config(self.run_dir, choice), offline=True)
        catalog = app.catalog_store.last_good
        entries = placement.order_entries([catalog.models[m] for m in pair])
        plan = placement.instance_plan(machine_id="m", deployment_id="d", gpu=catalog.gpus["G4"], entries=entries,
                                       served=own_names(catalog), engines=catalog.engines, idle_minutes=15)
        self.assertEqual([i["entry"]["vram_gib"] for i in plan["instances"]], [17.6, 70.6])
        self.assertIsNone(check_preflight(parse_plan(plan), disk_free_gib=1000.0, vram_total_gib=budget))
        self.assertEqual(plan["deploy_deadline_s"], 90 * 60)  # the larger of the two models' deploy deadlines

    def test_the_combined_runs_catalog_carries_its_deadline_and_launch_argument_into_the_plan(self) -> None:
        from tests.real import test_real_combined_gpu as combined

        with mock.patch.dict(os.environ, {"PAID_TEST_GPU": "G4"}):
            choice = choose_gpu("PAID_TEST_GPU", combined.MODELS, self.run_dir, combined.RUN_ONLY)
        for said in ("RUN-ONLY VRAM FIGURES", "RUN-ONLY DEPLOY DEADLINE: 150 min", "RUN-ONLY LAUNCH ARGUMENT --disable-smart-memory"):
            self.assertIn(said, choice.notice())
        app, _srv = build_real_app(paid.run_config(self.run_dir, choice), offline=True)  # as the combined run builds it
        self.assertFalse(app.catalog_store.has_error)  # the validator accepts the run-only catalog
        catalog = app.catalog_store.last_good
        entries = placement.order_entries([catalog.models[m] for m in combined.MODELS])
        plan = placement.instance_plan(machine_id="m", deployment_id="d", gpu=catalog.gpus["G4"], entries=entries,
                                       served=own_names(catalog), engines=catalog.engines, idle_minutes=15)
        self.assertEqual(plan["deploy_deadline_s"], 150 * 60)  # what deploy_and_wait and the agent go by
        for inst in parse_plan(plan).instances:  # what the agent appends to ComfyUI's command
            self.assertIn("--disable-smart-memory", inst.entry["engine_args"]["comfyui"]["extra_args"])

    def test_running_out_of_gpu_memory_is_named_with_the_instance_text(self) -> None:
        choice = self._choose("A100")
        text = "node 21 (KSampler) failed: CUDA out of memory. Tried to allocate 2.00 GiB"
        self.assertEqual(choice.failure(RuntimeError(text)), f"OUT OF GPU MEMORY on the A100: {text}")
        self.assertEqual(choice.failure(RuntimeError("a check failed")), "a check failed")


if __name__ == "__main__":
    unittest.main()
