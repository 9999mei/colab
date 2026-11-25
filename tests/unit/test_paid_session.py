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
import http.server
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from manager.colab_lib import CcuSnapshot
from manager.contract import MachinePhase, PresetDraft, PresetMachineDraft
from manager.gateway import ThreadingHTTPServer
from tests.real import paid, safe_account_label
from tests.real.paid import MAX_FAILED_READS, PaidSession, RunStopped, Timing, approved_ceiling, deploy_and_wait

FAST = Timing(check_s=0.02, read_timeout_s=0.2, release_allowance_s=0.0, settle_s=0.6, quiet_settle_s=0.05,
              list_interval_s=0.02, children_wait_s=3.0, stale_tolerance_s=60.0)
ACCOUNT = "paid@example.test"


class _Colab:
    """Balances in the order they are read (the last one repeats), the live assignments, and timings."""

    def __init__(self, balances: list[float], *, rate: float = 6.0, assigned: bool = True) -> None:
        self.balances = list(balances)
        self.rate = rate
        self.rates: list[float] = []  # when set: the rates read from the second read on (the last repeats)
        self.count: int | None = None  # when set: the assignments count read from the second read on
        self.assigned = assigned
        self.live: list[Any] = []
        self.reads = 0
        self.read_delay = 0.0  # from the second read on (the first is the run's start)
        self.read_error: Exception | None = None  # from the second read on
        self.list_error: Exception | None = None  # from the second listing on
        self.unassign_works = True
        self.unassigned: list[str] = []
        self.list_times: list[float] = []
        self.late: tuple[float, Any] | None = None  # (from when, assignment): appears then, stays until unassigned
        self.hold: threading.Event | None = None  # reads after the first wait for this (up to 1 s)
        self.reading = threading.Event()  # set when a held read begins

    def ccu_info(self, _cred: Path) -> CcuSnapshot:
        self.reads += 1
        if self.reads > 1:
            if self.hold is not None:
                self.reading.set()
                self.hold.wait(1.0)
            time.sleep(self.read_delay)
            if self.read_error is not None:
                raise self.read_error
        balance = self.balances.pop(0) if len(self.balances) > 1 else self.balances[0]
        rate = 0.0
        if self.reads > 1 and self.assigned:
            rate = (self.rates.pop(0) if len(self.rates) > 1 else self.rates[0]) if self.rates else self.rate
        count = self.count if self.count is not None and self.reads > 1 else (1 if rate else 0)
        return CcuSnapshot(balance, rate, count, ("G4",), ())

    def list_assignments(self, _cred: Path) -> list[Any]:
        self.list_times.append(time.monotonic())
        if self.list_error is not None and len(self.list_times) > 1:
            raise self.list_error
        if self.late is not None and time.monotonic() >= self.late[0]:
            self.live.append(self.late[1])
            self.late = None
        return list(self.live)

    def unassign(self, _cred: Path, endpoint: str) -> None:
        self.unassigned.append(endpoint)
        if self.unassign_works:
            self.live = [a for a in self.live if a.endpoint != endpoint]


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
    def _patched(self, colab: _Colab) -> _Colab:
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
        colab = self._patched(_Colab([100.0], assigned=False))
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
        colab = self._patched(_Colab([100.0], assigned=False))
        app = _App([SimpleNamespace(id="m1", phase=MachinePhase.alloc_failed, session_name=f"cm-paid-{os.getpid()}-timeout")])
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(AssertionError):
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})) as session:
                session.attach(app)
                colab.late = (time.monotonic() + 0.2, _assignment("m-s-orphan"))  # quiet window: 0.05 s
                raise AssertionError("the deployment failed: allocation timed out")
        self.assertEqual(colab.unassigned, ["m-s-orphan"])
        self.assertLess(out.getvalue().index("unassigned m-s-orphan"), out.getvalue().index("PROOF"))

    # ------------------------------------------------------------------ finding 2: stale balance, slow read

    def test_an_assignment_with_a_rate_of_0_is_an_unconfirmed_read(self) -> None:
        colab = self._patched(_Colab([100.0], rate=0.0))  # stale balance, rate stuck at 0
        colab.count = 1
        with self.assertRaises(RunStopped) as stop:
            with self._session():
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 4)
        self.assertIn(f"{MAX_FAILED_READS} unconfirmed balance reads", stop.exception.reason)
        self.assertIn("rate of 0", stop.exception.reason)

    def test_the_pre_check_refuses_an_assignment_with_a_rate_of_0(self) -> None:
        colab = self._patched(_Colab([100.0], rate=0.0))
        colab.count = 1
        with self.assertRaises(RunStopped) as stop:
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})) as session:
                session.require_room(25, "the next steps")
        self.assertEqual(stop.exception.code, 4)
        self.assertIn("rate of 0", stop.exception.reason)

    def test_a_rate_that_drops_does_not_shrink_the_estimate(self) -> None:
        colab = self._patched(_Colab([100.0 - i * 0.0001 for i in range(5000)]))  # the balance barely moves
        colab.rates = [3600.0, 3600.0, 36.0]  # 1 unit/s, then reported 100 times lower
        started = time.monotonic()
        with self.assertRaises(RunStopped) as stop:
            with self._session(ceiling=2.0):
                threading.Event().wait(10)
        self.assertIn("estimate from the balance and the rate", stop.exception.reason)
        self.assertLess(time.monotonic() - started, 6)

    def test_spend_follows_the_rate_when_the_balance_lags(self) -> None:
        self._patched(_Colab([100.0 - i * 0.0001 for i in range(5000)], rate=3600.0))  # 1 unit/s, balance barely moves
        started = time.monotonic()
        with self.assertRaises(RunStopped) as stop:
            with self._session(ceiling=2.0):
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 4)
        self.assertIn("estimate from the balance and the rate", stop.exception.reason)
        self.assertLess(time.monotonic() - started, 6)

    def test_a_stale_balance_within_the_tolerance_does_not_stop_the_run_but_the_rate_still_does(self) -> None:
        self._patched(_Colab([100.0], rate=3600.0))  # the balance never moves; the confirmed rate is 1 unit/s
        out = io.StringIO()
        started = time.monotonic()
        with redirect_stdout(out), self.assertRaises(RunStopped) as stop:
            with self._session(ceiling=2.0):  # stale tolerance 60 s
                threading.Event().wait(10)
        self.assertIn("estimate from the balance and the rate", stop.exception.reason)
        self.assertLess(time.monotonic() - started, 6)  # at the ceiling (about 2 s), long before 60 s
        self.assertIn("balance last moved", out.getvalue())

    def test_a_stale_balance_beyond_the_tolerance_stops_the_run(self) -> None:
        self._patched(_Colab([100.0], rate=6.0))
        with self.assertRaises(RunStopped) as stop:
            with self._session(timing=Timing(**{**FAST.__dict__, "stale_tolerance_s": 0.3})):
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 4)
        self.assertIn("the balance is not updating", stop.exception.reason)

    def test_a_slow_balance_read_is_bounded_and_is_a_failed_check(self) -> None:
        colab = self._patched(_Colab([100.0], assigned=False))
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
        colab = self._patched(_Colab([100.0, 100.0, 99.0, 96.0, 92.0]))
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
        colab = self._patched(_Colab([100.0]))
        with mock.patch("sys.stdout", _DeadStream()), self.assertRaises(RunStopped) as stop:
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})):
                colab.live.append(_assignment("m-s-hup"))
                os.kill(os.getpid(), signal.SIGHUP)
                threading.Event().wait(10)
        self.assertEqual(stop.exception.code, 129)
        self.assertEqual((colab.unassigned, colab.live), (["m-s-hup"], []))

    # ------------------------------------------------------------------ other exit paths

    def test_sigterm_releases_ignores_further_interrupts_and_ends_with_143(self) -> None:
        colab = self._patched(_Colab([100.0]))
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
        colab = self._patched(_Colab([100.0, 0.0]))  # the watchdog's read would pass the ceiling ...
        colab.hold = threading.Event()
        with self._session(timing=Timing(**{**FAST.__dict__, "quiet_settle_s": 0.0})):
            self.assertTrue(colab.reading.wait(5))  # ... the read is in flight when the run finishes
        colab.hold.set()  # ... and its answer comes only after the release is over
        try:
            time.sleep(0.5)  # a stray interrupt from the watchdog would land here
        except KeyboardInterrupt:
            self.fail("a stop decided after the run finished interrupted the caller")

    def test_a_failed_check_releases(self) -> None:
        colab = self._patched(_Colab([100.0]))
        with self.assertRaises(AssertionError):
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})):
                colab.live.append(_assignment("m-s-fail"))
                raise AssertionError("a check failed")
        self.assertEqual((colab.unassigned, colab.live), (["m-s-fail"], []))

    def test_an_account_with_an_assignment_is_refused_untouched(self) -> None:
        colab = self._patched(_Colab([100.0]))
        colab.live.append(_assignment("m-s-other"))
        with self.assertRaises(RunStopped) as stop:
            with self._session():
                self.fail("the run must not start")
        self.assertEqual(stop.exception.code, 5)
        self.assertEqual((colab.unassigned, len(colab.live)), ([], 1))

    def test_an_assignment_that_stays_says_a_vm_may_remain_and_how_to_release_it(self) -> None:
        colab = self._patched(_Colab([100.0]))
        colab.unassign_works = False
        with self.assertRaises(RuntimeError) as failed:
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})):
                colab.live.append(_assignment("m-s-stuck"))
        self.assertIn("A VM MAY STILL BE ASSIGNED", str(failed.exception))
        self.assertIn("未受管理机器", str(failed.exception))

    def test_an_account_that_cannot_be_listed_says_a_vm_may_remain(self) -> None:
        colab = self._patched(_Colab([100.0]))
        colab.list_error = OSError("listing unavailable")
        with self.assertRaises(RuntimeError) as failed:
            with self._session(timing=Timing(**{**FAST.__dict__, "check_s": 60.0})):
                pass
        self.assertIn("A VM MAY STILL BE ASSIGNED", str(failed.exception))
        self.assertIn("could not be listed", str(failed.exception))

    def test_a_step_that_would_pass_the_ceiling_does_not_start(self) -> None:
        self._patched(_Colab([100.0, 99.0], rate=30.0))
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

    def __init__(self, facts_after_s: float, refuse_with: list[dict[str, str]] | None = None) -> None:
        self.base = json.loads((STATES / "unmanaged.json").read_text(encoding="utf-8"))
        self.running = json.loads((STATES / "run.json").read_text(encoding="utf-8"))["machines"][0]
        self.started = time.monotonic()
        self.facts_after_s = facts_after_s
        self.refuse_with = refuse_with
        self.deployed = False
        self.refusals = 0
        self.deploy_at: float | None = None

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
            state["machines"] = [self.running]
        return state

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
                self._send(*manager.deploy())

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return int(httpd.server_address[1])

    def _deploy(self, manager: _Manager, **kw: Any) -> str:
        session = PaidSession("T", Path("cred"), 7.0, account=EMAIL)
        app = SimpleNamespace(presets=SimpleNamespace(create=lambda _draft: "p1"))
        draft = PresetDraft(name="facts", idle_minutes=15, machines=[PresetMachineDraft(account=EMAIL, gpu="G4", models=["qwen-image-2.1-uc"])])
        with redirect_stdout(io.StringIO()):
            return deploy_and_wait(session, app, self._serve(manager), draft, deadline_s=30, **kw)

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


if __name__ == "__main__":
    unittest.main()
