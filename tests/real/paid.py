"""What every paid real run shares (RT-b image, RT-c video; NOT run by scripts/gate.py).

  approved_ceiling   the units the user approved; an environment variable may lower it, never raise it
  PaidSession        the ceiling watchdog, release on every exit path, and the proof that nothing is left
  start_manager      the manager started the way production starts it (manager/__main__.py)
  deploy_and_wait    one deployment and no retry: stops at the first failure with what failed first
  switch_and_wait    更换模型 of a running machine through the page's API, until it runs the new set

Release (PaidSession.__exit__) runs on a normal end, a failed check, Ctrl-C, SIGTERM and SIGHUP (turned
into exceptions; after the first one every further interrupt is ignored until the release is done), and
when the watchdog stops the run. In order: stop every machine of this run through the product's own stop
path (for a machine still allocating, its cancel path ends `colab new`); wait until no `colab new` of this
run remains (a run that allocates without a manager names its session first: started_allocation); then list
the account and unassign whatever is there until it has stayed empty for a settle window, which catches an
assignment the server completes after its client was stopped. Only then is the proof printed. Reporting is best-effort (`say`): a closed terminal cannot stop the release.

The one path that cannot release: an abrupt kill of the run (SIGKILL, power loss) while a machine is
allocating or being uploaded to, before its agent runs. The VM then has no idle release and stays billed
until Colab reclaims it: run ./qwen.sh and release it under 账号 -> 未受管理机器, or end it in Colab's
session list. Killed after the agent runs, the VM releases itself 15 minutes after its deployment ends.
"""

from __future__ import annotations

import dataclasses
import http.client
import json
import math
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from agent.resources import VRAM_REPORT_TOLERANCE
from manager import colab_lib, placement, procs
from manager.allocation import MAX_ALLOC_WINDOW_S, RETRY_INTERVAL_S
from manager.catalog import load_catalog
from manager.colab_lib import CcuSnapshot
from manager.config import Config
from manager.contract import (
    TERMINAL_PHASES, AllocationWaitReason, FitReasonCode, FitView, InspectionView, MachinePhase, PresetDraft, StateView,
)
from manager.server import ManagerServer
from manager.ssh_link import MasterMissing
from tests.real import PROJECT_ROOT, build_real_app, format_ccu, make_isolated_config, run_only_catalog, safe_account_label, say

IDLE_MINUTES = 15  # the presets' idle release (applies once a deployment has ended; see the docstring)
MAX_FAILED_READS = 10  # balance reads in a row that fail or are slower than read_timeout_s
MAX_ALLOC_ATTEMPTS = 12  # the manager's allocation attempts that may all come back out of stock (see Timing)
MAX_LIST_FAILURES = 6  # the account cannot be listed this many times in a row at the end: give up, say so
MAX_UNASSIGN_ATTEMPTS = 5  # one assignment is still listed after this many unassigns: give up, say so
T = TypeVar("T")
# The account facts the pre-deploy check needs and the manager's monitor fetches right after start (balance
# at its first tick then every 30 s, the session list at its first tick then every 60 s): until both are
# in, the page shows the preset as not deployable for these reasons and a deploy request is refused.
UNFETCHED_FACTS = {FitReasonCode.balance_unknown.value: "the balance", FitReasonCode.account_facts_unknown.value: "the session list"}
FACTS_WAIT_S = 150.0  # the first tick plus one retry of the slower (60 s) fetch, and the reads themselves
# From assignment to the agent's own deadline clock: SSH master, bundle upload, agent start. The deployment
# itself is bounded by the machine's plan (deploy_deadline_s: the largest of its models' deploy deadlines,
# manager/placement.py), which the VM agent enforces on the whole sequential deployment.
BOOT_ALLOWANCE_S = 15 * 60
_ADDRESS = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def mask_account(text: str, email: str) -> str:
    """No address in a log: the account as its masked label, any other address as <address>."""
    return _ADDRESS.sub("<address>", text.replace(email, safe_account_label(email)))


def error_text(raw: bytes) -> str:
    """A manager error body as readable text: its message and every reason in full."""
    text = raw.decode("utf-8", errors="replace")
    try:
        error = json.loads(text)["error"]
    except (ValueError, KeyError, TypeError):
        return text
    reasons = (error.get("details") or {}).get("reasons") if isinstance(error.get("details"), dict) else None
    parts = [f"{error.get('code')}: {error.get('message')}"]
    parts += [f"{r.get('code')}: {r.get('message')}" if isinstance(r, dict) else str(r) for r in reasons or []]
    return " | ".join(parts)


@dataclass(frozen=True)
class Timing:
    """Seconds. The stop rule is: estimate + rate x margin_s >= ceiling, where rate is the highest rate
    reported since this run's assignment appeared and estimate is the larger of the balance's fall and
    that rate x the time since the assignment appeared (so a balance that Colab updates late or in coarse
    steps does not hide spend, and a reported rate that drops does not shrink the estimate).

    margin_s covers the worst case from the moment the ceiling is truly reached to the end of billing:
      at most one check interval until the next decision          check_s          30
      plus that check's read, bounded (it is abandoned after)     read_timeout_s   20
      plus the release: product stop, unassign, billing lag        release_allowance_s 180
      = 230 s at the last known rate.
    An unconfirmed read leaves the rate unknown: unreadable, slower than read_timeout_s, or showing this
    run's assignment with a rate of 0. The time term keeps growing at the highest rate seen, and after
    MAX_FAILED_READS of them in a row (worst 10 x (30 + 20) = 500 s) the run stops. Worst case, a rate
    that is never confirmed: billed for at most 500 s of unconfirmed reads + 180 s of release = 680 s
    (about 1.7 units at an assumed 9 units an hour) with no rate to count against the ceiling. A rate
    above zero is trusted as reported; one under-reported but above zero is not detectable here.
    A balance that has not fallen while a read confirms the rate above zero is different: the spend is
    still bounded by the time term at that confirmed rate, so the stop rule above holds unchanged (the
    230 s margin still covers decision to release). Colab may post the balance in coarse steps; this is
    tolerated for stale_tolerance_s (900 s) from the first check that saw it, then the run stops saying
    the balance is not updating. Every budget line shows when the balance last moved.

    Allocation (deploy_and_wait): an out-of-stock answer on the first assignment POSTs is often transient,
    so the run lets the manager's own retry run as a user's deployment would: after each out-of-stock
    attempt it waits RETRY_INTERVAL_S (180 s) and tries again (so it does after a network error or a 502 / 504,
    each logged as what it was). The run stops once MAX_ALLOC_ATTEMPTS (12) attempts all ended in such a wait,
    saying how many were out of stock and how many were not. One attempt is one `colab new` with the
    CLI's own retry: up to four POSTs under one notebook ID, each held by the server about 30 s before a
    503, with the CLI's 10, 20 and 40 s pauses between them = about 3.2 minutes. So 11 waits x 180 s =
    33 minutes plus twelve attempts x about 3.2 minutes = about 72 minutes, at no cost (nothing is
    assigned while out of stock); a deploy_and_wait call with max_alloc_attempts=None waits instead for
    the manager's own two-hour allocation window (manager.allocation.MAX_ALLOC_WINDOW_S). Twelve, because
    capacity was measured to flicker: single POSTs for one L4, seconds apart, came back assigned twice and
    out of stock four times, and four of the manager's attempts in a row had all missed. A stop in that
    time goes through the same exit path: during a wait the manager's stop cancels it; during an attempt
    it ends `colab new`; either way the settle window and the proof follow.
    """

    check_s: float = 30.0
    read_timeout_s: float = 20.0
    release_allowance_s: float = 180.0
    settle_s: float = 300.0  # empty this long once this run started a deployment: a late assignment shows up
    quiet_settle_s: float = 30.0  # empty this long when this run started no deployment
    list_interval_s: float = 10.0
    children_wait_s: float = 30.0  # the product's cancel ends `colab new` within about 5 s
    stale_tolerance_s: float = 900.0  # a balance not falling under a confirmed rate, tolerated this long

    @property
    def margin_s(self) -> float:
        return self.check_s + self.read_timeout_s + self.release_allowance_s


class UnconfirmedRate(Exception):
    """A balance reading that shows this run's assignment with a rate of 0."""


class RunStopped(Exception):
    """The run stopped before its end for a reason that is not a defect of the code under test."""

    def __init__(self, reason: str, code: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


def approved_ceiling(env_var: str, approved: float) -> float:
    raw = os.environ.get(env_var)
    value = approved if raw is None else float(raw)
    if not 0 < value <= approved:
        raise ValueError(f"{env_var}={raw} must be above 0 and at most the approved {approved:g} units")
    return value


@dataclass(frozen=True)
class RunOnlyChange:
    """One change a run makes to its own copy of the catalog, and how its notice states it."""

    notice: str
    apply: Callable[[dict[str, Any]], None]


def _entries(doc: dict[str, Any], model_ids: Sequence[str]) -> list[dict[str, Any]]:
    return [entry for entry in doc["models"] if entry["id"] in model_ids]


def summed_deploy_deadline(model_ids: Sequence[str]) -> RunOnlyChange:
    """Each model's deploy deadline set to the sum of theirs: the plan takes the largest of its models'
    deadlines (manager/placement.py) and the VM agent applies it to the whole sequential deployment."""
    catalog = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT)
    each = {m: catalog.models[m].deploy_deadline_minutes or placement.DEFAULT_DEPLOY_DEADLINE_S / 60 for m in model_ids}
    total = sum(each.values())

    def apply(doc: dict[str, Any]) -> None:
        for entry in _entries(doc, model_ids):
            entry["deploy_deadline_minutes"] = total

    given = ", ".join(f"{m} {v:g} min" for m, v in each.items())
    return RunOnlyChange(f"DEPLOY DEADLINE: {total:g} min for the deployment of both (the catalog gives {given}; "
                         f"the plan would take the largest, {max(each.values()):g} min, for the whole deployment)", apply)


def launch_argument(model_ids: Sequence[str], flag: str, why: str) -> RunOnlyChange:
    """A ComfyUI launch argument added to these models' extra_args (passed through the plan to the agent)."""

    def apply(doc: dict[str, Any]) -> None:
        for entry in _entries(doc, model_ids):
            entry["engine_args"].setdefault("extra_args", []).append(flag)

    return RunOnlyChange(f"LAUNCH ARGUMENT {flag} for {', '.join(model_ids)}: {why}", apply)


@dataclass(frozen=True)
class GpuChoice:
    """The GPU a paid run deploys on, and the catalog it uses. When the models' catalog VRAM figures add up to
    more than the GPU's, or the run makes other run-only changes, the run uses a run-only catalog (inside its
    own directory). Its VRAM figures are lowered in proportion so that together they come to the GPU's VRAM x
    VRAM_REPORT_TOLERANCE: the manager's placement and the plan it sends read that catalog, and the VM agent's
    preflight requires the measured VRAM to be at least the GPU's figure x that same tolerance before
    comparing it with the plan's total model figure, so all three accept it."""

    gpu: str
    gpu_vram_gib: float
    catalog_vram_gib: dict[str, float]  # each model's figure in the repository catalog
    run_vram_gib: dict[str, float] | None  # the run-only figures, or None when the catalog's figures fit
    catalog_path: Path
    changes: tuple[str, ...] = ()  # the notices of the run's other run-only changes

    def notice(self) -> str:
        catalog = ", ".join(f"{m} {v:g} GB" for m, v in self.catalog_vram_gib.items())
        if self.run_vram_gib is None and not self.changes:
            return f"GPU {self.gpu}; the catalog's VRAM figures ({catalog}) fit its {self.gpu_vram_gib:g} GB"
        parts = []
        if self.run_vram_gib is not None:
            run = ", ".join(f"{m} {v:g} GB" for m, v in self.run_vram_gib.items())
            parts.append(f"RUN-ONLY VRAM FIGURES: the catalog says {catalog}, the {self.gpu} has {self.gpu_vram_gib:g} GB; this run uses {run}")
        parts += [f"RUN-ONLY {change}" for change in self.changes]
        return (
            "; ".join(parts) + f" (all from {self.catalog_path.name}; the repository's models.json is unchanged). "
            "Running out of GPU memory is a possible and valid outcome."
        )

    def failure(self, exc: BaseException) -> str:
        """What failed first; a generation that ran out of GPU memory is named as such, with the instance's text."""
        text = str(exc)
        if any(mark in text.lower() for mark in OUT_OF_MEMORY_MARKS):
            return f"OUT OF GPU MEMORY on the {self.gpu}: {text}"
        return text


OUT_OF_MEMORY_MARKS = ("out of memory", "outofmemoryerror", "allocation on device")


def choose_gpu(
    env_var: str, model_ids: Sequence[str], run_dir: Path, changes: Sequence[RunOnlyChange] = (), *, default: str = "G4"
) -> GpuChoice:
    """The GPU named by `env_var` (else the run's `default`) for these models, refused before anything starts
    unless the catalog has it; `changes` are further run-only changes, stated in the notice."""
    gpu = os.environ.get(env_var, default)
    catalog = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT)
    if gpu not in catalog.gpus:
        raise ValueError(f"{env_var}={gpu!r} is not a GPU of the catalog: {', '.join(sorted(catalog.gpus))}")
    need = {m: catalog.models[m].vram_gib for m in model_ids}
    have = catalog.gpus[gpu].vram_gib
    fit = None
    if sum(need.values()) > have:
        budget = have * VRAM_REPORT_TOLERANCE
        fit = {m: math.floor(budget * v / sum(need.values()) * 10) / 10 for m, v in need.items()}
    if fit is None and not changes:
        return GpuChoice(gpu, have, need, None, PROJECT_ROOT / "models.json")

    def edit(doc: dict[str, Any]) -> None:
        for entry in _entries(doc, list(fit or {})):
            entry["vram_gib"] = fit[entry["id"]]
        for change in changes:
            change.apply(doc)

    path = run_only_catalog(run_dir, edit, name=f"models.{gpu.lower()}-run-only.json")
    return GpuChoice(gpu, have, need, fit, path, tuple(change.notice for change in changes))


def run_config(run_dir: Path, gpu: GpuChoice) -> Config:
    """The run's isolated manager configuration, reading the catalog the GPU choice settled on."""
    return dataclasses.replace(make_isolated_config(run_dir), catalog_path=gpu.catalog_path)


def fresh_run_dir(name: str) -> Path:
    """.pp/tmp/<name>, emptied: outputs (images, video, screenshots) stay there after the run for review."""
    run_dir = PROJECT_ROOT / ".pp" / "tmp" / name
    shutil.rmtree(run_dir, ignore_errors=True)
    run_dir.mkdir(parents=True)
    return run_dir


def _bounded(timeout: float, fn: Callable[..., T], *args: Any) -> T:
    """fn(*args), abandoned after `timeout` seconds (TimeoutError); its thread is left to finish alone."""
    box: dict[str, Any] = {}

    def run() -> None:
        try:
            box["value"] = fn(*args)
        except BaseException as exc:  # noqa: BLE001 - handed to the caller
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        raise TimeoutError(f"{getattr(fn, '__name__', fn)} took more than {timeout:g}s")
    if "error" in box:
        raise box["error"]
    return box["value"]


def allocation_children(session_names: list[str]) -> list[tuple[int, str]]:
    """Live `colab new` processes of these sessions, by command line (the manager's own token rule)."""
    if not session_names:
        return []
    out = subprocess.run(["ps", "-A", "-ww", "-o", "pid=,command="], capture_output=True, text=True, timeout=15, check=True).stdout
    found = []
    for line in out.splitlines():
        pid, _, command = line.strip().partition(" ")
        for name in session_names:
            if pid.isdigit() and int(pid) != os.getpid() and " new " in f" {command} " and name in command:
                found.append((int(pid), name))
    return found


class PaidSession:
    def __init__(self, label: str, cred_path: Path, ceiling: float, *, account: str, timing: Timing = Timing()) -> None:
        self.label = label
        self.cred = cred_path
        self.ceiling = ceiling
        self.account = account
        self.timing = timing
        self.app: Any = None
        self.pre: CcuSnapshot | None = None
        self.stop_reason: str | None = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._handlers: dict[int, Any] = {}
        # what the watchdog knows (under _lock)
        self._balance_spent = 0.0
        self._last_balance = 0.0
        self._balance_moved_at = 0.0
        self._rate = 0.0  # the highest rate reported since this run's assignment appeared
        self._assigned_at: float | None = None
        self._last_quiet = 0.0
        self._own_allocations: list[str] = []  # sessions this run allocates itself, without a manager

    def log(self, message: str) -> None:
        say(self.mask(f"[{self.label}] {message}"))

    def mask(self, text: str) -> str:
        return mask_account(text, self.account)

    def attach(self, app: Any) -> None:
        """The manager this run deploys with; on exit its machines are stopped through its own stop path."""
        self.app = app

    def started_allocation(self, session_name: str) -> None:
        """Before an allocation this run starts itself (manager.allocation with no manager attached): on exit its
        `colab new` is waited for (killed when it does not end) and the long settle window applies, as for a
        manager's deployment, so an assignment the server completes late is released before the proof."""
        self._own_allocations.append(session_name)

    # ------------------------------------------------------------------ start

    def __enter__(self) -> PaidSession:
        live = colab_lib.list_assignments(self.cred)
        if live:
            raise RunStopped(
                f"the account already has {len(live)} assignment(s) ({', '.join(a.endpoint for a in live)}); "
                "a run could not tell its own apart, so nothing was started: release them first",
                5,
            )
        self.pre = colab_lib.ccu_info(self.cred)
        self._last_balance = self.pre.balance
        self._last_quiet = self._balance_moved_at = time.monotonic()
        self.log(f"before: {format_ccu(self.pre)}; ceiling {self.ceiling:g} units")
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            self._handlers[sig] = signal.signal(sig, self._on_signal)
        self._thread = threading.Thread(target=self._watch, daemon=True, name=f"{self.label}-budget")
        self._thread.start()
        return self

    def _on_signal(self, signum: int, _frame: Any) -> None:
        self._ignore_signals()  # the first interrupt starts the exit path; any further one is ignored
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise RunStopped(f"terminated by {signal.Signals(signum).name}", 128 + signum)

    @staticmethod
    def _ignore_signals() -> None:
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, signal.SIG_IGN)

    # ------------------------------------------------------------------ budget

    def _observe(self, snap: CcuSnapshot, now: float) -> bool:
        """Take one balance reading; True when it is stale (billing, but the balance did not fall). A reading
        that shows this run's assignment with a rate of 0 raises UnconfirmedRate (it confirms nothing)."""
        assert self.pre is not None
        with self._lock:
            self._rate = max(self._rate, snap.rate_hourly)
            if self._assigned_at is None and (snap.assignments_count > 0 or snap.rate_hourly > 0):
                self._assigned_at = self._last_quiet  # billing may have begun right after the last quiet check
            if self._assigned_at is None:
                self._last_quiet = now
            fell = snap.balance < self._last_balance
            if fell:
                self._balance_moved_at = now
            stale = snap.rate_hourly > 0 and not fell
            self._last_balance = min(self._last_balance, snap.balance)
            self._balance_spent = max(self._balance_spent, self.pre.balance - snap.balance)
            if snap.assignments_count > 0 and snap.rate_hourly <= 0:
                raise UnconfirmedRate(f"{snap.assignments_count} assignment(s) but a rate of 0")
            return stale

    def _estimate(self, now: float) -> tuple[float, float]:
        """(units spent: the larger of the balance's fall and the highest rate x the time since assignment,
        the highest rate)."""
        with self._lock:
            by_time = self._rate * (now - self._assigned_at) / 3600 if self._assigned_at is not None else 0.0
            return max(self._balance_spent, by_time), self._rate

    def rate_now(self) -> float | None:
        """The account's hourly rate as Colab reports it now (None when it cannot be read)."""
        try:
            return _bounded(self.timing.read_timeout_s, colab_lib.ccu_info, self.cred).rate_hourly
        except Exception:  # noqa: BLE001 - informational
            return None

    def require_room(self, minutes: float, what: str) -> None:
        """Stop before a step whose expected length at the current rate would pass the ceiling."""
        try:
            self._observe(_bounded(self.timing.read_timeout_s, colab_lib.ccu_info, self.cred), time.monotonic())
        except Exception as exc:  # noqa: BLE001 - without a confirmed reading the step is not started
            raise RunStopped(f"budget: the balance and rate could not be confirmed before {what} ({exc})", 4) from None
        spent, rate = self._estimate(time.monotonic())
        need = spent + rate * (minutes * 60 + self.timing.release_allowance_s) / 3600
        self.log(f"budget before {what}: spent {spent:.2f}, rate {rate:.2f}/h, {minutes:g} min more -> {need:.2f} of {self.ceiling:g}")
        if need >= self.ceiling:
            raise RunStopped(f"budget: {what} ({minutes:g} min at {rate:.2f}/h) would pass the ceiling ({need:.2f} >= {self.ceiling:g})", 4)

    def _watch(self) -> None:
        failed_reads = 0
        stale_since: float | None = None  # first check that saw the balance not falling under a confirmed rate
        while not self._stop.wait(self.timing.check_s):
            now = time.monotonic()
            problem = ""
            try:
                stale = self._observe(_bounded(self.timing.read_timeout_s, colab_lib.ccu_info, self.cred), now)
                failed_reads = 0
                stale_since = (stale_since if stale_since is not None else now) if stale else None
            except Exception as exc:  # noqa: BLE001 - unreadable, slow, or rate 0 while assigned: unconfirmed
                failed_reads += 1
                problem = f"; read {failed_reads}/{MAX_FAILED_READS} unconfirmed: {exc}"
            spent, rate = self._estimate(time.monotonic())
            with self._lock:
                moved = now - self._balance_moved_at
            self.log(f"budget: spent {spent:.2f} of {self.ceiling:g}, rate {rate:.2f}/h, balance last moved {moved:.0f} s ago{problem}")
            if spent + rate * self.timing.margin_s / 3600 >= self.ceiling:
                self._stop_now(f"budget: spent {spent:.2f} (estimate from the balance and the rate); at {rate:.2f}/h the ceiling {self.ceiling:g} would be passed")
                return
            if failed_reads >= MAX_FAILED_READS:
                self._stop_now(f"budget: {failed_reads} unconfirmed balance reads in a row{problem}; the rate is not confirmed")
                return
            if stale_since is not None and now - stale_since >= self.timing.stale_tolerance_s:
                self._stop_now(f"budget: the balance is not updating: it has not fallen for {now - stale_since:.0f} s while billing at {rate:.2f}/h")
                return

    def _stop_now(self, reason: str) -> None:
        """From the watchdog: unassign at once, then interrupt the main thread, which releases in order.
        Nothing happens once the exit path has begun (a late stop must not change a finished run)."""
        with self._lock:
            if self._stop.is_set():
                return
            self.stop_reason = reason
        self.log(f"STOP {reason}; unassigning now")
        try:
            self._unassign(_bounded(self.timing.read_timeout_s, colab_lib.list_assignments, self.cred))
        except Exception as exc:  # noqa: BLE001 - the main thread's ordered release follows anyway
            self.log(f"immediate unassign failed: {exc}")
        signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)

    # ------------------------------------------------------------------ release

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        self._ignore_signals()
        problem: str | None = None
        for _attempt in range(3):
            try:
                problem = self._release_and_prove()
                break
            except (KeyboardInterrupt, RunStopped) as late:  # an interrupt that landed before the line above
                self.log(f"an interrupt during the release was ignored ({late!r}); releasing again")
        for sig, handler in self._handlers.items():
            signal.signal(sig, handler)
        self._log_final_balance()
        if problem is not None:
            message = (
                f"A VM MAY STILL BE ASSIGNED to {safe_account_label(self.account)}: {problem}. Release it by hand: "
                "run ./qwen.sh and release it under 账号 -> 未受管理机器, or end it in Colab's session list."
            )
            self.log(message)
            raise RuntimeError(message)
        if exc_type is KeyboardInterrupt and self.stop_reason is not None:
            raise RunStopped(self.stop_reason, 4) from None
        return False

    def _release_and_prove(self) -> str | None:
        """Stop the run's machines, wait for its allocations to end, then empty the account and keep it
        empty for the settle window. Returns what prevented the proof, or None once it is printed."""
        with self._lock:
            self._stop.set()
        if self._thread is not None:
            self._thread.join(self.timing.read_timeout_s + 5)
        try:
            started = self._stop_machines() or bool(self._own_allocations)
            self._wait_allocation_children()
        except Exception as exc:  # noqa: BLE001 - the account is emptied regardless, with the long window
            self.log(f"stopping the run's machines did not complete: {exc}")
            started = True
        return self._settle(self.timing.settle_s if started else self.timing.quiet_settle_s)

    def _session_names(self) -> list[str]:
        managed = [r.session_name for r in self.app.deploy.list_records()] if self.app is not None else []
        return managed + self._own_allocations

    def _stop_machines(self) -> bool:
        """Every machine of this run, through the product's stop path. True once this run started a
        deployment: any of its allocations, even one that failed or timed out on its own, may still be
        completed by the server, so the long settle window applies."""
        if self.app is None:
            return False
        records = self.app.deploy.list_records()
        for rec in records:
            if rec.phase in TERMINAL_PHASES:
                continue
            try:
                self.app.deploy.stop_machine(rec.id, reason="user_stop", async_run=False)
                self.log(f"stopped machine {rec.id} ({rec.phase.value}) through the manager")
            except Exception as exc:  # noqa: BLE001 - reported; the account is still emptied below
                self.log(f"stopping machine {rec.id} through the manager failed: {exc}")
        return bool(records)

    def _wait_allocation_children(self) -> None:
        """Until no `colab new` of this run remains; one still running after half the wait is killed."""
        names = self._session_names()
        deadline = time.monotonic() + self.timing.children_wait_s
        killed = False
        while children := allocation_children(names):
            if not killed and time.monotonic() > deadline - self.timing.children_wait_s / 2:
                for pid, name in children:
                    procs.terminate_verified(pid, ["new", name], sig=signal.SIGKILL, kill_pg=True)
                killed = True
            if time.monotonic() > deadline:
                self.log(f"allocation process(es) still running: {children}")
                return
            time.sleep(0.2)  # polling the process table until the allocation has ended

    def _unassign(self, assignments: list[Any]) -> None:
        """Unassign each; one that fails stays listed and is tried again by the settle loop."""
        for a in assignments:
            try:
                _bounded(60.0, colab_lib.unassign, self.cred, a.endpoint)
                self.log(f"unassigned {a.endpoint} ({a.accelerator})")
            except Exception as exc:  # noqa: BLE001 - retried by the settle loop
                self.log(f"unassign {a.endpoint} failed: {exc}")

    def _settle(self, window: float) -> str | None:
        quiet_since: float | None = None
        list_failures = 0
        attempts: dict[str, int] = {}
        while True:
            try:
                live = _bounded(self.timing.read_timeout_s, colab_lib.list_assignments, self.cred)
                list_failures = 0
            except Exception as exc:  # noqa: BLE001 - counted
                list_failures += 1
                self.log(f"listing the account failed ({list_failures}/{MAX_LIST_FAILURES}): {exc}")
                if list_failures >= MAX_LIST_FAILURES:
                    return f"the account could not be listed {list_failures} times in a row ({exc})"
                time.sleep(self.timing.list_interval_s)  # waiting before the next listing
                continue
            if live:
                quiet_since = None
                for a in live:
                    attempts[a.endpoint] = attempts.get(a.endpoint, 0) + 1
                    if attempts[a.endpoint] > MAX_UNASSIGN_ATTEMPTS:
                        return f"{a.endpoint} is still assigned after {MAX_UNASSIGN_ATTEMPTS} unassign attempts"
                self._unassign(live)
            else:
                quiet_since = quiet_since or time.monotonic()
                if time.monotonic() - quiet_since >= window:
                    self.log(f"PROOF: the account has no assignment left (list_assignments -> [] for {window:g} s)")
                    return None
            time.sleep(self.timing.list_interval_s)  # waiting before the next listing

    def _log_final_balance(self) -> None:
        """For the record only: the release and its proof do not depend on it."""
        assert self.pre is not None
        try:
            post = _bounded(self.timing.read_timeout_s, colab_lib.ccu_info, self.cred)
        except Exception as exc:  # noqa: BLE001 - reported; the run's outcome is decided by the proof
            self.log(f"after: the final balance could not be read ({exc}); spent unknown")
            return
        self.log(f"after: spent {max(0.0, self.pre.balance - post.balance):.2f} units; {format_ccu(post)}")


# ---------------------------------------------------------------------- the manager


def start_manager(
    cfg: Config, *, offline: bool = False, account: Any = None, ssh_runner: Any = None, popen_fn: Any = None,
    spawn_workers: bool | None = None,
) -> tuple[Any, ManagerServer]:
    """manager/__main__.py: startup (listeners, routes, gateway on the LAN), the page server, the monitor.
    offline, account, ssh_runner, popen_fn: for the zero-unit runs of the paid steps: Colab calls go to
    `account` (or fail), SSH commands to `ssh_runner`, and the processes the manager starts (`colab exec`) to
    `popen_fn` (build_real_app). Offline, no deployment worker starts unless `spawn_workers` says so (the
    zero-unit take-over run: a take-over's bootstrap is a worker, and it allocates nothing)."""
    workers = (not offline) if spawn_workers is None else spawn_workers
    app, srv = build_real_app(cfg, gateway_host="0.0.0.0", spawn_workers=workers, async_stop=False, offline=offline,
                              account=account, ssh_runner=ssh_runner, popen_fn=popen_fn)
    app.startup(start_gateway=True, start_monitor=False)
    srv.start()
    app.monitor.start()
    return app, srv


def stop_manager(app: Any, srv: ManagerServer) -> None:
    srv.stop()
    app.shutdown()


def no_assignment_left(session: PaidSession, deadline: float, *, poll_s: float = 5.0) -> None:
    """The account lists no assignment by `deadline` (time.monotonic), asked of Colab every `poll_s`."""
    while colab_lib.list_assignments(session.cred):
        assert time.monotonic() < deadline, "the account still lists an assignment at the deadline"
        time.sleep(poll_s)  # polling the account until the assignment is gone
    session.log("no assignment left on the account")


SELF_RELEASE_S = 210.0  # as the image run and the replaced test_real_gpu.py waited for a 1-minute idle limit
IDLE_LIMIT_ONE_MINUTE = "printf '1\\n' > /content/colab-agent/idle-minutes.tmp && mv -f /content/colab-agent/idle-minutes.tmp /content/colab-agent/idle-minutes"


def offline_self_release(session: PaidSession, app: Any, srv: ManagerServer, mid: str) -> None:
    """The VM releases itself with no manager left, its run's last step: the VM agent's own idle limit set to
    1 minute, the manager closed, its SSH master closed, and the account must list no assignment within
    SELF_RELEASE_S. The agent's watchdog is the same for both engines; the language-model run shows it."""
    target = app.deploy.ssh_target_for(app.deploy.get_record(mid))
    app.ssh.run(target, IDLE_LIMIT_ONE_MINUTE, timeout=15.0)
    stop_manager(app, srv)
    try:
        app.ssh.exit_master(target)
    except MasterMissing:
        pass  # already closed: what this line is for
    no_assignment_left(session, time.monotonic() + SELF_RELEASE_S, poll_s=10.0)
    session.log("offline idle release: the VM released itself")


def page_headers(mport: int) -> dict[str, str]:
    return {"Host": f"127.0.0.1:{mport}", "Origin": f"http://127.0.0.1:{mport}"}


def http_req(
    host: str, port: int, method: str, path: str, *, headers: dict[str, str] | None = None,
    body: bytes | dict[str, Any] | None = None, timeout: float = 120.0,
) -> tuple[int, bytes]:
    hdrs = dict(headers or {})
    raw = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body
    if isinstance(body, dict):
        hdrs.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def report_machine(session: PaidSession, app: Any, mid: str) -> None:
    """The machine's own figures when it appears: hourly rate, VRAM, RAM, disk."""
    session.log(f"machine: rate {session.rate_now()} units/h; {json.dumps(probe_vm_hardware(app, mid), ensure_ascii=False)}")


def probe_vm_hardware(app: Any, mid: str) -> dict[str, str]:
    """GPU (name, driver, VRAM), RAM, and /content disk of the machine (printed for the record)."""
    rec = app.deploy.get_record(mid)
    if not rec.endpoint:
        return {}
    target = app.deploy.ssh_target_for(rec)
    if not app.ssh.check(target):
        return {}
    gpu = "nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader"
    disk = 'python3 -c \'import shutil; u=shutil.disk_usage("/content"); print(f"free={u.free/1024**3:.1f}GiB of {u.total/1024**3:.1f}GiB")\''
    ram = "awk '/MemTotal/ {printf \"%.1fGiB\", $2/1024/1024}' /proc/meminfo"
    try:
        return {"gpu": app.ssh.run(target, gpu, timeout=15.0).strip(), "ram": app.ssh.run(target, ram, timeout=15.0).strip(),
                "disk": app.ssh.run(target, disk, timeout=15.0).strip()}
    except Exception as exc:  # noqa: BLE001 - informational only
        return {"probe_error": str(exc)}


def _first_failure(m: Any, log_tail: list[str]) -> str:
    parts = [f"machine {m.id} ended in {m.phase.value}"]
    if m.failure is not None:
        parts.append(f"failure: {m.failure.message}")
    if m.release_error:
        parts.append(f"release error: {m.release_error}")
    parts += [f"step {s.label}: {s.progress or s.state.value}" for s in m.steps if s.state.value == "failed"]
    parts += [f"instance {i.served_name}: {i.error}" for i in m.instances if i.error]
    if m.ended is not None:
        parts.append(f"ended: {m.ended.reason}")
    return "; ".join(parts) + "\nlast log lines:\n" + "\n".join(log_tail[-20:])



def take_over_and_wait(
    session: PaidSession, app: Any, mport: int, account: str, endpoint: str, *, name: str, models: list[str],
    idle_minutes: int, facts_wait_s: float = FACTS_WAIT_S, boot_allowance_s: float = BOOT_ALLOWANCE_S, poll_s: float = 5.0,
    running_within_s: float | None = None,
) -> str:
    """The take-over of a machine the user started from the Colab web page, through the page's API, followed
    until running: listed as unmanaged and offered (within `facts_wait_s`, as the monitor's first list lands);
    inspected; checked on the measured figure; taken over; then followed (follow_until_running, with its
    `running_within_s`). A refusal at any step raises with its reason."""
    h = page_headers(mport)
    t0 = time.monotonic()
    while True:
        st, raw = http_req("127.0.0.1", mport, "GET", "/api/state", headers=h)
        if st != 200:
            raise AssertionError(session.mask(f"state: HTTP {st}: {error_text(raw)}"))
        row = next((u for u in StateView.model_validate_json(raw).unmanaged if u.endpoint == endpoint), None)
        if row is not None:
            break
        if time.monotonic() - t0 > facts_wait_s:
            raise AssertionError(session.mask(f"{endpoint} was not listed as unmanaged within {facts_wait_s:.0f}s"))
        time.sleep(1.0)  # polling the page's state until the monitor's first list is in
    if not row.takeover.allowed:
        raise AssertionError(session.mask(f"{endpoint} is not offered for take-over: {row.takeover.reason}"))
    ref = {"account": account, "endpoint": endpoint}
    st, raw = http_req("127.0.0.1", mport, "POST", "/api/unmanaged/inspect", headers=h, body=ref, timeout=600.0)
    if st != 200:
        raise AssertionError(session.mask(f"inspection: HTTP {st}: {error_text(raw)}"))
    seen = InspectionView.model_validate_json(raw)
    session.log(f"inspected {endpoint}: {seen.gpu_name}, VRAM {seen.vram_total_gib} GiB ({seen.vram_used_gib} used), "
                f"RAM {seen.ram_total_gib} GiB, disk {seen.disk_free_gib}/{seen.disk_total_gib} GiB free, "
                f"leftovers {seen.leftovers}, refusal {seen.refusal}")
    if seen.refusal is not None:
        raise AssertionError(session.mask(f"{endpoint} cannot be taken over: {seen.refusal}"))
    order = {**ref, "name": name, "idle_minutes": idle_minutes, "models": models}
    st, raw = http_req("127.0.0.1", mport, "POST", "/api/unmanaged/takeover/check", headers=h, body=order)
    if st != 200:
        raise AssertionError(session.mask(f"take-over check: HTTP {st}: {error_text(raw)}"))
    fit = FitView.model_validate_json(raw)
    if not fit.ok:
        raise AssertionError(session.mask(f"take-over check refused: {[r.message for r in fit.reasons]}"))
    st, raw = http_req("127.0.0.1", mport, "POST", "/api/unmanaged/takeover", headers=h, body=order)
    if st != 200:
        raise AssertionError(session.mask(f"take-over: HTTP {st}: {error_text(raw)}"))
    mid = str(json.loads(raw)["machine_ids"][0])
    session.log(f"took over {endpoint} as machine {mid} ({seen.accelerator}: {', '.join(models)})")
    return follow_until_running(session, app, mport, mid, seen.accelerator, max_alloc_attempts=None,
                                boot_allowance_s=boot_allowance_s, poll_s=poll_s, running_within_s=running_within_s)


def switch_and_wait(
    session: PaidSession, mport: int, mid: str, *, name: str, models: list[str], idle_minutes: int,
    within_s: float, poll_s: float = 5.0,
) -> None:
    """更换模型 of a running machine through the page's API: offered (MachineView.switch), checked on its measured
    figure, switched; then followed until the same machine runs exactly `models` with the switch over (within
    `within_s`). An abandoned or failed switch raises with what the row shows."""
    h = page_headers(mport)

    def machine() -> Any:
        st, raw = http_req("127.0.0.1", mport, "GET", "/api/state", headers=h)
        if st != 200:
            raise AssertionError(session.mask(f"state: HTTP {st}: {error_text(raw)}"))
        return next(x for x in StateView.model_validate_json(raw).machines if x.id == mid)

    m = machine()
    if not m.switch.allowed:
        raise AssertionError(session.mask(f"machine {mid} is not offered 更换模型: {m.switch.reason}"))
    order = {"name": name, "idle_minutes": idle_minutes, "models": models}
    st, raw = http_req("127.0.0.1", mport, "POST", f"/api/machines/{mid}/switch/check", headers=h, body=order)
    if st != 200:
        raise AssertionError(session.mask(f"switch check: HTTP {st}: {error_text(raw)}"))
    fit = FitView.model_validate_json(raw)
    if not fit.ok:
        raise AssertionError(session.mask(f"switch check refused: {[r.message for r in fit.reasons]}"))
    st, raw = http_req("127.0.0.1", mport, "POST", f"/api/machines/{mid}/switch", headers=h, body=order)
    if st != 200:
        raise AssertionError(session.mask(f"switch: HTTP {st}: {error_text(raw)}"))
    session.log(f"switching machine {mid}: {[i.entry_id for i in m.instances]} -> {models}")
    t0, last = time.monotonic(), ""
    while True:
        m = machine()
        step = m.switching.step.value if m.switching is not None else None
        summary = f"{m.phase.value} switching={step} steps={[(s.key, s.state.value) for s in m.steps]}"
        if summary != last:
            session.log(f"+{time.monotonic() - t0:4.0f}s {summary}")
            last = summary
        if m.alert is not None and m.alert.kind.value == "switch_aborted":
            raise AssertionError(session.mask(f"switch abandoned: {m.alert.message}"))
        if m.phase in (MachinePhase.failed, MachinePhase.ended, MachinePhase.release_failed):
            raise AssertionError(session.mask(_first_failure(m, [])))
        if m.phase == MachinePhase.running and m.switching is None and [i.entry_id for i in m.instances] == models:
            session.log(f"switched after {time.monotonic() - t0:.0f}s; idle release {m.idle.minutes if m.idle else None} min")
            return
        if time.monotonic() - t0 > within_s:
            raise AssertionError(session.mask(f"not switched within {within_s:.0f}s; last: {summary}"))
        time.sleep(poll_s)  # polling the page's state until the switch moves


def wait_for_account_facts(session: PaidSession, mport: int, preset_id: str, *, wait_s: float = FACTS_WAIT_S) -> None:
    """Until the page's state stops showing the preset as refused for account facts the manager has not
    fetched yet (UNFETCHED_FACTS); the manager is not asked to fetch them, and its check is unchanged."""
    t0 = time.monotonic()
    while True:
        st, raw = http_req("127.0.0.1", mport, "GET", "/api/state", headers=page_headers(mport))
        if st != 200:
            raise AssertionError(f"state: HTTP {st}: {session.mask(error_text(raw))}")
        preset = next(p for p in json.loads(raw)["presets"] if p["id"] == preset_id)
        waiting = [r for r in preset["fit"]["reasons"] if r["code"] in UNFETCHED_FACTS]
        if not waiting:
            session.log(f"account facts in after {time.monotonic() - t0:.0f}s")
            return
        if time.monotonic() - t0 > wait_s:
            missing = ", ".join(sorted({UNFETCHED_FACTS[r["code"]] for r in waiting}))
            detail = " | ".join(f"{r['code']}: {r['message']}" for r in waiting)
            raise AssertionError(session.mask(f"the manager never fetched {missing} of the account within {wait_s:.0f}s ({detail})"))
        time.sleep(1.0)  # polling the page's state until the monitor's first fetches are in


# What each reason the manager's allocation waits for is called in the run's log (contract.AllocationWaitReason).
WAIT_OUTCOMES: dict[AllocationWaitReason, str] = {
    AllocationWaitReason.no_capacity: "out of stock",
    AllocationWaitReason.network: "network error",
    AllocationWaitReason.server_error: "server error (502/504)",
}


def _attempt_outcomes(attempts: dict[int, str]) -> str:
    counts = {o: sum(v == o for v in attempts.values()) for o in WAIT_OUTCOMES.values()}
    return ", ".join(f"{n} {o}" for o, n in counts.items() if n) or "no attempt ended"


def deploy_and_wait(
    session: PaidSession, app: Any, mport: int, draft: PresetDraft, *, max_alloc_attempts: int | None = MAX_ALLOC_ATTEMPTS,
    boot_allowance_s: float = BOOT_ALLOWANCE_S, alloc_window_s: float = MAX_ALLOC_WINDOW_S,
    facts_wait_s: float = FACTS_WAIT_S, poll_s: float = 5.0,
) -> str:
    """One deployment through the page's API once the account's facts are in, followed until running
    (follow_until_running). The test never redeploys."""
    pid = app.presets.create(draft)
    wait_for_account_facts(session, mport, pid, wait_s=facts_wait_s)
    st, raw = http_req("127.0.0.1", mport, "POST", f"/api/presets/{pid}/deploy", headers=page_headers(mport), body={})
    if st != 202:
        raise AssertionError(session.mask(f"deploy refused: HTTP {st}: {error_text(raw)}"))
    mid = str(json.loads(raw)["machine_ids"][0])
    session.log(f"deploying machine {mid} ({draft.machines[0].gpu}: {', '.join(draft.machines[0].models)})")
    return follow_until_running(session, app, mport, mid, draft.machines[0].gpu, max_alloc_attempts=max_alloc_attempts,
                                boot_allowance_s=boot_allowance_s, alloc_window_s=alloc_window_s, poll_s=poll_s)


def follow_until_running(
    session: PaidSession, app: Any, mport: int, mid: str, gpu: str, *, max_alloc_attempts: int | None = MAX_ALLOC_ATTEMPTS,
    boot_allowance_s: float = BOOT_ALLOWANCE_S, alloc_window_s: float = MAX_ALLOC_WINDOW_S, poll_s: float = 5.0,
    running_within_s: float | None = None,
) -> str:
    """A started machine (`gpu` names it in the run's log) followed through the page's API until running. The
    manager's own allocation retry runs, each attempt logged with its outcome and time (out of stock, network
    error, or server error, as the manager's wait reason says). It stops (RunStopped, code 3) after
    `max_alloc_attempts` attempts that all ended in a wait, or, with None, when the manager's own allocation
    window (`alloc_window_s`, the manager's two hours) ends with no assignment. Once assigned (a taken-over
    machine is from the start), the machine must be running within its plan's deploy deadline plus
    `boot_allowance_s`. `running_within_s` is a bound of the caller's own on the whole wait (a zero-unit run, where
    a machine that is not running in seconds never will be); the paid runs give none. A failed, ended, or
    release-failed deployment raises with what failed first."""
    t0 = time.monotonic()
    log_after, log_tail, last = 0, [], ""
    attempts: dict[int, str] = {}  # the manager's allocation attempts seen so far: number -> outcome
    deadline_at: float | None = None  # set when the machine is assigned
    while True:
        st_l, raw_l = http_req("127.0.0.1", mport, "GET", f"/api/machines/{mid}/log?after={log_after}", headers=page_headers(mport))
        if st_l == 200:
            doc = json.loads(raw_l)
            for line in doc.get("lines") or []:
                text = f"{line['time']} {line['src']}: {line['text']}"
                log_tail.append(text)
                say(session.mask(f"[{session.label} log] {text}"))
            log_after = int(doc.get("next", log_after))
        _, raw_s = http_req("127.0.0.1", mport, "GET", "/api/state", headers=page_headers(mport))
        m = next(x for x in StateView.model_validate_json(raw_s).machines if x.id == mid)
        summary = f"{m.phase.value} steps={[(s.key, s.state.value, s.progress) for s in m.steps]}"
        if summary != last:
            session.log(f"+{time.monotonic() - t0:4.0f}s {summary}")
            last = summary
        elapsed = time.monotonic() - t0
        if m.phase == MachinePhase.allocating and m.allocating is not None:
            n = m.allocating.attempt
            if m.allocating.next_retry_at is None and n not in attempts:
                attempts[n] = "in flight"
                session.log(f"allocation attempt {n}: started at +{elapsed:.0f}s")
            elif m.allocating.next_retry_at is not None and attempts.get(n) in (None, "in flight"):
                assert m.allocating.wait_reason is not None  # the contract sets it exactly while waiting
                outcome = WAIT_OUTCOMES[m.allocating.wait_reason]
                attempts[n] = outcome
                if max_alloc_attempts is not None and n >= max_alloc_attempts:
                    session.log(f"allocation attempt {n}: {outcome} at +{elapsed:.0f}s; stopping")
                    http_req("127.0.0.1", mport, "POST", f"/api/machines/{mid}/stop", headers=page_headers(mport), body={})
                    raise RunStopped(
                        f"{gpu} not assigned in {n} of the manager's attempts over {elapsed:.0f}s "
                        f"({_attempt_outcomes(attempts)}; it retries every {RETRY_INTERVAL_S:.0f}s); the run stopped there", 3,
                    )
                wait = max(0.0, m.allocating.next_retry_at - time.time())
                session.log(f"allocation attempt {n}: {outcome} at +{elapsed:.0f}s; the manager tries again in {wait:.0f}s")
        elif m.phase not in (MachinePhase.allocating, MachinePhase.alloc_failed) and deadline_at is None:
            if attempts:
                attempts[max(attempts)] = "assigned"
                session.log(f"allocation attempt {max(attempts)}: assigned (machine {m.phase.value}) at +{elapsed:.0f}s")
            plan_deadline = float(app.deploy.get_record(mid).plan["deploy_deadline_s"])
            deadline_at = time.monotonic() + plan_deadline + boot_allowance_s
            session.log(f"deadline: the plan allows {plan_deadline:.0f}s (its models' largest deploy deadline), "
                        f"waiting up to {plan_deadline + boot_allowance_s:.0f}s from assignment")
        if m.phase == MachinePhase.running:
            session.log(f"running after {time.monotonic() - t0:.0f}s")
            return mid
        if m.phase == MachinePhase.alloc_failed and "assigned" not in attempts.values() and elapsed >= alloc_window_s - RETRY_INTERVAL_S:
            # The manager ends its window only when its next retry would pass it (manager/allocation.py).
            raise RunStopped(
                f"{gpu} not assigned through the manager's whole allocation window ({len(attempts)} attempts "
                f"over {elapsed:.0f}s; {_attempt_outcomes(attempts)}): {m.failure.message if m.failure else 'no assignment'}", 3,
            )
        # release_failed too: a failure before the agent runs goes from deploying through releasing to
        # ended or release_failed, never through failed (manager/deploy.py _fail_before_agent).
        if m.phase in (MachinePhase.failed, MachinePhase.alloc_failed, MachinePhase.ended, MachinePhase.release_failed):
            raise AssertionError(session.mask(_first_failure(m, log_tail)))
        if deadline_at is not None and time.monotonic() > deadline_at:
            raise AssertionError(session.mask(f"not running by the plan's deadline plus {boot_allowance_s:.0f}s; last: {summary}\n" + "\n".join(log_tail[-20:])))
        if running_within_s is not None and time.monotonic() - t0 > running_within_s:
            raise AssertionError(session.mask(f"not running within {running_within_s:.0f}s; last: {summary}\n" + "\n".join(log_tail[-20:])))
        time.sleep(poll_s)  # polling the manager until the deployment moves
