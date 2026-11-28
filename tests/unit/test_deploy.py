"""Unit tests for manager/deploy.py, manager/allocation.py, and manager/routes.py (15 tests)."""

from __future__ import annotations

import contextlib
import hashlib
import io
import itertools
import json
import shlex
import tempfile
import threading
import unittest
from unittest import mock
from pathlib import Path
from typing import Any

from manager import allocation
from manager.accounts import AccountManager
from manager.catalog import CatalogStore, GpuSpec
from manager.colab_lib import AuthExpiredError, CcuSnapshot, CredentialsUnreachableError, ServerAssignment
from manager.contract import (
    ActionView,
    AllocationWaitReason,
    ApiError,
    AuthStatus,
    ErrorCode,
    InstanceState,
    LogSource,
    MachineAlert,
    MachinePhase,
    ModelKind,
    PresetDraft,
    PresetMachineDraft,
    RouteState,
)
from manager.deploy import DeployManager, HEARTBEAT_STALE_S, PersistedRecordError, Taken
from manager.deploy_models import MachineRecord, TakeoverFacts
from manager.generate import NO_ENTRY_WORKFLOW, GenerateService
from manager.local_comfy import LocalComfy
from manager.routes import not_ready_text
from manager.monitor import Monitor
from manager.oauth import OAuthManager
from manager.presets import PresetManager
from manager.ssh_link import MasterMissing, SshLink
from manager.store import JsonStore
from manager.vm import VmStatus
from tests.fixtures.catalog import write_catalog_copy
from tests.fixtures.colab_new_outputs import recorded_new
from tests.fixtures.colab_new_outputs import recorded_new
from tests.fixtures.fakes import CommandResult, FakeClock, FakeRunner, fresh_vm_answer, make_test_config
from tests.fixtures.local_pc import PcRuntime


class _FakePopen:
    def __init__(self, rc: int = 0, out: str = "", pid: int = 50001, block_on: threading.Event | None = None):
        self.returncode: int | None = None if block_on else rc
        self._final_rc = rc
        self._out = out
        self.pid = pid
        self._block = block_on
        self.terminated = False

    def poll(self) -> int | None:
        if self._block is not None and not self._block.is_set() and not self.terminated:
            return None
        if self.returncode is None:
            self.returncode = -15 if self.terminated else self._final_rc
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.terminated = True

    def communicate(self, timeout=None):
        if self.returncode is None:
            self.returncode = -15 if self.terminated else self._final_rc
        return self._out, ""


class _OneAccount:
    """One Colab account shared by the allocations of several machines: each session's `colab new` answers its
    recorded outcomes in turn; an outcome naming an endpoint puts that G4 machine on the account as the call
    starts (after `on_new`), and the outcome "blocked" runs until it is ended."""

    def __init__(self) -> None:
        self.outcomes: dict[str, list[tuple[str, str | None]]] = {}
        self.live: list[ServerAssignment] = []
        self.started: list[str] = []  # the session of each `colab new`, in order
        self.unassigned: list[str] = []
        self.unassign_error: Exception | None = None
        self.on_new: Any = lambda _session: None
        self.on_list: Any = lambda: None
        self.list_error: Exception | None = None
        self.local: dict[str, ServerAssignment] = {}  # what `colab new` saved under each session's name
        self._lock = threading.Lock()

    def get_local(self, _sessions_path: Path, session: str) -> ServerAssignment | None:
        return self.local.get(session)

    def list_fn(self, _cred: Path) -> list[ServerAssignment]:
        self.on_list()
        if self.list_error is not None:
            raise self.list_error
        with self._lock:
            return list(self.live)

    def popen(self, argv: list[str], **_kw: Any) -> _FakePopen:
        if "new" not in argv:  # a launch runs for as long as its agent does
            return _FakePopen(rc=0, block_on=threading.Event() if "exec" in argv else None)
        session = argv[argv.index("-s") + 1]
        case, endpoint = self.outcomes[session].pop(0)
        self.on_new(session)
        with self._lock:
            self.started.append(session)
            if endpoint is not None:
                self.live.append(ServerAssignment(endpoint, "G4", "GPU", "STANDARD", "t", "u"))
                if case == "ok":  # the CLI saves what it was given only when it succeeds
                    self.local[session] = ServerAssignment(endpoint, "G4", "GPU", "STANDARD", "t", "u")
        if case == "blocked":
            return _FakePopen(rc=0, block_on=threading.Event())
        rc, out = recorded_new(case)
        return _FakePopen(rc=rc, out=out)

    def unassign(self, _cred: Path, endpoint: str) -> None:
        self.unassigned.append(endpoint)
        if self.unassign_error is not None:
            raise self.unassign_error
        with self._lock:
            self.live = [a for a in self.live if a.endpoint != endpoint]


class _Env:
    """Reusable isolated harness wiring real AccountManager, PresetManager, CatalogStore, DeployManager."""

    def __init__(
        self,
        td: Path,
        *,
        list_fn=None,
        adopt_fn=None,
        get_local_fn=None,
        popen_fn=None,
        ssh_runner=None,
        spawn_workers: bool = False,
        catalog_mutate=None,
        unassign_fn=None,
        remove_local_fn=None,
    ) -> None:
        self.td = td
        self.cfg = make_test_config(td)
        self.cat_path = write_catalog_copy(td / "models.json", mutate=catalog_mutate)
        self.cat_store = CatalogStore(self.cat_path, self.cfg.project_root)
        self.cat_store.reload()
        self.store = JsonStore(self.cfg.state_path, dict)
        self.clock = FakeClock(start=1_700_000_000.0)
        self.oauth = OAuthManager(clock_fn=self.clock.monotonic)
        self.accounts = AccountManager(self.cfg, self.store, self.oauth, clock_fn=self.clock.now)
        self.presets = PresetManager(self.store)
        self.ssh_runner = ssh_runner or FakeRunner(handler=lambda call: self.agent_status(call) or fresh_vm_answer(call))
        self.ssh = SshLink(self.ssh_runner)
        self.adopted: list[tuple[str, str]] = []
        self.notified: list[tuple[str, str]] = []
        self.popen_calls: list[list[str]] = []
        self.on_wait: Any = None  # called at each wait of a worker (the stop event, the seconds), on its thread

        def _default_adopt(sp: Path, name: str, assign: ServerAssignment) -> None:
            self.adopted.append((name, assign.endpoint))

        def _default_popen(argv, **_kw):
            self.popen_calls.append(list(argv))
            # A launch (`colab exec`) runs for as long as its agent does; anything else ends at once.
            return _FakePopen(rc=0, block_on=threading.Event() if "exec" in argv else None)

        self.deploy = DeployManager(
            config=self.cfg,
            store=self.store,
            catalog_store=self.cat_store,
            accounts=self.accounts,
            presets=self.presets,
            ssh=self.ssh,
            clock_fn=self.clock.now,
            list_fn=list_fn or (lambda _p: []),
            adopt_fn=adopt_fn or _default_adopt,
            get_local_fn=get_local_fn or (lambda _p, _n: None),
            remove_local_fn=remove_local_fn or (lambda _p, _n: None),
            unassign_fn=unassign_fn or (lambda _p, _ep: None),
            popen_fn=popen_fn or _default_popen,
            verify_identity_fn=lambda _s, _n, _m: True,
            on_notify=lambda t, b: self.notified.append((t, b)),
            spawn_workers=spawn_workers,
            wait_fn=self._wait,
        )

    def _wait(self, stop_event: threading.Event, seconds: float) -> bool:
        if self.on_wait is not None:
            self.on_wait(stop_event, seconds)
        self.clock.advance(seconds)
        return stop_event.is_set()

    def agent_status(self, call: Any) -> CommandResult | None:
        """The probed machine's status.json as its freshly started agent writes it; None for other commands."""
        if "cat /content/colab-agent/status.json" not in call.argv[-1]:
            return None
        sock = call.argv[call.argv.index("-S") + 1]
        rec = next(r for r in self.deploy.list_records() if str(self.cfg.master_socket(r.id)) == sock)
        doc = {
            "deployment_id": rec.deployment_id,
            "updated_at": self.clock.now(),
            "phase": "preparing",
            "steps": [],
            "instances": [],
            "resources": None,
            "idle": None,
            "error": None,
            "deterministic": False,
            "release_reason": None,
            "release_error": None,
        }
        return CommandResult(stdout=json.dumps(doc))

    def add_ready_account(
        self,
        email: str,
        *,
        balance: float = 100.0,
        gpus: tuple[str, ...] = ("G4", "L4", "T4"),
        assignments: list[ServerAssignment] | None = None,
    ) -> None:
        cred = self.cfg.account_cred_path(email)
        cred.parent.mkdir(parents=True, exist_ok=True)
        cred.write_text('{"type": "authorized_user"}', encoding="utf-8")
        self.store.update(
            lambda d: d.setdefault("accounts", {}).__setitem__(
                email, {"email": email, "threshold": 10.0, "action": "remind"}
            )
        )
        self.accounts.record_facts(
            email,
            ccu=CcuSnapshot(balance, 0.0, len(assignments or []), gpus, ()),
            assignments=assignments or [],
        )


def _vm_status(dep_id: str, entry_id: str, *, updated_at: float, phase: str = "ready", state: str = "ready") -> VmStatus:
    return VmStatus(
        deployment_id=dep_id,
        updated_at=updated_at,
        phase=phase,
        steps=({"key": "install:vllm", "state": "done", "progress": None},),
        instances=(
            {
                "entry_id": entry_id,
                "port": 8001,
                "state": state,
                "error": None,
                "busy": False,
                "activity": "idle",
                "view": {},
            },
        ),
        resources=None,
        idle={"minutes": 30, "idle_seconds": 0.0, "kind": None, "since": None},
        error=None,
        deterministic=False,
        release_reason=None,
        release_error=None,
    )


def _no_extras(_rec: Any, _inst: Any) -> tuple[None, None]:
    return None, None


def _any_switch(_rec: Any) -> ActionView:
    """The 更换模型 decision where a test is not about it (manager/switch.py decides it in the app)."""
    return ActionView(allowed=False, reason="—")


def _try_lock(lock: Any) -> bool:
    """From another thread: True when `lock` is free (it is released again at once)."""
    if lock.acquire(blocking=False):
        lock.release()
        return True
    return False


class TestDeploy(unittest.TestCase):
    def test_auth_expired_marks_the_account_on_allocation_reconnect_and_stop(self) -> None:
        """The three paths that learn an account's authorization expired (manager/deploy.py
        apply_allocation_result, reconnect_machine, stop_machine) record it on the account."""
        with tempfile.TemporaryDirectory() as td:
            expired = {"list": False, "unassign": False}

            def list_fn(_p: Path) -> list[ServerAssignment]:
                if expired["list"]:
                    raise AuthExpiredError("401 from list")
                return []

            def unassign_fn(_p: Path, _ep: str) -> None:
                if expired["unassign"]:
                    raise AuthExpiredError("401 from unassign")

            env = _Env(Path(td), list_fn=list_fn, unassign_fn=unassign_fn)
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="授权过期",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )

            def auth() -> AuthStatus:
                return env.accounts.get_facts("a1@example.test").auth

            def deployed_machine() -> str:
                env.accounts.record_facts("a1@example.test", auth=AuthStatus.ok)
                mid = env.deploy.start_preset(pid)[0]
                assign = ServerAssignment(f"m-s-{mid}", "G4", "GPU", "STANDARD", "t", "u")
                env.deploy.apply_allocation_result(mid, allocation.AllocationResult(ok=True, assignment=assign))
                return mid

            # 1. Allocation reports it.
            env.accounts.record_facts("a1@example.test", auth=AuthStatus.ok)
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=False, error="401", auth_expired=True)
            )
            self.assertEqual(env.deploy.get_record(mid).phase, MachinePhase.alloc_failed)
            self.assertEqual(auth(), AuthStatus.reauth_required)

            # 2. The fresh list before a reconnect reports it.
            mid = deployed_machine()
            expired["list"] = True
            self.assertFalse(env.deploy.reconnect_machine(mid))
            self.assertEqual(auth(), AuthStatus.reauth_required)
            expired["list"] = False

            # 3. Releasing the machine reports it.
            env.deploy.stop_machine(mid)  # ends the reconnect case's machine cleanly
            mid = deployed_machine()
            expired["unassign"] = True
            env.deploy.stop_machine(mid)
            self.assertEqual(env.deploy.get_record(mid).phase, MachinePhase.release_failed)
            self.assertEqual(auth(), AuthStatus.reauth_required)

    def test_the_same_model_deployed_at_once_on_several_machines_gets_distinct_numbered_names(self) -> None:
        """Preset deploys and draft deploys racing each other: each name is given under the deploy lock, once; the
        record and the plan carry it; an ended machine's name is free again (the lowest is taken)."""
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.add_ready_account("a1@example.test")

            def draft(name: str) -> PresetDraft:
                return PresetDraft(name=name, idle_minutes=30, machines=[
                    PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen-image-2.1-uc"])])

            presets = [env.presets.create(draft(f"预设{i}")) for i in range(2)]
            launches = [lambda p=p: env.deploy.start_preset(p) for p in presets]
            launches += [lambda i=i: env.deploy.start_deploy(draft(f"临时{i}"))[0] for i in range(2)]
            barrier = threading.Barrier(len(launches))
            mids: list[str] = []

            def run(launch: Any) -> None:
                barrier.wait()
                mids.extend(launch())

            threads = [threading.Thread(target=run, args=(launch,)) for launch in launches]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            def served(mid: str) -> tuple[str, str]:
                rec = env.deploy.get_record(mid)
                return rec.instances[0].served_name, rec.plan["instances"][0]["served_name"]

            names = sorted(served(mid) for mid in mids)
            numbered = ("qwen-image-2.1", "qwen-image-2.1-2", "qwen-image-2.1-3", "qwen-image-2.1-4")
            self.assertEqual(names, [(n, n) for n in numbered])
            second = next(mid for mid in mids if served(mid)[0] == "qwen-image-2.1-2")
            env.deploy.stop_machine(second, async_run=False)
            [again] = env.deploy.start_deploy(draft("再来一台"))[0]
            self.assertEqual(served(again), ("qwen-image-2.1-2", "qwen-image-2.1-2"))

    def test_concurrent_deploy_same_account_limit_1_only_one_succeeds(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.add_ready_account("a1@example.test")
            env.accounts.update_max_machines("a1@example.test", 1)  # the account's own cap (账号 page)
            p1 = env.presets.create(
                PresetDraft(
                    name="预设A",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3.8-27b-uc-1m"])],
                )
            )
            p2 = env.presets.create(
                PresetDraft(
                    name="预设B",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            barrier = threading.Barrier(2)
            results: list[Any] = []

            def run(pid: str) -> None:
                barrier.wait()
                try:
                    results.append(("ok", env.deploy.start_preset(pid)))
                except ApiError as exc:
                    results.append(("err", exc.code))

            t1 = threading.Thread(target=run, args=(p1,))
            t2 = threading.Thread(target=run, args=(p2,))
            t1.start(); t2.start(); t1.join(); t2.join()

            self.assertEqual(len([r for r in results if r[0] == "ok"]), 1)
            self.assertEqual([r for r in results if r[0] == "err"], [("err", ErrorCode.deploy_refused)])

    def test_partial_preset_redeploy_starts_only_missing_machines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.add_ready_account("a1@example.test")
            env.add_ready_account("a2@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="双机预设",
                    idle_minutes=30,
                    machines=[
                        PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3.8-27b-uc-1m"]),
                        PresetMachineDraft(account="a2@example.test", gpu="G4", models=["qwen3-8b-fp8"]),
                    ],
                )
            )
            mids = env.deploy.start_preset(pid)
            self.assertEqual(len(mids), 2)
            # Machine 2 fails allocation (terminal); machine 1 stays allocating/running.
            env.deploy.apply_allocation_result(
                mids[1], allocation.AllocationResult(ok=False, error="412")
            )
            self.assertEqual(env.deploy.get_record(mids[1]).phase, MachinePhase.alloc_failed)

            # Re-deploying the preset starts ONLY machine index 1 (NOT preset_busy, NOT restarting machine 0).
            restarted = env.deploy.start_preset(pid)
            self.assertEqual(len(restarted), 1)
            self.assertEqual(env.deploy.get_record(restarted[0]).index, 1)

    def test_fully_active_preset_returns_409_preset_busy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="单机预设",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            env.deploy.start_preset(pid)
            with self.assertRaises(ApiError) as ctx:
                env.deploy.start_preset(pid)
            self.assertEqual(ctx.exception.code, ErrorCode.preset_busy)

    def test_deploy_refused_zero_colab_calls(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), spawn_workers=True)
            env.add_ready_account("a1@example.test", balance=5.0)  # Below threshold 10
            pid = env.presets.create(
                PresetDraft(
                    name="余额不足",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            with self.assertRaises(ApiError) as ctx:
                env.deploy.start_preset(pid)
            self.assertEqual(ctx.exception.code, ErrorCode.deploy_refused)
            self.assertEqual(env.popen_calls, [])
            self.assertEqual(env.deploy.list_records(), [])

    def test_allocation_503_retry_and_cancel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cred = base / "a.json"
            cred.write_text("{}", encoding="utf-8")
            cancel = threading.Event()
            attempts: list[tuple[int, float | None]] = []

            def fake_popen(_argv, **_kw):
                rc, out = recorded_new("post_503")
                return _FakePopen(rc=rc, out=out)

            def on_attempt(n: int, next_at: float | None, _dl: float, _reason: object) -> None:
                attempts.append((n, next_at))
                if next_at is not None and n == 2:
                    cancel.set()

            res = allocation.run_allocation(
                colab_bin=base / "fake-colab",
                cred_path=cred,
                sessions_path=base / "s.json",
                session_name="cm-p1-m1-12345678",
                gpu="G4",
                high_mem=True,
                cancel_event=cancel,
                list_fn=lambda _p: [],
                adopt_fn=lambda _p, _n, _a: None,
                popen_fn=fake_popen,
                retry_interval_s=0.01,
                max_window_s=60.0,
                on_attempt=on_attempt,
            )
            self.assertFalse(res.ok)
            self.assertTrue(res.cancelled)
            self.assertGreaterEqual(len([a for a in attempts if a[1] is not None]), 2)

    def test_each_machine_is_allocated_in_the_shape_its_draft_asks_for(self) -> None:
        """Two A100s of one preset, one in the high-memory shape: only its `colab new` carries --high-mem, and its
        record keeps what was requested."""
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.add_ready_account("a1@example.test", gpus=("A100",))
            pid = env.presets.create(PresetDraft(name="形状", idle_minutes=30, machines=[
                PresetMachineDraft(account="a1@example.test", gpu="A100", models=["qwen3-8b-fp8"], high_mem=True),
                PresetMachineDraft(account="a1@example.test", gpu="A100", models=["qwen-image-2.1-uc"]),
            ]))
            asked: dict[bool, list[str]] = {}
            for mid in env.deploy.start_preset(pid):
                env.popen_calls.clear()
                env.deploy.run_machine_worker(mid)
                [new] = [argv for argv in env.popen_calls if "new" in argv]
                asked[env.deploy.get_record(mid).high_mem] = new[new.index("--gpu"):]
            self.assertEqual(asked, {True: ["--gpu", "A100", "--high-mem"], False: ["--gpu", "A100"]})

    def test_allocation_412_and_400_mark_alloc_failed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cred = base / "a.json"
            cred.write_text("{}", encoding="utf-8")
            for case, high_mem, expect_substr in (
                # Colab's own words, as the CLI printed them
                ("post_412", False, "Colab 拒绝了这次申请：[colab] Allocation refused (precondition failed). This can mean"),
                ("get_412", False, "Colab 拒绝了这次申请：colab_cli.client.ColabRequestError: Failed to issue request GET"),
                ("post_400", False, "Colab 拒绝了这次申请：[colab] Backend rejected accelerator 'G4'."),
                # the high-memory shape asked for and refused (seen for G4 on an account without it)
                ("post_400", True, "（本次以高内存规格申请，--high-mem；没有该规格资格的账号会被拒绝）"),
            ):
                rc, out_msg = recorded_new(case)
                res = allocation.run_allocation(
                    colab_bin=base / "fake-colab",
                    cred_path=cred,
                    sessions_path=base / "s.json",
                    session_name="cm-p1-m1-deadbeef",
                    gpu="H100",
                    high_mem=high_mem,
                    cancel_event=threading.Event(),
                    list_fn=lambda _p: [],
                    adopt_fn=lambda _p, _n, _a: None,
                    popen_fn=lambda _a, _rc=rc, _out=out_msg, **_kw: _FakePopen(rc=_rc, out=_out),
                )
                self.assertFalse(res.ok)
                self.assertFalse(res.cancelled)
                self.assertIn(expect_substr, res.error or "")

    def _allocate_through(
        self, base: Path, outcomes: list[str], *, assignments: Any, max_window_s: float = 60.0,
        clock_fn: Any = None, logs: list[str] | None = None, check_credentials: Any = None,
        waits: list[tuple[int, Any]] | None = None, cancel: threading.Event | None = None,
        local: Any = None,
    ) -> tuple[allocation.AllocationResult, list[str], list[str]]:
        """run_allocation with `colab new` answering the recorded `outcomes` in turn; `assignments(n)` is the
        account's list as read after n attempts have started (0: the snapshot and the look before the first),
        and `local(n)` the session's local record then (none by default). Returns the result, the attempts
        started, and the endpoints adopted."""
        cred = base / "a.json"
        cred.write_text("{}", encoding="utf-8")
        started: list[str] = []
        adopted: list[str] = []

        def popen(argv: list[str], **_kw: Any) -> _FakePopen:
            rc, out = recorded_new(outcomes[len(started)])
            started.append(outcomes[len(started)])
            return _FakePopen(rc=rc, out=out)

        res = allocation.run_allocation(
            colab_bin=base / "fake-colab", cred_path=cred, sessions_path=base / "s.json",
            session_name="cm-p1-m1-feedf00d", gpu="G4", high_mem=False, cancel_event=cancel or threading.Event(),
            list_fn=lambda _p: assignments(len(started)),
            adopt_fn=lambda _p, _n, a: adopted.append(a.endpoint),
            get_local_fn=lambda _p, _n: local(len(started)) if local is not None else None,
            popen_fn=popen, retry_interval_s=0.01, max_window_s=max_window_s,
            **({"clock_fn": clock_fn} if clock_fn is not None else {}),
            check_credentials_fn=check_credentials or self._no_credential_check,
            on_attempt=(lambda n, next_at, _dl, reason: waits.append((n, reason)) if next_at is not None else None)
            if waits is not None else None,
            on_log=(logs.append if logs is not None else None),
        )
        return res, started, adopted

    @staticmethod
    def _no_credential_check(_cred_path: Path) -> None:
        raise AssertionError("the credentials are checked only for an authorization report that needs confirming")

    def test_allocation_continues_after_a_network_error_and_then_succeeds(self) -> None:
        mine = ServerAssignment("m-s-new", "G4", "GPU", "STANDARD", "t", "u")
        logs: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            res, started, adopted = self._allocate_through(
                Path(td), ["post_connection_reset_rich", "post_503", "ok"],
                assignments=lambda n: [mine] if n >= 3 else [], logs=logs,
            )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(started, ["post_connection_reset_rich", "post_503", "ok"])
        self.assertEqual(adopted, ["m-s-new"])
        self.assertIn("第 1 次申请遇到网络错误：ConnectionError: ('Connection aborted.', ConnectionResetError(54, 'Connection reset by peer'))，0 秒后第 2 次重试（先查看账号下是否已有本次申请的机器）", logs)

    def test_allocation_adopts_the_machine_an_attempt_lost_the_answer_for(self) -> None:
        """The reset came after the server had assigned: the next look finds it and no second `colab new` runs."""
        mine = ServerAssignment("m-s-lost-answer", "G4", "GPU", "STANDARD", "t", "u")
        other = ServerAssignment("m-s-before", "T4", "GPU", "STANDARD", "t", "u")
        logs: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            res, started, adopted = self._allocate_through(
                Path(td), ["post_read_timeout"], assignments=lambda n: [other] if n == 0 else [other, mine], logs=logs,
            )
        self.assertTrue(res.ok, res.error)
        self.assertEqual(res.assignment, mine)
        self.assertEqual(started, ["post_read_timeout"])
        self.assertEqual(adopted, ["m-s-lost-answer"])
        self.assertIn("账号下有一台申请结果未送达的 G4 机器 m-s-lost-answer，直接接管", logs)

    def test_no_new_attempt_starts_before_the_account_could_be_looked_at(self) -> None:
        reads: list[int] = []

        def assignments(n: int) -> list[ServerAssignment]:
            reads.append(n)
            if n == 1 and reads.count(1) <= 2:  # the first two looks after the first attempt
                raise ConnectionError("network still down")
            return []

        logs: list[str] = []
        waits: list[tuple[int, Any]] = []
        with tempfile.TemporaryDirectory() as td:
            res, started, _adopted = self._allocate_through(
                Path(td), ["get_dns_failure", "ok"], assignments=assignments, logs=logs, waits=waits,
            )
        self.assertEqual(started, ["get_dns_failure", "ok"])  # the second attempt only after a list was read
        self.assertEqual(sum("查询服务器列表失败（network still down），查清之前不发起新的申请" in m for m in logs), 2)
        self.assertEqual(waits, [(1, AllocationWaitReason.network)] * 3)  # the unreadable list is a network wait too
        self.assertFalse(res.ok)  # this fake's list never shows a machine, so the success has nothing to adopt
        self.assertIn("服务器列表里没有属于本次申请的 G4 机器", res.error or "")

    def test_the_window_ends_with_every_count_and_each_last_cause(self) -> None:
        clock = iter(range(0, 10_000, 100))  # every reading of the clock is 100 s later; the window is 600 s
        waits: list[tuple[int, Any]] = []
        with tempfile.TemporaryDirectory() as td:
            res, started, adopted = self._allocate_through(
                Path(td), ["post_503", "post_connection_reset", "post_502", "post_tls_interrupted", "post_504", "get_503"],
                assignments=lambda _n: [], max_window_s=600.0, clock_fn=lambda: float(next(clock)), waits=waits,
            )
        self.assertFalse(res.ok)
        self.assertEqual(len(started), 6)
        self.assertEqual(adopted, [])
        error = res.error or ""
        self.assertTrue(error.startswith("2 小时内未申请到 G4（共 6 次申请：2 次没货（503），2 次网络错误（最后一次：requests.exceptions.SSLError: "), error)
        self.assertIn("，2 次服务器暂时出错（502/504）（最后一次：colab_cli.client.ColabRequestError: ", error)
        self.assertTrue(error.endswith(": Gateway Timeout））"), error)  # the last cause's bracket, then the message's
        R = AllocationWaitReason
        self.assertEqual(waits, [(1, R.no_capacity), (2, R.network), (3, R.server_error), (4, R.network), (5, R.server_error)])

    def test_an_authorization_refusal_of_the_assignment_call_ends_at_once_without_a_check(self) -> None:
        """Colab refused fresh tokens: the account is marked at once, the credentials are not re-checked."""
        with tempfile.TemporaryDirectory() as td:
            res, started, adopted = self._allocate_through(Path(td), ["post_401", "ok"], assignments=lambda _n: [])
        self.assertTrue(res.auth_expired)
        self.assertEqual((started, adopted), (["post_401"], []))
        self.assertIn("授权失效：", res.error or "")

    def test_an_authorization_report_marks_the_account_only_when_the_refresh_refuses(self) -> None:
        """The CLI's sentence at start, and a RefreshError ending the run, both go through the one check."""
        mine = ServerAssignment("m-s-after-refresh", "G4", "GPU", "STANDARD", "t", "u")
        checked: list[Path] = []

        def refused(path: Path) -> None:
            checked.append(path)
            raise AuthExpiredError("刷新 Google 凭据失败：invalid_grant")

        def unreachable(path: Path) -> None:
            checked.append(path)
            raise CredentialsUnreachableError("刷新 Google 凭据时网络出错：('Connection aborted.', ...)")

        def works(path: Path) -> None:
            checked.append(path)

        for report, (case, check) in itertools.product(
            ("start_refresh_reset", "post_401_refresh_unavailable"),
            (("refused", refused), ("unreachable", unreachable), ("works", works)),
        ):
            checked.clear()
            logs: list[str] = []
            waits: list[tuple[int, Any]] = []
            with self.subTest(report=report, check=case), tempfile.TemporaryDirectory() as td:
                res, started, adopted = self._allocate_through(
                    Path(td), [report, "ok"], assignments=lambda n: [mine] if n >= 2 else [],
                    check_credentials=check, logs=logs, waits=waits,
                )
                self.assertEqual(checked, [Path(td) / "a.json"])
                if case == "refused":
                    self.assertFalse(res.ok)
                    self.assertTrue(res.auth_expired)
                    self.assertIn("刷新凭据确认：刷新 Google 凭据失败：invalid_grant", res.error or "")
                    self.assertEqual(started, [report])
                else:
                    self.assertTrue(res.ok, res.error)
                    self.assertFalse(res.auth_expired)
                    self.assertEqual((started, adopted), ([report, "ok"], ["m-s-after-refresh"]))
                    self.assertEqual(waits, [(1, AllocationWaitReason.network)])
                    said = "刷新凭据时：刷新 Google 凭据时网络出错" if case == "unreachable" else "凭据刷新正常，按网络问题重试"
                    self.assertTrue(any(said in m for m in logs), logs)


    def test_a_machine_assigned_to_the_last_attempt_is_adopted_at_the_windows_end(self) -> None:
        mine = ServerAssignment("m-s-last", "G4", "GPU", "STANDARD", "t", "u")
        clock = iter(range(0, 10_000, 100))
        with tempfile.TemporaryDirectory() as td:
            res, started, adopted = self._allocate_through(
                Path(td), ["post_503", "post_connection_reset"], assignments=lambda n: [mine] if n >= 2 else [],
                max_window_s=150.0, clock_fn=lambda: float(next(clock)),  # the second wait would end past the window
            )
        self.assertTrue(res.ok, res.error)
        self.assertEqual((started, adopted), (["post_503", "post_connection_reset"], ["m-s-last"]))

    def test_the_adoption_rule(self) -> None:
        old = ServerAssignment("m-old", "G4", "GPU", "STANDARD", "t", "u")
        held = ServerAssignment("m-held", "G4", "GPU", "STANDARD", "t", "u")
        other_gpu = ServerAssignment("m-t4", "T4", "GPU", "STANDARD", "t", "u")
        mine = ServerAssignment("m-mine", "G4", "GPU", "STANDARD", "t", "u")
        found = allocation.adoptable(
            [old, held, other_gpu, mine], before_endpoints=frozenset({"m-old"}), held_endpoints={"m-held"}, accelerator="G4"
        )
        self.assertEqual(found, [mine])

    def test_of_several_adoptable_machines_the_first_by_endpoint_is_taken_and_the_rest_left(self) -> None:
        a1 = ServerAssignment("m-new-1", "G4", "GPU", "STANDARD", "t", "u")
        a2 = ServerAssignment("m-new-2", "G4", "GPU", "STANDARD", "t", "u")
        with tempfile.TemporaryDirectory() as td:
            res, _started, adopted = self._allocate_through(Path(td), ["ok"], assignments=lambda n: [a2, a1] if n else [])
        self.assertEqual((res.ok, res.assignment, adopted), (True, a1, ["m-new-1"]))

    def test_a_successful_colab_new_takes_the_machine_it_recorded(self) -> None:
        other = ServerAssignment("m-a-other", "G4", "GPU", "STANDARD", "t", "u")
        mine = ServerAssignment("m-z-mine", "G4", "GPU", "STANDARD", "t2", "u2")
        logs: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            res, _started, adopted = self._allocate_through(
                Path(td), ["ok"], assignments=lambda n: [other, mine] if n else [],
                local=lambda n: mine if n else None, logs=logs,
            )
        self.assertEqual((res.assignment, adopted), (mine, ["m-z-mine"]))
        self.assertIn("另有 1 台可接管的 G4 机器未接管：m-a-other；它们会出现在未受管理机器列表中（同账号仍有机器在申请时，可能先被该申请接管）", logs)

    def test_a_record_from_before_the_attempt_is_not_taken_for_this_attempts(self) -> None:
        stale = ServerAssignment("m-z-stale", "G4", "GPU", "STANDARD", "t", "u")
        new = ServerAssignment("m-a-new", "G4", "GPU", "STANDARD", "t", "u")
        logs: list[str] = []
        with tempfile.TemporaryDirectory() as td:  # the session's record is the same before and after the attempt
            res, _started, adopted = self._allocate_through(
                Path(td), ["ok"], assignments=lambda n: [new, stale] if n else [], local=lambda _n: stale, logs=logs,
            )
        self.assertEqual(adopted, ["m-a-new"])  # first by endpoint
        self.assertTrue(any("未接管：m-z-stale" in m for m in logs), logs)

    def test_a_recorded_machine_that_is_not_adoptable_leaves_the_choice_to_endpoint_order(self) -> None:
        other = ServerAssignment("m-a-other", "G4", "GPU", "STANDARD", "t", "u")
        mine = ServerAssignment("m-z-mine", "G4", "GPU", "STANDARD", "t2", "u2")
        logs: list[str] = []
        with tempfile.TemporaryDirectory() as td:  # the list does not show the recorded machine yet
            res, _started, adopted = self._allocate_through(
                Path(td), ["ok"], assignments=lambda n: [other] if n else [], local=lambda n: mine if n else None, logs=logs,
            )
        self.assertEqual(adopted, ["m-a-other"])
        self.assertIn("本次 colab new 记录的机器 m-z-mine 不在可接管之列（不在账号列表中、申请前已在账号下，或已属于其他机器记录）", logs)

    def test_a_machine_of_another_accelerator_appearing_is_not_taken(self) -> None:
        t4 = ServerAssignment("m-t4-elsewhere", "T4", "GPU", "STANDARD", "t", "u")
        mine = ServerAssignment("m-s-mine", "G4", "GPU", "STANDARD", "t", "u")
        with tempfile.TemporaryDirectory() as td:
            res, started, adopted = self._allocate_through(
                Path(td), ["post_503", "ok"], assignments=lambda n: [] if n == 0 else [t4] if n == 1 else [t4, mine],
            )
        self.assertEqual((res.assignment, started, adopted), (mine, ["post_503", "ok"], ["m-s-mine"]))

    def test_a_machine_the_server_assigned_before_a_hard_failure_is_taken_at_the_end(self) -> None:
        mine = ServerAssignment("m-s-given-anyway", "G4", "GPU", "STANDARD", "t", "u")
        with tempfile.TemporaryDirectory() as td:
            res, started, adopted = self._allocate_through(
                Path(td), ["post_412"], assignments=lambda n: [mine] if n else [],
            )
        self.assertTrue(res.ok, res.error)
        self.assertEqual((res.assignment, started, adopted), (mine, ["post_412"], ["m-s-given-anyway"]))

    def test_an_end_that_cannot_read_the_account_says_a_machine_may_be_unmanaged(self) -> None:
        def account(n: int) -> list[ServerAssignment]:
            if n:
                raise ConnectionError("network down")
            return []

        with tempfile.TemporaryDirectory() as td:
            res, started, _adopted = self._allocate_through(Path(td), ["post_412"], assignments=account)
        self.assertFalse(res.ok)
        self.assertEqual(started, ["post_412"])
        self.assertIn("；结束时无法查询账号（network down），账号下可能有一台未受管理的机器", res.error or "")

    def test_a_cancel_during_the_look_hands_back_the_machine_found_to_be_released(self) -> None:
        mine = ServerAssignment("m-s-found", "G4", "GPU", "STANDARD", "t", "u")
        cancel = threading.Event()

        def account(n: int) -> list[ServerAssignment]:
            if n == 1:  # the look before the second attempt; the user cancels as it reads
                cancel.set()
                return [mine]
            return []

        with tempfile.TemporaryDirectory() as td:
            res, started, adopted = self._allocate_through(Path(td), ["post_503"], assignments=account, cancel=cancel)
        self.assertEqual((res.ok, res.cancelled, res.assignment), (False, True, mine))
        self.assertEqual((started, adopted), (["post_503"], ["m-s-found"]))

    def test_a_look_waits_while_another_allocation_of_the_account_is_attempting(self) -> None:
        """Rule: one allocation of an account at a time inside "look, attempt, record". Y waits between its
        attempts while X attempts; X's machine is on the account before X records it, and Y's look must not
        see it then. X's attempt goes on once Y either waits for the account or has taken a machine."""
        live: list[ServerAssignment] = []
        held: set[str] = set()
        section = threading.Lock()
        progressed, x_attempting, y_waiting = threading.Event(), threading.Event(), threading.Event()

        @contextlib.contextmanager
        def exclusive() -> Any:
            if not section.acquire(blocking=False):
                progressed.set()
                section.acquire()
            try:
                yield
            finally:
                section.release()

        def claims(name: str) -> allocation.AccountClaims:
            def claim(a: ServerAssignment) -> None:
                held.add(a.endpoint)
                if name == "Y":
                    progressed.set()

            return allocation.AccountClaims(exclusive=exclusive, held_endpoints=lambda: set(held), claim=claim)

        outcomes = {"X": ["ok"], "Y": ["post_503", "ok"]}

        def popen(_argv: list[str], **_kw: Any) -> _FakePopen:
            name = threading.current_thread().name
            case = outcomes[name].pop(0)
            if case == "ok":
                live.append(ServerAssignment(f"m-s-{name.lower()}", "G4", "GPU", "STANDARD", "t", "u"))
            if name == "X":
                x_attempting.set()
                progressed.wait(10)
            rc, out = recorded_new(case)
            return _FakePopen(rc=rc, out=out)

        def y_wait(_ev: threading.Event, _s: float) -> bool:
            y_waiting.set()
            x_attempting.wait(10)
            return False

        results: dict[str, allocation.AllocationResult] = {}
        with tempfile.TemporaryDirectory() as td:
            cred = Path(td) / "a.json"
            cred.write_text("{}", encoding="utf-8")

            def run(name: str) -> None:
                results[name] = allocation.run_allocation(
                    colab_bin=Path(td) / "fake-colab", cred_path=cred, sessions_path=Path(td) / "s.json",
                    session_name=f"cm-{name}", gpu="G4", high_mem=False, cancel_event=threading.Event(),
                    list_fn=lambda _p: list(live), adopt_fn=lambda _p, _n, _a: None, popen_fn=popen,
                    check_credentials_fn=self._no_credential_check, retry_interval_s=0.01, max_window_s=60.0,
                    wait_fn=y_wait if name == "Y" else (lambda _e, _s: False), claims=claims(name),
                )

            y = threading.Thread(target=run, args=("Y",), name="Y", daemon=True)
            y.start()
            self.assertTrue(y_waiting.wait(10))
            x = threading.Thread(target=run, args=("X",), name="X", daemon=True)
            x.start()
            x.join(10)
            y.join(10)
        self.assertEqual(
            {n: (r.assignment.endpoint if r.assignment else r.error) for n, r in results.items()},
            {"X": "m-s-x", "Y": "m-s-y"},
        )

    @staticmethod
    def _g4_machines(env: "_Env", count: int) -> list[tuple[str, str]]:
        """`count` (1 or 2) G4 machines on one account, started; (id, session) of each."""
        env.add_ready_account("a1@example.test")
        pid = env.presets.create(
            PresetDraft(
                name="同账号", idle_minutes=30,
                machines=[
                    PresetMachineDraft(account="a1@example.test", gpu="G4", models=[model])
                    for model in ("qwen3-8b-fp8", "qwen-image-2.1-uc")[:count]
                ],
            )
        )
        return [(m, env.deploy.get_record(m).session_name) for m in env.deploy.start_preset(pid)]

    def test_a_machine_given_to_one_allocation_is_not_taken_by_another_of_the_account_waiting_meanwhile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            (m1, s1), (m2, s2) = self._g4_machines(env, 2)
            acct.outcomes = {s1: [("post_503", None), ("ok", "m-s-first")], s2: [("ok", "m-s-second")]}
            second: list[threading.Thread] = []

            def while_the_first_waits(_stop: threading.Event, _seconds: float) -> None:
                if second:
                    return
                second.append(threading.Thread(target=env.deploy.run_machine_worker, args=(m2,), daemon=True))
                second[0].start()
                second[0].join(10)
                self.assertFalse(second[0].is_alive(), "the second allocation could not go on while the first waited")

            env.on_wait = while_the_first_waits
            env.deploy.run_machine_worker(m1)
            self.assertEqual(
                (env.deploy.get_record(m1).endpoint, env.deploy.get_record(m2).endpoint), ("m-s-first", "m-s-second")
            )
            self.assertEqual((acct.started, env.adopted), ([s1, s2, s1], [(s2, "m-s-second"), (s1, "m-s-first")]))

    def test_two_allocations_of_one_account_that_both_succeed_each_get_their_own_machine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            (m1, s1), (m2, s2) = self._g4_machines(env, 2)
            acct.outcomes = {s1: [("ok", "m-s-first")], s2: [("ok", "m-s-second")]}
            first_listed, second_attempting = threading.Event(), threading.Event()
            # The first takes its snapshot while the second attempts, before the second's machine is there.
            acct.on_list = lambda: first_listed.set() if threading.current_thread().name == "first" else None

            def on_new(session: str) -> None:
                if session == s2:
                    second_attempting.set()
                    first_listed.wait(10)

            acct.on_new = on_new
            workers = {n: threading.Thread(target=env.deploy.run_machine_worker, args=(m,), name=n, daemon=True)
                       for n, m in (("second", m2), ("first", m1))}
            workers["second"].start()
            self.assertTrue(second_attempting.wait(10))
            workers["first"].start()
            for w in workers.values():
                w.join(10)
                self.assertFalse(w.is_alive())
            self.assertEqual(
                (env.deploy.get_record(m1).endpoint, env.deploy.get_record(m2).endpoint), ("m-s-first", "m-s-second")
            )
            self.assertEqual(acct.started, [s2, s1])

    def test_a_stopped_allocation_releases_the_machine_its_end_look_finds(self) -> None:
        for release_works in (True, False):
            with self.subTest(release_works=release_works), tempfile.TemporaryDirectory() as td:
                acct = _OneAccount()
                removed: list[str] = []
                env = _Env(
                    Path(td), list_fn=acct.list_fn, popen_fn=acct.popen, unassign_fn=acct.unassign,
                    remove_local_fn=lambda _p, name: removed.append(name),
                )
                [(mid, session)] = self._g4_machines(env, 1)
                acct.outcomes = {session: [("blocked", "m-s-given")]}
                if not release_works:
                    acct.unassign_error = RuntimeError("unassign refused")
                attempting = threading.Event()
                acct.on_new = lambda _s: attempting.set()
                worker = threading.Thread(target=env.deploy.run_machine_worker, args=(mid,), daemon=True)
                worker.start()
                self.assertTrue(attempting.wait(10))
                env.deploy.stop_machine(mid, reason="user_stop", async_run=False)
                worker.join(10)
                self.assertFalse(worker.is_alive())
                rec = env.deploy.get_record(mid)
                self.assertEqual((env.adopted, acct.unassigned), ([(session, "m-s-given")], ["m-s-given"]))
                if release_works:  # one release, by the allocation's worker (the stop only cancelled it)
                    self.assertEqual((rec.phase, rec.ended_reason, acct.live), (MachinePhase.ended, "cancelled", []))
                    self.assertEqual(removed, [session])
                else:  # the release's own outcome, and the machine still held so the stop can be retried
                    self.assertEqual((rec.phase, rec.endpoint), (MachinePhase.release_failed, "m-s-given"))
                    self.assertIn("unassign(m-s-given) 失败：unassign refused", rec.release_error or "")

    def test_a_machine_stopped_before_its_worker_starts_is_not_allocated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            removed: list[str] = []
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen, remove_local_fn=lambda _p, n: removed.append(n))
            [(mid, session)] = self._g4_machines(env, 1)
            env.deploy.stop_machine(mid, reason="user_stop", async_run=False)
            env.deploy.run_machine_worker(mid)  # its thread starting only now
            rec = env.deploy.get_record(mid)
            self.assertEqual((acct.started, removed), ([], [session]))  # ended once, by the stop
            self.assertEqual((rec.phase, rec.ended_reason), (MachinePhase.ended, "cancelled"))

    def test_an_exception_in_an_allocation_ends_its_record_with_what_happened(self) -> None:
        """Before any machine is held: alloc_failed, naming the exception; nothing to release."""
        def adopt(_p: Path, _n: str, _a: ServerAssignment) -> None:
            raise OSError(28, "No space left on device")

        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen, unassign_fn=acct.unassign, adopt_fn=adopt)
            [(mid, session)] = self._g4_machines(env, 1)
            acct.outcomes = {session: [("ok", "m-s-given")]}
            with contextlib.redirect_stderr(io.StringIO()) as err:
                env.deploy.run_machine_worker(mid)
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.endpoint, acct.unassigned), (MachinePhase.alloc_failed, None, []))
            self.assertEqual(rec.failure["message"], "申请过程出错：OSError: [Errno 28] No space left on device")
            self._assert_located(env, mid, err.getvalue(), "申请过程出错：OSError: [Errno 28] No space left on device")

    def _assert_located(self, env: "_Env", machine_id: str, stderr: str, line: str) -> None:
        """A converted exception: one line in the machine log, and its traceback on stderr."""
        self.assertIn(line, self._machine_log(env, machine_id))
        self.assertIn("Traceback (most recent call last):", stderr)
        self.assertIn(line.split("：", 1)[1], stderr)  # the exception's last line

    def _break_after_the_claim(self, env: "_Env") -> None:
        """The log line written after a look took a machine (so after its claim) fails, as a full disk would."""
        write = env.deploy.append_log

        def append_log(machine_id: str, source: Any, who: str, message: str) -> None:
            if message.startswith("账号下有一台申请结果未送达的"):
                raise OSError(28, "No space left on device")
            write(machine_id, source, who, message)

        env.deploy.append_log = append_log  # type: ignore[method-assign]

    def test_an_exception_after_a_claim_releases_the_machine_through_the_stop_path(self) -> None:
        for release_works in (True, False):
            with self.subTest(release_works=release_works), tempfile.TemporaryDirectory() as td:
                acct = _OneAccount()
                env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen, unassign_fn=acct.unassign)
                [(mid, session)] = self._g4_machines(env, 1)
                acct.outcomes = {session: [("post_read_timeout", "m-s-given")]}  # assigned, the answer lost
                if not release_works:
                    acct.unassign_error = RuntimeError("unassign refused")
                self._break_after_the_claim(env)
                with contextlib.redirect_stderr(io.StringIO()):
                    env.deploy.run_machine_worker(mid)
                rec = env.deploy.get_record(mid)
                self.assertEqual(acct.unassigned, ["m-s-given"])
                message = rec.failure["message"]
                self.assertTrue(message.startswith("申请过程出错：OSError: [Errno 28] No space left on device（本次申请已占用一台机器，"), message)
                if release_works:
                    self.assertEqual(rec.phase, MachinePhase.alloc_failed)
                    self.assertTrue(message.endswith("已通过停止流程释放机器）"), message)
                else:  # the release's own outcome; the machine still held, so a stop retries it
                    self.assertEqual((rec.phase, rec.endpoint), (MachinePhase.release_failed, "m-s-given"))
                    self.assertIn("释放未完成：unassign(m-s-given) 失败：unassign refused", message)

    def test_an_exception_after_a_stop_keeps_the_stops_reason(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen, unassign_fn=acct.unassign)
            [(mid, session)] = self._g4_machines(env, 1)
            acct.outcomes = {session: [("post_read_timeout", "m-s-given")]}
            self._break_after_the_claim(env)  # the end look takes the machine, then its log line fails
            env.on_wait = lambda _stop, _s: env.deploy.stop_account_machines("a1@example.test")
            with contextlib.redirect_stderr(io.StringIO()):
                env.deploy.run_machine_worker(mid)
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.ended_reason, acct.unassigned), (MachinePhase.ended, "low_balance", ["m-s-given"]))
            self.assertEqual(rec.failure["message"], "申请过程出错：OSError: [Errno 28] No space left on device")

    def test_an_exception_in_a_release_ends_it_as_a_failed_release(self) -> None:
        def remove_local(_p: Path, _n: str) -> None:
            raise PermissionError(13, "Permission denied")

        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), remove_local_fn=remove_local)
            [(mid, _session)] = self._g4_machines(env, 1)
            with contextlib.redirect_stderr(io.StringIO()) as err:
                env.deploy.stop_machine(mid, reason="user_stop", async_run=False)  # its worker never started
            rec = env.deploy.get_record(mid)
            self.assertEqual(
                (rec.phase, rec.release_error), (MachinePhase.release_failed, "释放过程出错：PermissionError: [Errno 13] Permission denied")
            )
            self._assert_located(env, mid, err.getvalue(), "释放过程出错：PermissionError: [Errno 13] Permission denied")

    def test_an_exception_in_the_bootstrap_releases_the_machine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen, unassign_fn=acct.unassign)
            [(mid, session)] = self._g4_machines(env, 1)
            acct.outcomes = {session: [("ok", "m-s-given")]}
            with mock.patch("manager.vm.collect_comfy_bundle_files", side_effect=PermissionError(13, "Permission denied")):
                with contextlib.redirect_stderr(io.StringIO()) as err:
                    env.deploy.run_machine_worker(mid)
            self._assert_located(env, mid, err.getvalue(), "初始化 VM 失败：PermissionError: [Errno 13] Permission denied")
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.ended_reason, acct.unassigned), (MachinePhase.ended, "not_serving", ["m-s-given"]))
            self.assertTrue(rec.failure["message"].startswith("初始化 VM 失败：PermissionError: [Errno 13] Permission denied（"), rec.failure)

    def test_two_allocations_of_one_gpu_that_both_lost_an_answer_each_take_one(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            (m1, s1), (m2, s2) = self._g4_machines(env, 2)
            acct.outcomes = {s1: [("post_read_timeout", "m-s-a")], s2: [("post_read_timeout", "m-s-b")]}
            second_waiting, first_done = threading.Event(), threading.Event()
            second = threading.Thread(target=env.deploy.run_machine_worker, args=(m2,), name="second", daemon=True)

            def on_wait(_stop: threading.Event, _s: float) -> None:
                if threading.current_thread().name == "second":  # until the first has looked again
                    second_waiting.set()
                    first_done.wait(10)
                elif not second_waiting.is_set():  # the first waits: the second starts after m-s-a is there
                    second.start()
                    second_waiting.wait(10)

            env.on_wait = on_wait
            env.deploy.run_machine_worker(m1)  # its look sees m-s-a and m-s-b: it takes m-s-a
            first_done.set()
            second.join(10)
            self.assertFalse(second.is_alive())
            records = [env.deploy.get_record(m) for m in (m1, m2)]
            self.assertEqual([(r.endpoint, r.failure) for r in records], [("m-s-a", None), ("m-s-b", None)])
            self.assertEqual(acct.started, [s1, s2])

    def test_an_allocation_looks_before_its_first_attempt(self) -> None:
        """The second takes the machine the first lost the answer for, instead of asking for another."""
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            (m1, s1), (m2, s2) = self._g4_machines(env, 2)
            acct.outcomes = {s1: [("post_read_timeout", "m-s-a"), ("ok", "m-s-c")], s2: [("ok", "m-s-b")]}
            second_listed = threading.Event()
            second = threading.Thread(target=env.deploy.run_machine_worker, args=(m2,), name="second", daemon=True)
            acct.on_list = lambda: second_listed.set() if threading.current_thread().name == "second" else None

            def on_new(session: str) -> None:
                if session == s1 and not second_listed.is_set():  # the second's snapshot is taken before m-s-a
                    second.start()
                    second_listed.wait(10)

            acct.on_new = on_new
            env.on_wait = lambda _stop, _s: second.join(10) if threading.current_thread().name == "first" else None
            first = threading.Thread(target=env.deploy.run_machine_worker, args=(m1,), name="first", daemon=True)
            first.start()
            first.join(10)
            second.join(10)
            self.assertEqual((env.deploy.get_record(m1).endpoint, env.deploy.get_record(m2).endpoint), ("m-s-c", "m-s-a"))
            self.assertEqual(acct.started, [s1, s1])  # the second never asked

    def test_a_cancelled_allocation_that_could_not_read_the_account_at_its_end_says_so(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            [(mid, session)] = self._g4_machines(env, 1)
            acct.outcomes = {session: [("post_503", None)]}

            def stop_and_lose_the_account(_stop: threading.Event, _s: float) -> None:
                env.deploy.stop_machine(mid, reason="user_stop")
                acct.list_error = ConnectionError("network down")

            env.on_wait = stop_and_lose_the_account
            env.deploy.run_machine_worker(mid)
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.ended_reason), (MachinePhase.ended, "cancelled"))
            self.assertIn("结束时无法查询账号（network down），账号下可能有一台未受管理的机器", rec.failure["message"])

    def test_the_start_snapshot_is_saved_before_the_first_attempt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            acct.live = [ServerAssignment("m-s-before", "G4", "GPU", "STANDARD", "t", "u")]
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            [(mid, session)] = self._g4_machines(env, 1)
            self.assertIsNone(env.store.read()["machines"][mid]["alloc_before_endpoints"])  # none taken yet
            acct.outcomes = {session: [("ok", "m-s-given")]}
            saved: list[Any] = []
            acct.on_new = lambda _s: saved.append(env.store.read()["machines"][mid]["alloc_before_endpoints"])
            env.deploy.run_machine_worker(mid)
            self.assertEqual(saved, [["m-s-before"]])

    def test_a_restart_before_the_first_attempt_looks_at_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            [(mid, _session)] = self._g4_machines(env, 1)  # saved, its worker never ran: no snapshot
            acct = _OneAccount()
            acct.live = [ServerAssignment("m-s-users-own", "G4", "GPU", "STANDARD", "t", "u")]
            again = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            again.deploy.startup_adopt()
            rec = again.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.endpoint, again.adopted), (MachinePhase.alloc_failed, None, []))
            self.assertEqual(rec.failure["message"], "管理器重启时本次申请尚未发起，未申请，请重新部署")

    def test_a_manager_restarting_on_a_waiting_82c8a14_record_takes_the_machine_given_to_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            [(mid, session)] = self._g4_machines(env, 1)
            env.store.update(lambda d: d["machines"][mid].update(
                allocating={"attempt": 4, "next_retry_at": 1_700_000_180.0, "deadline_at": 1_700_007_200.0},
                alloc_pid=None, alloc_before_endpoints=["m-s-before"],
            ))
            acct = _OneAccount()
            acct.live = [ServerAssignment(ep, gpu, "GPU", "STANDARD", "t", "u")
                         for ep, gpu in (("m-s-before", "G4"), ("m-t4", "T4"), ("m-s-given", "G4"))]
            again = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            again.deploy.startup_adopt()
            rec = again.deploy.get_record(mid)
            self.assertEqual((rec.endpoint, again.adopted), ("m-s-given", [(session, "m-s-given")]))
            self.assertNotEqual(rec.phase, MachinePhase.alloc_failed)

    def test_the_reason_of_a_waiting_allocation_reaches_the_machine_view(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            [(mid, session)] = self._g4_machines(env, 1)
            acct.outcomes = {session: [("post_503", None)]}
            seen: list[Any] = []

            def at_the_wait(_stop: threading.Event, _seconds: float) -> None:
                view = next(v for v in env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=lambda _m, _i: (None, None)) if v.id == mid)
                seen.append((view.phase, view.allocating.wait_reason if view.allocating else None))
                env.deploy.stop_machine(mid, reason="user_stop", async_run=False)

            env.on_wait = at_the_wait
            env.deploy.run_machine_worker(mid)
            self.assertEqual(seen, [(MachinePhase.allocating, AllocationWaitReason.no_capacity)])
            self.assertEqual(env.deploy.get_record(mid).ended_reason, "cancelled")

    def test_records_saved_by_82c8a14_load_and_a_record_that_cannot_be_read_is_named(self) -> None:
        # 82c8a14 saved AllocatingView(attempt, next_retry_at, deadline_at) by model_dump(mode="json"), without
        # wait_reason (git show 82c8a14:manager/contract.py, AllocatingView; deploy_models.py to_dict).
        waiting = {"attempt": 4, "next_retry_at": 1_700_000_180.0, "deadline_at": 1_700_007_200.0}
        attempting = {"attempt": 5, "next_retry_at": None, "deadline_at": 1_700_007_200.0}
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            (m1, _s1), (m2, _s2) = self._g4_machines(env, 2)

            def save(doc: dict[str, Any]) -> None:
                doc["machines"][m1]["allocating"] = waiting
                doc["machines"][m2]["allocating"] = attempting

            env.store.update(save)
            again = _Env(Path(td))  # a manager starting on that state file
            self.assertEqual(
                again.deploy.get_record(m1).allocating.model_dump(mode="json"),
                {**waiting, "wait_reason": "no_capacity"},  # the only reason 82c8a14 waited for
            )
            self.assertEqual(again.deploy.get_record(m2).allocating.model_dump(mode="json"), {**attempting, "wait_reason": None})

            env.store.update(lambda d: d["machines"][m2].__setitem__("allocating", {**waiting, "wait_reason": "rain"}))
            with self.assertRaises(PersistedRecordError) as caught:
                _Env(Path(td))
            self.assertIn(f"{env.cfg.state_path} 中的机器记录 {m2} 无法读取：", str(caught.exception))

    def test_a_stop_during_an_allocation_ends_the_record_with_its_own_reason(self) -> None:
        """Every source of a stop while allocating: the user (one machine, or its preset) cancels the request;
        a low balance stops the account's machines as low_balance. With and without a machine found."""
        stops = {
            "user": (lambda env, mid, pid: env.deploy.stop_machine(mid, reason="user_stop"), "cancelled"),
            "preset": (lambda env, mid, pid: env.deploy.stop_preset(pid), "cancelled"),
            "low balance": (lambda env, mid, pid: env.deploy.stop_account_machines("a1@example.test"), "low_balance"),
        }
        for (name, (stop, reason)), found in itertools.product(stops.items(), (False, True)):
            with self.subTest(stop=name, machine_found=found), tempfile.TemporaryDirectory() as td:
                acct = _OneAccount()
                env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen, unassign_fn=acct.unassign)
                [(mid, session)] = self._g4_machines(env, 1)
                pid = env.deploy.get_record(mid).preset_id
                acct.outcomes = {session: [("post_503", "m-s-given" if found else None)]}
                env.on_wait = lambda _stop, _s: stop(env, mid, pid)
                env.deploy.run_machine_worker(mid)
                rec = env.deploy.get_record(mid)
                self.assertEqual((rec.phase, rec.ended_reason), (MachinePhase.ended, reason))
                self.assertEqual(acct.unassigned, ["m-s-given"] if found else [])

    def test_the_machine_a_successful_colab_new_was_given_is_the_one_taken(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen, get_local_fn=acct.get_local)
            [(mid, session)] = self._g4_machines(env, 1)
            acct.outcomes = {session: [("ok", "m-s-mine")]}
            # A machine left by an allocation that already ended appears during the attempt.
            acct.on_new = lambda _s: acct.live.append(ServerAssignment("m-a-left", "G4", "GPU", "STANDARD", "t", "u"))
            env.deploy.run_machine_worker(mid)
            self.assertEqual((env.deploy.get_record(mid).endpoint, env.adopted), ("m-s-mine", [(session, "m-s-mine")]))
            self.assertTrue(any("未接管：m-a-left" in line for line in self._machine_log(env, mid)))

    @staticmethod
    def _machine_log(env: "_Env", machine_id: str) -> list[str]:
        return [line.text for line in env.deploy.logbook(machine_id).read(after=0).lines]

    def test_idle_minutes_are_refused_until_this_deployments_plan_is_on_the_vm(self) -> None:
        answers = iter(['{"written": false, "plan_deployment_id": null}', '{"written": true}'])
        runner = FakeRunner(handler=lambda call: CommandResult(stdout=next(answers))
                            if "idle-minutes" in call.argv[-1] else CommandResult())
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), ssh_runner=runner)
            [(mid, _session)] = self._g4_machines(env, 1)
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=True, assignment=ServerAssignment("m-s-idle", "G4", "GPU", "STANDARD", "t", "u"))
            )
            with self.assertRaises(ApiError) as caught:
                env.deploy.update_idle(mid, 0)
            self.assertEqual(caught.exception.code, ErrorCode.not_running)
            self.assertIn("这台机器上没有本次部署的代理，无法在机器上修改空闲释放时间", str(caught.exception))
            self.assertEqual(env.deploy.get_record(mid).idle_minutes, 30)  # unchanged
            env.deploy.update_idle(mid, 0)
            self.assertEqual(env.deploy.get_record(mid).idle_minutes, 0)
            sent = [c.argv[-1] for c in runner.calls if "idle-minutes" in c.argv[-1]]
            self.assertTrue(all(env.deploy.get_record(mid).deployment_id in cmd for cmd in sent))

    def test_an_endpoint_another_record_holds_is_never_given_to_a_second_record(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            (m1, _s1), (m2, _s2) = self._g4_machines(env, 2)
            taken = ServerAssignment("m-s-taken", "G4", "GPU", "STANDARD", "t", "u")
            env.deploy.apply_allocation_result(m1, allocation.AllocationResult(ok=True, assignment=taken))
            with self.assertRaisesRegex(RuntimeError, f"机器 m-s-taken 已属于记录 {m1}，不能再分给 {m2}"):
                env.deploy.apply_allocation_result(m2, allocation.AllocationResult(ok=True, assignment=taken))
            rec2 = env.deploy.get_record(m2)
            self.assertEqual((rec2.phase, rec2.endpoint), (MachinePhase.allocating, None))  # untouched

    def test_only_a_machine_a_waiting_allocation_could_adopt_is_hidden(self) -> None:
        """The one rule its look uses (allocation.adoptable): not in its snapshot, held by no record, the
        accelerator it asked for. Hidden machines are those; everything else is listed."""
        account = "a1@example.test"
        same = ServerAssignment("m-s-g4", "G4", "GPU", "STANDARD", "t", "u")
        other_gpu = ServerAssignment("m-s-t4", "T4", "GPU", "STANDARD", "t", "u")
        being_released = ServerAssignment("m-s-releasing", "G4", "GPU", "STANDARD", "t", "u")

        with tempfile.TemporaryDirectory() as td:
            acct = _OneAccount()
            env = _Env(Path(td), list_fn=acct.list_fn, popen_fn=acct.popen)
            [(mid, session)] = self._g4_machines(env, 1)
            acct.outcomes = {session: [("post_503", None)]}

            def listed() -> list[str]:
                return [a.endpoint for a in env.accounts.unmanaged_assignments(
                    account, managed_endpoints=set(), hidden=env.deploy.adoptable_by_waiting_allocation)]

            env.accounts.record_facts(account, assignments=[same, other_gpu])
            self.assertEqual(listed(), ["m-s-g4", "m-s-t4"])  # no snapshot yet: it can adopt nothing there
            seen: list[list[str]] = []

            def during_the_wait(_stop: threading.Event, _s: float) -> None:
                # Both appeared after the snapshot (taken on an empty account).
                env.accounts.record_facts(account, assignments=[same, other_gpu, being_released])
                with env.deploy.unmanaged_release(account, being_released.endpoint, being_released):
                    seen.append(listed())  # a machine being released is held: not adoptable, so listed
                seen.append(listed())
                env.deploy.stop_machine(mid, reason="user_stop")

            env.on_wait = during_the_wait
            env.deploy.run_machine_worker(mid)
            self.assertEqual(seen, [["m-s-t4", "m-s-releasing"], ["m-s-t4"]])
            self.assertFalse(env.deploy.adoptable_by_waiting_allocation(account, same))  # the allocation has ended

    def test_a_machine_being_released_is_refused_to_claims_and_to_a_second_release(self) -> None:
        account = "a1@example.test"
        releasing = ServerAssignment("m-s-releasing", "G4", "GPU", "STANDARD", "t", "u")
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            [(mid, _session)] = self._g4_machines(env, 1)
            with env.deploy.unmanaged_release(account, releasing.endpoint, releasing) as facts:
                self.assertEqual(facts, (False, True))  # not managed, not hidden; in the unmanaged list
                self.assertTrue(env.deploy.is_being_released(account, releasing.endpoint))
                with self.assertRaisesRegex(ApiError, "这台机器正在释放"):
                    with env.deploy.unmanaged_release(account, releasing.endpoint, releasing):
                        pass
                with self.assertRaisesRegex(RuntimeError, "已属于记录 正在释放"):
                    env.deploy.apply_allocation_result(mid, allocation.AllocationResult(ok=True, assignment=releasing))
            self.assertFalse(env.deploy.is_being_released(account, releasing.endpoint))

    def test_the_release_mark_is_cleared_when_the_release_raises(self) -> None:
        account = "a1@example.test"
        releasing = ServerAssignment("m-s-releasing", "G4", "GPU", "STANDARD", "t", "u")
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            with self.assertRaisesRegex(OSError, "boom"):
                with env.deploy.unmanaged_release(account, releasing.endpoint, releasing):
                    raise OSError("boom")
            self.assertFalse(env.deploy.is_being_released(account, releasing.endpoint))

    def test_restart_allocating_waits_for_live_pid_and_hides_alloc_window_from_unmanaged(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            a_new = ServerAssignment("m-new", "G4", "GPU", "STANDARD", "t", "u")
            env = _Env(base, list_fn=lambda _p: [a_new])
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="重启测试",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            # An allocating record with no snapshot has made no attempt and can adopt nothing already on the
            # account, so nothing is hidden for it, even registered as a restart registers it (startup_adopt).
            env.accounts.record_facts("a1@example.test", assignments=[a_new])
            with env.deploy._lock:
                env.deploy._adopting.add(mid)
            self.assertIsNone(env.deploy.get_record(mid).alloc_before_endpoints)
            self.assertFalse(env.deploy.adoptable_by_waiting_allocation("a1@example.test", a_new))

            # wait_restarted_allocation waits while PID matches cmdline, then adopts single new machine.
            checks = iter([True, True, False])
            res = allocation.wait_restarted_allocation(
                pid=9999,
                session_name="cm-p1-m1-abc",
                gpu="G4",
                before_endpoints=set(),
                cred_path=env.cfg.account_cred_path("a1@example.test"),
                sessions_path=env.cfg.account_sessions_path("a1@example.test"),
                cancel_event=threading.Event(),
                is_matching_fn=lambda _p, _t: next(checks, False),
                list_fn=lambda _p: [a_new],
                adopt_fn=lambda _p, _n, a: env.adopted.append((_n, a.endpoint)),
                poll_interval_s=0.001,
            )
            self.assertTrue(res.ok)
            self.assertEqual(env.adopted, [("cm-p1-m1-abc", "m-new")])

    def test_routes_snapshot_tracks_lifecycle_and_survives_catalog_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="路由测试",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            self.assertEqual(
                env.deploy.routes().lookup(ModelKind.llm, "qwen3-8b").state, RouteState.not_running
            )

            mid = env.deploy.start_preset(pid)[0]
            self.assertEqual(
                env.deploy.routes().lookup(ModelKind.llm, "qwen3-8b").state, RouteState.allocating
            )

            rec = env.deploy.get_record(mid)
            env.deploy.apply_allocation_result(
                mid,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )
            self.assertEqual(
                env.deploy.routes().lookup(ModelKind.llm, "qwen3-8b").state, RouteState.deploying
            )

            env.deploy.observe_probe(mid, _vm_status(rec.deployment_id, "qwen3-8b-fp8", updated_at=env.clock.now()))
            r_live = env.deploy.routes().lookup(ModelKind.llm, "qwen3-8b")
            self.assertEqual(r_live.state, RouteState.available)
            self.assertTrue(r_live.forwardable)

            # Corrupt models.json and reload -> running route remains available!
            env.cat_path.write_text("{broken", encoding="utf-8")
            env.cat_store.reload()
            env.deploy.refresh_routes()
            self.assertEqual(
                env.deploy.routes().lookup(ModelKind.llm, "qwen3-8b").state, RouteState.available
            )

    def test_startup_adopt_fresh_heartbeat_reuses_without_reexec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            env = _Env(base)
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="接管",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            rec = env.deploy.get_record(mid)
            env.deploy.apply_allocation_result(
                mid,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )

            # Simulate manager restart: SSH check passes, probe returns fresh heartbeat (10s ago).
            fresh_json = json.dumps(
                {
                    "deployment_id": rec.deployment_id,
                    "updated_at": env.clock.now() - 10.0,
                    "phase": "ready",
                    "steps": [],
                    "instances": [
                        {
                            "entry_id": "qwen3-8b-fp8",
                            "port": 8001,
                            "state": "ready",
                            "error": None,
                            "busy": False,
                            "activity": "idle",
                            "view": {},
                        }
                    ],
                    "resources": None,
                    "idle": {"minutes": 30, "idle_seconds": 0.0, "kind": None, "since": None},
                    "error": None,
                    "deterministic": False,
                    "release_reason": None,
                    "release_error": None,
                }
            )
            runner = FakeRunner()
            runner.enqueue(
                CommandResult(returncode=0),  # ssh -O check
                CommandResult(returncode=0, stdout=fresh_json),  # vm.probe
                CommandResult(returncode=0),  # ssh -O forward
            )
            env2 = _Env(base, ssh_runner=runner)
            env2.deploy.startup_adopt()

            self.assertEqual(env2.deploy.get_record(mid).phase, MachinePhase.running)
            self.assertIsNone(env2.deploy.get_record(mid).alert)
            # Zero colab exec / upload calls on fresh restart adoption!
            self.assertEqual(env2.popen_calls, [])

    def test_startup_adopt_stale_heartbeat_marks_task_lost_without_exec(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            env = _Env(base)
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="过期接管",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            rec = env.deploy.get_record(mid)
            env.deploy.apply_allocation_result(
                mid,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )

            stale_json = json.dumps(
                {
                    "deployment_id": rec.deployment_id,
                    "updated_at": env.clock.now() - (HEARTBEAT_STALE_S + 30.0),
                    "phase": "ready",
                    "steps": [],
                    "instances": [],
                    "resources": None,
                    "idle": None,
                    "error": None,
                    "deterministic": False,
                    "release_reason": None,
                    "release_error": None,
                }
            )
            runner = FakeRunner()
            runner.enqueue(
                CommandResult(returncode=0),  # ssh -O check
                CommandResult(returncode=0, stdout=stale_json),  # vm.probe
            )
            env2 = _Env(base, ssh_runner=runner)
            env2.deploy.startup_adopt()

            adopted_rec = env2.deploy.get_record(mid)
            self.assertIsNotNone(adopted_rec.alert)
            assert adopted_rec.alert is not None
            self.assertEqual(adopted_rec.alert.kind, MachineAlert.task_lost)
            self.assertEqual(len(env2.notified), 1)
            self.assertEqual(env2.popen_calls, [])

    def test_reconnect_fresh_list_missing_marks_ended_never_calls_open_master(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            stale_assign = ServerAssignment("m-s-dead", "G4", "GPU", "STANDARD", "t", "u")
            list_calls = 0

            def fresh_empty_list(_p: Path) -> list[ServerAssignment]:
                nonlocal list_calls
                list_calls += 1
                return []  # Fresh Google list shows VM already self-released!

            env = _Env(Path(td), list_fn=fresh_empty_list)
            # 60s monitor cache STILL contains stale_assign!
            env.add_ready_account("a1@example.test", assignments=[])
            pid = env.presets.create(
                PresetDraft(
                    name="重连测试",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=True, assignment=stale_assign)
            )
            # Populate stale 60s cache with stale_assign before reconnect runs.
            env.accounts.record_facts("a1@example.test", assignments=[stale_assign])

            ok = env.deploy.reconnect_machine(mid)
            self.assertFalse(ok)
            self.assertEqual(list_calls, 1)  # Must have called fresh list_assignments()!
            self.assertEqual(env.deploy.get_record(mid).phase, MachinePhase.ended)
            # ZERO SSH open_master calls against dead VM (NB1 / R1-5)!
            self.assertEqual(env.ssh_runner.calls, [])
            # Fresh empty list also handed to accounts.record_facts!
            self.assertEqual(env.accounts.get_facts("a1@example.test").server_assignments, ())

    def test_reconnect_restores_pruned_local_session_via_adopt_before_open_master(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            live_assign = ServerAssignment("m-s-live", "G4", "GPU", "STANDARD", "t-new", "u-new")
            order: list[str] = []

            def fake_adopt(_sp: Path, name: str, assign: ServerAssignment) -> None:
                order.append(f"adopt:{name}:{assign.endpoint}")

            runner = FakeRunner(
                handler=lambda call: (order.append("ssh:" + call.argv[-1]), CommandResult())[1]
            )
            env = _Env(
                Path(td),
                list_fn=lambda _p: [live_assign],
                adopt_fn=fake_adopt,
                get_local_fn=lambda _p, _n: None,  # Simulate colab_cli pruned local record!
                ssh_runner=runner,
            )
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="恢复记录",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=True, assignment=live_assign)
            )

            ok = env.deploy.reconnect_machine(mid)
            self.assertTrue(ok)
            self.assertEqual(len(order), 2)
            self.assertTrue(order[0].startswith("adopt:"))
            self.assertTrue(order[1].endswith(".colab"))

    def test_spend_balance_diff_freeze_and_includes_others(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.add_ready_account("a1@example.test", balance=100.0)
            pid = env.presets.create(
                PresetDraft(
                    name="花费测试",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )
            # While running, an unmanaged machine appears on the same account -> includes_others=True.
            other = ServerAssignment("m-s-unmanaged", "T4", "GPU", "STANDARD", "t", "u")
            env.accounts.record_facts(
                "a1@example.test",
                assignments=[ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u"), other],
            )
            env.deploy.observe_ccu("a1@example.test", CcuSnapshot(92.5, 8.71, 2, ("G4",), ()))
            v_run = env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=_no_extras)[0]
            self.assertIsNotNone(v_run.spend)
            assert v_run.spend is not None
            self.assertAlmostEqual(v_run.spend.value, 7.5)
            self.assertTrue(v_run.spend.includes_others)
            self.assertFalse(v_run.spend.final)

            # Machine disappears -> ended; first ccu after end freezes spend at 100 - 88 = 12.0.
            env.deploy.observe_assignments("a1@example.test", [other])
            env.deploy.observe_ccu("a1@example.test", CcuSnapshot(88.0, 2.0, 1, ("G4",), ()))
            # Subsequent ccu drop (from the other machine) MUST NOT alter frozen spend!
            env.deploy.observe_ccu("a1@example.test", CcuSnapshot(70.0, 2.0, 1, ("G4",), ()))
            v_end = env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=_no_extras)[0]
            assert v_end.spend is not None
            self.assertAlmostEqual(v_end.spend.value, 12.0)
            self.assertTrue(v_end.spend.final)
            self.assertTrue(v_end.spend.includes_others)

    def test_observe_probe_stale_heartbeat_marks_task_lost_without_promoting_or_forwarding(self) -> None:
        """Regression B-2 & NB-7: stale probe marks task_lost once, never promotes or forwards."""
        with tempfile.TemporaryDirectory() as td:
            live_assign = ServerAssignment("m-s-stale", "G4", "GPU", "STANDARD", "t", "u")
            fwd_calls: list[list[str]] = []

            def _handler(call):
                if "-O" in call.argv and "forward" in call.argv:
                    fwd_calls.append(call.argv)
                if "-O" in call.argv and "check" in call.argv:
                    return CommandResult(returncode=1)
                if "cat /content/colab-agent/status.json" in call.argv[-1]:
                    st_doc = {
                        "deployment_id": dep_id_box[0],
                        "updated_at": env.clock.now() - 200.0,
                        "phase": "ready",
                        "steps": [],
                        "instances": [
                            {
                                "entry_id": "qwen3-8b-fp8",
                                "port": 8001,
                                "state": "ready",
                                "error": None,
                                "busy": False,
                                "activity": "idle",
                                "view": {},
                            }
                        ],
                        "resources": None,
                        "idle": {"minutes": 30, "idle_seconds": 0.0, "kind": None, "since": None},
                        "error": None,
                        "deterministic": False,
                        "release_reason": None,
                        "release_error": None,
                    }
                    return CommandResult(returncode=0, stdout=json.dumps(st_doc))
                return CommandResult(returncode=0)

            dep_id_box = [""]
            env = _Env(
                Path(td),
                list_fn=lambda _p: [live_assign],
                get_local_fn=lambda _p, _n: live_assign,
                ssh_runner=FakeRunner(handler=_handler),
            )
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="心跳超时",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            rec = env.deploy.get_record(mid)
            dep_id_box[0] = rec.deployment_id
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=True, assignment=live_assign)
            )

            # 1. Runtime stale probe -> marks task_lost, notifies once, does NOT promote or open forwards.
            stale = _vm_status(rec.deployment_id, "qwen3-8b-fp8", updated_at=env.clock.now() - 150.0)
            env.deploy.observe_probe(mid, stale)
            r1 = env.deploy.get_record(mid)
            self.assertEqual(r1.phase, MachinePhase.deploying)
            self.assertIsNotNone(r1.alert)
            assert r1.alert is not None
            self.assertEqual(r1.alert.kind, MachineAlert.task_lost)
            self.assertEqual(len(env.notified), 1)
            self.assertEqual(fwd_calls, [])

            # 2. Second stale probe -> preserves task_lost, does NOT spam notifications or forward.
            env.deploy.observe_probe(mid, stale)
            self.assertEqual(len(env.notified), 1)
            self.assertEqual(fwd_calls, [])

            # 3. Fresh heartbeat clears task_lost and opens forward -> running (mi.state == ready persisted).
            fresh = _vm_status(rec.deployment_id, "qwen3-8b-fp8", updated_at=env.clock.now())
            env.deploy.observe_probe(mid, fresh)
            r3 = env.deploy.get_record(mid)
            self.assertEqual(r3.phase, MachinePhase.running)
            self.assertIsNone(r3.alert)
            self.assertEqual(len(fwd_calls), 1)

            # 4. Restart adopt on previously-ready machine whose master died AND heartbeat went stale (NB-7):
            #    reconnect_machine(ensure_forwards=False) must NOT open forwards before staleness check!
            fwd_calls.clear()
            env.deploy.startup_adopt()
            self.assertEqual(fwd_calls, [])
            r4 = env.deploy.get_record(mid)
            assert r4.alert is not None
            self.assertEqual(r4.alert.kind, MachineAlert.task_lost)
            # Subsequent stale observe_probe preserves task_lost and still opens zero forwards.
            env.deploy.observe_probe(mid, stale)
            self.assertEqual(fwd_calls, [])
            r5 = env.deploy.get_record(mid)
            assert r5.alert is not None
            self.assertEqual(r5.alert.kind, MachineAlert.task_lost)

    def test_sync_vm_logs_incremental_and_on_failed_transition_with_release_reason(self) -> None:
        """Regression B-3 & NB-6: incremental VM agent/engine log pull, failure pull, release_reason preserved."""
        with tempfile.TemporaryDirectory() as td:
            assign = ServerAssignment("m-s-log", "G4", "GPU", "STANDARD", "t", "u")
            log_chunks = {
                "agent.log": ["[10:00:01] agent booted\n", "[10:00:05] preflight failed\n"],
                "qwen3-8b-fp8.log": ["INFO vllm engine line 1\n", ""],
            }
            call_idx = {"agent.log": 0, "qwen3-8b-fp8.log": 0}
            fail_ssh = [False]

            def _handler(call):
                if fail_ssh[0]:
                    return CommandResult(returncode=255, stderr="master gone")
                cmd = call.argv[-1]
                for fname in ("agent.log", "qwen3-8b-fp8.log"):
                    if fname in cmd:
                        idx = call_idx[fname]
                        chunk = log_chunks[fname][idx] if idx < len(log_chunks[fname]) else ""
                        call_idx[fname] = idx + 1
                        nxt = sum(len(s.encode("utf-8")) for s in log_chunks[fname][: idx + 1])
                        return CommandResult(returncode=0, stdout=json.dumps({"text": chunk, "next": nxt}))
                return CommandResult(returncode=0)

            env = _Env(Path(td), ssh_runner=FakeRunner(handler=_handler))
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="日志测试",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            rec = env.deploy.get_record(mid)
            env.deploy.apply_allocation_result(mid, allocation.AllocationResult(ok=True, assignment=assign))

            # Incremental pull #1 reads agent.log + engine log and updates offsets.
            env.deploy.sync_vm_logs(mid)
            view1 = env.deploy.logbook(mid).read(after=0)
            srcs1 = {(ln.src, ln.tag, ln.text) for ln in view1.lines}
            self.assertIn((LogSource.agent, "agent", "[10:00:01] agent booted"), srcs1)
            self.assertIn((LogSource.engine, "qwen3-8b", "INFO vllm engine line 1"), srcs1)

            # Transition to failed automatically pulls VM logs once AND records release_reason (NB-6).
            failed_st = VmStatus(
                deployment_id=rec.deployment_id,
                updated_at=env.clock.now(),
                phase="failed",
                steps=(),
                instances=(
                    {"entry_id": "qwen3-8b-fp8", "port": 8001, "state": "failed", "error": "OOM", "busy": False, "activity": None, "view": {}},
                ),
                resources=None,
                idle={"minutes": 30, "idle_seconds": 5.0, "kind": "not_serving", "since": env.clock.now() - 5.0},
                error="磁盘不足",
                deterministic=True,
                release_reason="deterministic_failure",
                release_error=None,
            )
            env.deploy.observe_probe(mid, failed_st)
            view2 = env.deploy.logbook(mid).read(after=view1.next)
            self.assertTrue(any("preflight failed" in ln.text for ln in view2.lines))

            # MasterMissing during sync_vm_logs is swallowed cleanly (never raises).
            fail_ssh[0] = True
            env.deploy.sync_vm_logs(mid)

            # When endpoint disappears after VM self-release, ended.reason keeps deterministic_failure (NB-6).
            env.deploy.observe_assignments("a1@example.test", [])
            mv = env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=_no_extras)[0]
            self.assertEqual(mv.phase, MachinePhase.ended)
            assert mv.ended is not None
            self.assertEqual(mv.ended.reason, "deterministic_failure")

    def test_failure_auto_release_at_fixed_deterministic_nondeterministic_zero_and_nb2_spend(self) -> None:
        """Regression B-4 & NB-2: fixed countdown from idle.since, non-det countdown, N=0 -> None, allocating spend=None."""
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.add_ready_account("a1@example.test", balance=100.0)
            pid = env.presets.create(
                PresetDraft(
                    name="失败倒计时",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            # NB-2: while allocating, spend MUST be None.
            self.assertIsNone(env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=_no_extras)[0].spend)

            rec = env.deploy.get_record(mid)
            assign = ServerAssignment("m-s-f1", "G4", "GPU", "STANDARD", "t", "u")
            env.deploy.apply_allocation_result(mid, allocation.AllocationResult(ok=True, assignment=assign))

            t0 = env.clock.now()
            # 1. Deterministic failure with N=30 -> since + 30s; does NOT shift on next heartbeat!
            det1 = VmStatus(
                deployment_id=rec.deployment_id,
                updated_at=t0,
                phase="failed",
                steps=(),
                instances=(),
                resources=None,
                idle={"minutes": 30, "idle_seconds": 0.0, "kind": "not_serving", "since": t0},
                error="显存不足",
                deterministic=True,
                release_reason=None,
                release_error=None,
            )
            env.deploy.observe_probe(mid, det1)
            mv1 = env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=_no_extras)[0]
            assert mv1.failure is not None
            self.assertEqual(mv1.failure.auto_release_at, t0 + 30.0)

            env.clock.advance(15.0)
            det2 = VmStatus(
                deployment_id=rec.deployment_id,
                updated_at=env.clock.now(),
                phase="failed",
                steps=(),
                instances=(),
                resources=None,
                idle={"minutes": 30, "idle_seconds": 15.0, "kind": "not_serving", "since": t0},
                error="显存不足",
                deterministic=True,
                release_reason=None,
                release_error=None,
            )
            env.deploy.observe_probe(mid, det2)
            mv2 = env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=_no_extras)[0]
            assert mv2.failure is not None
            self.assertEqual(mv2.failure.auto_release_at, t0 + 30.0)

            # 2. Non-deterministic failure with N=30 -> since + 1800s (NOT None!).
            nondet = VmStatus(
                deployment_id=rec.deployment_id,
                updated_at=env.clock.now(),
                phase="failed",
                steps=(),
                instances=(),
                resources=None,
                idle={"minutes": 30, "idle_seconds": 15.0, "kind": "not_serving", "since": t0},
                error="下载失败",
                deterministic=False,
                release_reason=None,
                release_error=None,
            )
            env.deploy.observe_probe(mid, nondet)
            mv3 = env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=_no_extras)[0]
            assert mv3.failure is not None
            self.assertEqual(mv3.failure.auto_release_at, t0 + 30 * 60.0)

            # 3. N=0 -> auto_release_at is None.
            n_zero = VmStatus(
                deployment_id=rec.deployment_id,
                updated_at=env.clock.now(),
                phase="failed",
                steps=(),
                instances=(),
                resources=None,
                idle={"minutes": 0, "idle_seconds": None, "kind": None, "since": None},
                error="下载失败",
                deterministic=False,
                release_reason=None,
                release_error=None,
            )
            env.deploy.observe_probe(mid, n_zero)
            mv4 = env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=_no_extras)[0]
            assert mv4.failure is not None
            self.assertIsNone(mv4.failure.auto_release_at)

    def test_an_identity_check_that_times_out_leaves_the_instance_ready_and_retries_at_the_next_probe(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            answers: list[Any] = [TimeoutError("timed out"), True]

            def verify(_sock: Path, _name: str, _max_len: int | None) -> bool:
                answer = answers.pop(0)
                if isinstance(answer, Exception):
                    raise answer
                return answer

            env.deploy._verify_identity = verify
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(name="慢", idle_minutes=30, machines=[PresetMachineDraft(account="a1@example.test", gpu="L4", models=["qwen3-8b-fp8"])])
            )
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=True, assignment=ServerAssignment("m-s-slow", "L4", "GPU", "STANDARD", "t", "u"))
            )
            dep_id = env.deploy.get_record(mid).deployment_id

            env.deploy.observe_probe(mid, _vm_status(dep_id, "qwen3-8b-fp8", updated_at=env.clock.now()))
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.failure, rec.instances[0].state), (MachinePhase.deploying, None, InstanceState.ready))
            self.assertFalse(rec.instances[0].forward_ready)
            lines = [ln.text for ln in env.deploy.logbook(mid).read(after=0).lines]
            self.assertIn("qwen3-8b 的身份核对 5 秒内未应答，暂不转发，下次探测时重试", lines)
            self.assertFalse(any("核对未通过" in ln for ln in lines))  # not reported as a wrong instance

            env.deploy.observe_probe(mid, _vm_status(dep_id, "qwen3-8b-fp8", updated_at=env.clock.now()))
            rec = env.deploy.get_record(mid)
            self.assertTrue(rec.instances[0].forward_ready)
            self.assertEqual(rec.phase, MachinePhase.running)

    def test_phase2_comfyui_identity_view_persistence_and_step_labels(self) -> None:
        import http.server
        from manager.deploy_models import (
            MachineInstanceRecord,
            format_step_label,
            verify_comfyui_identity,
            verify_llm_identity,
        )
        from tests.fixtures.fakes import start_silent_unix_server, start_unix_http_server

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            sock = base / "comfy.sock"
            dep_id = "dep-img-77"
            entry_id = "qwen-image-2.1-uc"
            expected_user_dir = f"/content/comfy-io/{dep_id}/{entry_id}/user"
            served_argv = [
                [
                    "/content/comfy-runtime/venv/bin/python",
                    "/content/comfy-runtime/ComfyUI/main.py",
                    "--user-directory",
                    expected_user_dir,
                ]
            ]

            class _StatsHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *_a):
                    return

                def do_GET(self) -> None:
                    body = json.dumps({"system": {"argv": served_argv[0]}}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            srv = start_unix_http_server(sock, _StatsHandler)
            try:
                self.assertTrue(verify_comfyui_identity(sock, dep_id, entry_id))
                self.assertFalse(verify_comfyui_identity(sock, "dep-other", entry_id))
                served_argv[0] = ["python", "main.py"]
                self.assertFalse(verify_comfyui_identity(sock, dep_id, entry_id))
            finally:
                srv.close()

            # An instance that accepts and never answers is not a mismatch: the check ends at its bound.
            silent = start_silent_unix_server(base / "busy.sock")
            try:
                with self.assertRaises(TimeoutError):
                    verify_comfyui_identity(silent.server.sock_path, dep_id, entry_id, timeout=0.2)
                with self.assertRaises(TimeoutError):
                    verify_llm_identity(silent.server.sock_path, "qwen3-8b", None, timeout=0.2)
            finally:
                silent.close()

            # Backward-compatible load of old Phase 1 MachineInstanceRecord lacking "view".
            legacy = MachineInstanceRecord.from_dict(
                {
                    "index": 0,
                    "entry_id": "qwen3-8b-fp8",
                    "name": "Qwen3-8B",
                    "kind": "llm",
                    "served_name": "qwen3-8b",
                    "port": 8001,
                }
            )
            self.assertIsNone(legacy.view)

            # observe_probe persists raw["view"] and build_machine_views projects compute_backend & images_done.
            verified_comfy: list[tuple[str, str]] = []
            env = _Env(base)
            env.deploy._verify_comfyui_identity = (
                lambda _s, d, e: (verified_comfy.append((d, e)), True)[1]
            )
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="生图",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=[entry_id])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            rec = env.deploy.get_record(mid)
            env.deploy.apply_allocation_result(
                mid,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-img", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )
            env.deploy.observe_probe(
                mid,
                VmStatus(
                    deployment_id=rec.deployment_id,
                    updated_at=env.clock.now(),
                    phase="ready",
                    steps=(
                        {"key": "install:comfyui", "state": "done", "progress": None},
                        {"key": f"convert:{entry_id}", "state": "done", "progress": None},
                        {"key": f"smoke:{entry_id}", "state": "done", "progress": None},
                    ),
                    instances=(
                        {
                            "entry_id": entry_id,
                            "port": 8001,
                            "state": "ready",
                            "error": None,
                            "busy": False,
                            "activity": "空闲",
                            "view": {"compute_backend": "cuda", "images_done": 5, "stuck": False},
                        },
                    ),
                    resources=None,
                    idle=None,
                    error=None,
                    deterministic=False,
                    release_reason=None,
                    release_error=None,
                ),
            )
            self.assertEqual(verified_comfy, [(rec.deployment_id, entry_id)])
            # Reload from persisted JSON store to verify view survived persistence.
            env2 = _Env(base)
            mv = env2.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=_no_extras)[0]
            self.assertEqual(mv.instances[0].compute_backend, "cuda")
            self.assertEqual(mv.instances[0].images_done, 5)
            labels = {s.key: s.label for s in mv.steps}
            self.assertEqual(labels["install:comfyui"], "安装 ComfyUI")
            self.assertIn("转换", labels[f"convert:{entry_id}"])
            self.assertIn("冒烟测试", labels[f"smoke:{entry_id}"])
            self.assertEqual(format_step_label("install:comfyui", {}), "安装 ComfyUI")

    def test_phase2_mixed_preset_orders_vllm_before_comfyui_and_cleanup_handles_ssh_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            calls: list[str] = []
            runner = FakeRunner(
                handler=lambda call: (calls.append(call.argv[-1]), CommandResult(stdout='{"removed": 1}'))[1]
            )
            env = _Env(base, ssh_runner=runner)
            env.add_ready_account("a1@example.test")
            # Draft intentionally puts ComfyUI FIRST and vLLM SECOND.
            pid = env.presets.create(
                PresetDraft(
                    name="混部",
                    idle_minutes=30,
                    machines=[
                        PresetMachineDraft(
                            account="a1@example.test",
                            gpu="G4",
                            models=["qwen-image-2.1-uc", "qwen3-8b-fp8"],
                        )
                    ],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            rec = env.deploy.get_record(mid)
            assert rec.plan is not None
            # Both rec.instances and plan["instances"] must place vLLM (8001) before ComfyUI (8002).
            self.assertEqual([i.entry_id for i in rec.instances], ["qwen3-8b-fp8", "qwen-image-2.1-uc"])
            self.assertEqual([i.port for i in rec.instances], [8001, 8002])
            self.assertEqual(
                [i["entry_id"] for i in rec.plan["instances"]],
                ["qwen3-8b-fp8", "qwen-image-2.1-uc"],
            )

            env.deploy.apply_allocation_result(
                mid,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-mix", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )
            env.deploy.cleanup_smoke_outputs(mid, "qwen-image-2.1", "consolesmoke_abcd1234")
            self.assertTrue(any("consolesmoke_abcd1234" in c and rec.deployment_id in c for c in calls))

            # SSH failure during cleanup must be logged and swallowed (never raises).
            runner._handler = lambda _c: CommandResult(returncode=255, stderr="master down")
            env.deploy.cleanup_smoke_outputs(mid, "qwen-image-2.1", "consolesmoke_abcd1234")
            log_view = env.deploy.logbook(mid).read(after=0)
            self.assertTrue(any("清理冒烟产物失败" in l.text for l in log_view.lines))

    def test_concurrent_sync_vm_logs_serialized_no_duplicate_lines(self) -> None:
        """Regression C16-2: per-machine lock serializes sync_vm_logs without holding self._lock."""
        with tempfile.TemporaryDirectory() as td:
            assign = ServerAssignment("m-s-conc", "G4", "GPU", "STANDARD", "t", "u")
            remote_files = {
                "agent.log": b"[10:00:01] line A\n[10:00:02] line B\n[10:00:03] line C\n",
                "qwen3-8b-fp8.log": b"",
            }
            guard = threading.Lock()
            in_ssh = 0
            max_in_ssh = 0
            first_entered = threading.Event()
            overlap_detected = threading.Event()
            release_first = threading.Event()

            def _handler(call):
                nonlocal in_ssh, max_in_ssh
                tokens = shlex.split(call.argv[-1])
                fname = Path(tokens[-3]).name
                off = int(tokens[-2])
                data = remote_files[fname]
                if fname == "agent.log":
                    with guard:
                        in_ssh += 1
                        if in_ssh > max_in_ssh:
                            max_in_ssh = in_ssh
                        if in_ssh > 1:
                            overlap_detected.set()
                        is_first = not first_entered.is_set()
                        if is_first:
                            first_entered.set()
                    try:
                        if is_first:
                            release_first.wait(timeout=2.0)
                    finally:
                        with guard:
                            in_ssh -= 1
                chunk = data[off:]
                return CommandResult(
                    returncode=0,
                    stdout=json.dumps({"text": chunk.decode("utf-8"), "next": off + len(chunk)}),
                )

            env = _Env(Path(td), ssh_runner=FakeRunner(handler=_handler))
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="并发日志",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=True, assignment=assign)
            )

            started_count = 0
            all_contenders_started = threading.Event()

            def _contender() -> None:
                nonlocal started_count
                with guard:
                    started_count += 1
                    if started_count == 2:
                        all_contenders_started.set()
                env.deploy.sync_vm_logs(mid)

            t1 = threading.Thread(target=env.deploy.sync_vm_logs, args=(mid,))
            t2 = threading.Thread(target=_contender)
            t3 = threading.Thread(target=_contender)
            try:
                t1.start()
                self.assertTrue(first_entered.wait(timeout=2.0))

                # Holding per-machine log lock during SSH I/O must NOT block DeployManager._lock readers.
                self.assertEqual(env.deploy.get_record(mid).endpoint, "m-s-conc")

                t2.start()
                t3.start()
                self.assertTrue(all_contenders_started.wait(timeout=2.0))
                overlap = overlap_detected.wait(timeout=0.05)
            finally:
                release_first.set()
                for t in (t1, t2, t3):
                    if t.is_alive():
                        t.join(timeout=2.0)

            lines = [ln.text for ln in env.deploy.logbook(mid).read(after=0).lines]
            self.assertEqual(lines, ["[10:00:01] line A", "[10:00:02] line B", "[10:00:03] line C"])
            self.assertFalse(overlap)
            self.assertEqual(max_in_ssh, 1)
            self.assertEqual(
                env.deploy.get_record(mid).log_offsets.get("agent.log"),
                len(remote_files["agent.log"]),
            )

    def test_monitor_skips_bootstrapping_and_connect_lock_serializes_open_master(self) -> None:
        """Regression C16-3: Monitor skips bootstrapping VM and _connect_locks serializes open_master."""
        with tempfile.TemporaryDirectory() as td:
            live_assign = ServerAssignment("m-s-boot", "G4", "GPU", "STANDARD", "t", "u")
            list_count = 0
            reconnect_list_calls = 0
            reconnect_past_list = threading.Event()

            def _list_fn(_p: Path) -> list[ServerAssignment]:
                nonlocal list_count, reconnect_list_calls
                list_count += 1
                if list_count == 1:
                    return []  # allocation before-snapshot
                if list_count == 2:
                    return [live_assign]  # allocation after-snapshot
                reconnect_list_calls += 1
                reconnect_past_list.set()
                return [live_assign]

            guard = threading.Lock()
            active_open_master = 0
            max_open_master = 0
            bootstrap_in_open_master = threading.Event()
            open_master_overlap = threading.Event()
            release_open_master = threading.Event()
            fail_open_master = [False]

            def _ssh_handler(call):
                nonlocal active_open_master, max_open_master
                if "-M" in call.argv:
                    with guard:
                        active_open_master += 1
                        if active_open_master > max_open_master:
                            max_open_master = active_open_master
                        if active_open_master > 1:
                            open_master_overlap.set()
                        is_first = not bootstrap_in_open_master.is_set()
                        if is_first:
                            bootstrap_in_open_master.set()
                    try:
                        if is_first:
                            release_open_master.wait(timeout=2.0)
                        if fail_open_master[0]:
                            return CommandResult(returncode=255, stderr="open_master failed")
                        return CommandResult(returncode=0)
                    finally:
                        with guard:
                            active_open_master -= 1
                return env.agent_status(call) or fresh_vm_answer(call)

            env = _Env(
                Path(td),
                list_fn=_list_fn,
                get_local_fn=lambda _p, _n: live_assign,
                ssh_runner=FakeRunner(handler=_ssh_handler),
            )
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(
                    name="建连互斥",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            mid = env.deploy.start_preset(pid)[0]

            probe_calls: list[str] = []

            def _missing_probe(_s, target):
                probe_calls.append(target.machine_id)
                raise MasterMissing("master not open yet")

            mon = Monitor(
                config=env.cfg,
                accounts=env.accounts,
                deploy=env.deploy,
                ssh=env.ssh,
                clock_fn=env.clock.now,
                list_fn=_list_fn,
                probe_fn=_missing_probe,
                notify_fn=lambda _t, _b: None,
                async_release=False,
            )

            t_worker = threading.Thread(target=env.deploy.run_machine_worker, args=(mid,))
            t_reconn = threading.Thread(
                target=env.deploy.reconnect_machine,
                args=(mid,),
                kwargs={"ensure_forwards": False},
            )
            try:
                t_worker.start()
                self.assertTrue(bootstrap_in_open_master.wait(timeout=2.0))

                # During bootstrap, endpoint & deploying are visible, yet Monitor MUST skip probing/reconnecting.
                rec_mid = env.deploy.get_record(mid)
                self.assertEqual(rec_mid.phase, MachinePhase.deploying)
                self.assertEqual(rec_mid.endpoint, "m-s-boot")
                self.assertTrue(env.deploy.is_bootstrapping(mid))
                mon._poll_probes()
                self.assertEqual(probe_calls, [])
                self.assertEqual(reconnect_list_calls, 0)
                self.assertIsNone(env.deploy.get_record(mid).alert)

                # Even if reconnect_machine is invoked concurrently, _connect_locks serializes open_master.
                t_reconn.start()
                self.assertTrue(reconnect_past_list.wait(timeout=2.0))
                overlap = open_master_overlap.wait(timeout=0.05)
            finally:
                release_open_master.set()
                for t in (t_worker, t_reconn):
                    if t.is_alive():
                        t.join(timeout=2.0)

            self.assertFalse(overlap)
            self.assertEqual(max_open_master, 1)
            self.assertFalse(open_master_overlap.is_set())
            self.assertFalse(env.deploy.is_bootstrapping(mid))

            # After bootstrap completes, Monitor resumes normal probing.
            mon._poll_probes()
            self.assertEqual(probe_calls, [mid])

            # Failure during _bootstrap_vm also clears _bootstrapping in finally:. No agent runs, so the
            # machine takes the stop path (this test's server list still shows it: release unconfirmed).
            fail_open_master[0] = True
            env.deploy._bootstrap_vm(mid)
            self.assertFalse(env.deploy.is_bootstrapping(mid))
            rec = env.deploy.get_record(mid)
            self.assertEqual(rec.phase, MachinePhase.release_failed)
            self.assertIn("初始化 VM 失败：", rec.failure["message"])
            self.assertIn("open_master failed", rec.failure["message"])
            # The text says what the release did, from its own result: here it was not confirmed.
            self.assertIn(f"释放未完成：{rec.release_error}", rec.failure["message"])
            self.assertNotIn("已通过停止流程释放机器", rec.failure["message"])
            self.assertFalse(rec.failure["deterministic"])

    def test_ended_at_all_five_terminal_paths_and_clear_ended_machines(self) -> None:
        """ST-2: all 5 terminal transitions stamp ended_at; clear_ended cleans files & skips disk write at 0."""
        from manager.deploy_models import MachineRecord

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            env = _Env(base, list_fn=lambda _p: [])
            env.add_ready_account("a1@example.test")
            env.add_ready_account("a2@example.test")

            # 1. Cancelled allocation -> ended + ended_at
            m_cancel_ids, pid_c = env.deploy.start_deploy(
                PresetDraft(
                    name="临时取消",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            self.assertIsNone(pid_c)
            m_cancel = m_cancel_ids[0]
            self.assertTrue(m_cancel.startswith("adhoc-m1-"))
            # Verify ad-hoc socket paths stay well within MAX_UNIX_SOCKET_BYTES (100B).
            self.assertLessEqual(len(str(env.cfg.master_socket(m_cancel)).encode("utf-8")), 100)
            self.assertLessEqual(len(str(env.cfg.forward_socket(m_cancel, 0)).encode("utf-8")), 100)
            env.clock.advance(10.0)
            t_cancel = env.clock.now()
            env.deploy.apply_allocation_result(
                m_cancel, allocation.AllocationResult(ok=False, cancelled=True)
            )
            rec_cancel = env.deploy.get_record(m_cancel)
            self.assertIsNone(rec_cancel.preset_id)
            self.assertEqual(rec_cancel.ended_at, t_cancel)
            # Persistence round-trip preserves preset_id=None (never "None") and ended_at.
            rt = MachineRecord.from_dict(rec_cancel.to_dict())
            self.assertIsNone(rt.preset_id)
            self.assertEqual(rt.ended_at, t_cancel)

            # 2. Allocation failure -> alloc_failed + ended_at
            m_af = env.deploy.start_deploy(
                PresetDraft(
                    name="临时申请失败",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )[0][0]
            env.clock.advance(10.0)
            t_af = env.clock.now()
            env.deploy.apply_allocation_result(
                m_af, allocation.AllocationResult(ok=False, error="412")
            )
            self.assertEqual(env.deploy.get_record(m_af).phase, MachinePhase.alloc_failed)
            self.assertEqual(env.deploy.get_record(m_af).ended_at, t_af)

            # 3. observe_assignments disappearance -> ended + ended_at
            m_obs = env.deploy.start_deploy(
                PresetDraft(
                    name="临时自释放",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )[0][0]
            env.deploy.apply_allocation_result(
                m_obs,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-obs", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )
            env.clock.advance(15.0)
            t_obs = env.clock.now()
            env.deploy.observe_assignments("a1@example.test", [])
            self.assertEqual(env.deploy.get_record(m_obs).ended_at, t_obs)

            # 4. reconnect_machine missing endpoint -> ended + ended_at
            m_rec = env.deploy.start_deploy(
                PresetDraft(
                    name="临时重连失踪",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )[0][0]
            env.deploy.apply_allocation_result(
                m_rec,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-rec", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )
            env.clock.advance(15.0)
            t_rec = env.clock.now()
            self.assertFalse(env.deploy.reconnect_machine(m_rec))
            self.assertEqual(env.deploy.get_record(m_rec).ended_at, t_rec)

            # 5. stop_machine -> ended + ended_at
            m_stop = env.deploy.start_deploy(
                PresetDraft(
                    name="临时手停",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )[0][0]
            env.deploy.apply_allocation_result(
                m_stop,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-stop", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )
            env.clock.advance(15.0)
            t_stop = env.clock.now()
            env.deploy.stop_machine(m_stop, reason="user_stop", async_run=False)
            self.assertEqual(env.deploy.get_record(m_stop).ended_at, t_stop)

            # Keep 1 active machine + create log/.log.1/.exec.log files for m_stop.
            m_live = env.deploy.start_deploy(
                PresetDraft(
                    name="活跃机",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a2@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )[0][0]
            env.deploy.append_log(m_stop, LogSource.local, "本机", "hello")
            p_log = env.cfg.machine_log_path(m_stop)
            p_bak = p_log.with_suffix(".log.1")
            p_exec = env.cfg.logs_dir / f"{m_stop}.exec.log"
            p_bak.write_text("rotated\n", encoding="utf-8")
            p_exec.write_text("exec\n", encoding="utf-8")

            cleared = env.deploy.clear_ended_machines()
            self.assertEqual(cleared, 5)
            self.assertEqual([r.id for r in env.deploy.list_records()], [m_live])
            self.assertFalse(p_log.exists())
            self.assertFalse(p_bak.exists())
            self.assertFalse(p_exec.exists())

            # Second clear when 0 terminal machines exist returns 0 AND skips store.update write.
            writes = 0
            orig_update = env.store.update

            def _counting_update(fn):
                nonlocal writes
                writes += 1
                return orig_update(fn)

            env.store.update = _counting_update  # type: ignore[method-assign]
            self.assertEqual(env.deploy.clear_ended_machines(), 0)
            self.assertEqual(writes, 0)

    def test_start_deploy_four_branches_and_atomic_rollback(self) -> None:
        """ST-2: POST /api/deploy 4 branches and single JsonStore.update atomicity."""
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.add_ready_account("a1@example.test")
            env.add_ready_account("a2@example.test")

            pid_dual = env.presets.create(
                PresetDraft(
                    name="双机模板",
                    idle_minutes=30,
                    machines=[
                        PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3.8-27b-uc-1m"]),
                        PresetMachineDraft(account="a2@example.test", gpu="G4", models=["qwen3-8b-fp8"]),
                    ],
                )
            )
            # Branch 1 (unmodified partial redeploy — Decision #9).
            mids_1, bound_1 = env.deploy.start_deploy(
                env.presets.get(pid_dual).to_draft(), source_preset_id=pid_dual, update_preset=False
            )
            self.assertEqual(bound_1, pid_dual)
            self.assertEqual(len(mids_1), 2)
            env.deploy.apply_allocation_result(
                mids_1[1], allocation.AllocationResult(ok=False, error="412")
            )
            mids_patch, bound_patch = env.deploy.start_deploy(
                env.presets.get(pid_dual).to_draft(), source_preset_id=pid_dual, update_preset=False
            )
            self.assertEqual(bound_patch, pid_dual)
            self.assertEqual(len(mids_patch), 1)
            self.assertEqual(env.deploy.get_record(mids_patch[0]).index, 1)

            # All machines running -> unmodified Branch 1 raises 409 preset_busy.
            with self.assertRaises(ApiError) as ctx_busy:
                env.deploy.start_deploy(
                    env.presets.get(pid_dual).to_draft(), source_preset_id=pid_dual, update_preset=False
                )
            self.assertEqual(ctx_busy.exception.code, ErrorCode.preset_busy)

            # Branch 3 with busy preset -> 409 preset_busy, preset NOT mutated.
            tweaked_img = PresetDraft(
                name="双机模板（改图）",
                idle_minutes=60,
                machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen-image-2.1-uc"])],
            )
            with self.assertRaises(ApiError) as ctx_b3_busy:
                env.deploy.start_deploy(tweaked_img, source_preset_id=pid_dual, update_preset=True)
            self.assertEqual(ctx_b3_busy.exception.code, ErrorCode.preset_busy)
            self.assertEqual(env.presets.get(pid_dual).name, "双机模板")

            # Branch 2 (tweaked template, update_preset=False) -> ad-hoc deploy, does NOT mutate or lock template!
            pid_tpl = env.presets.create(
                PresetDraft(
                    name="空白参考模板",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="L4", models=["qwen3-8b-fp8"])],
                )
            )
            mids_adhoc, bound_adhoc = env.deploy.start_deploy(
                tweaked_img, source_preset_id=pid_tpl, update_preset=False
            )
            self.assertIsNone(bound_adhoc)
            self.assertIsNone(env.deploy.get_record(mids_adhoc[0]).preset_id)
            self.assertFalse(env.deploy.has_non_terminal_for_preset(pid_tpl))
            self.assertEqual(env.presets.get(pid_tpl).name, "空白参考模板")

            # Branch 3 fit failure -> 409 deploy_refused without mutating idle preset.
            over_vram = PresetDraft(
                name="爆显存",
                idle_minutes=30,
                machines=[
                    PresetMachineDraft(
                        account="a1@example.test",
                        gpu="L4",
                        models=["qwen3.8-27b-official-1m"],
                    )
                ],
            )
            with self.assertRaises(ApiError) as ctx_over:
                env.deploy.start_deploy(over_vram, source_preset_id=pid_tpl, update_preset=True)
            self.assertEqual(ctx_over.exception.code, ErrorCode.deploy_refused)
            self.assertEqual(env.presets.get(pid_tpl).name, "空白参考模板")

            # Branch 3 atomic rollback when JsonStore.update fails on disk: neither preset nor memory mutates.
            valid_off = PresetDraft(
                name="官方27B模板",
                idle_minutes=15,
                machines=[
                    PresetMachineDraft(
                        account="a2@example.test",
                        gpu="G4",
                        models=["qwen3.8-27b-official-1m"],
                    )
                ],
            )
            orig_update = env.store.update
            records_before = len(env.deploy.list_records())

            def _fail_update(_fn):
                raise OSError("simulated disk full")

            env.store.update = _fail_update  # type: ignore[method-assign]
            with self.assertRaises(OSError):
                env.deploy.start_deploy(valid_off, source_preset_id=pid_tpl, update_preset=True)
            env.store.update = orig_update  # type: ignore[method-assign]
            self.assertEqual(env.presets.get(pid_tpl).name, "空白参考模板")
            self.assertEqual(len(env.deploy.list_records()), records_before)

            # Branch 3 success: single JsonStore.update commits both preset and machine atomically.
            store_calls = 0

            def _count_update(fn):
                nonlocal store_calls
                store_calls += 1
                return orig_update(fn)

            env.store.update = _count_update  # type: ignore[method-assign]
            mids_b3, bound_b3 = env.deploy.start_deploy(
                valid_off, source_preset_id=pid_tpl, update_preset=True
            )
            env.store.update = orig_update  # type: ignore[method-assign]
            self.assertEqual(store_calls, 1)
            self.assertEqual(bound_b3, pid_tpl)
            self.assertEqual(env.presets.get(pid_tpl).name, "官方27B模板")
            self.assertEqual(env.deploy.get_record(mids_b3[0]).preset_id, pid_tpl)

            # Branch 4b (source_preset_id=None, update_preset=True) creates preset + binds machine in 1 store.update.
            env.deploy.stop_machine(mids_b3[0], async_run=False)
            store_calls = 0
            env.store.update = _count_update  # type: ignore[method-assign]
            mids_b4, bound_b4 = env.deploy.start_deploy(
                PresetDraft(
                    name="空白另存预设",
                    idle_minutes=30,
                    machines=[
                        PresetMachineDraft(
                            account="a2@example.test",
                            gpu="G4",
                            models=["qwen3.8-27b-official-1m"],
                        )
                    ],
                ),
                source_preset_id=None,
                update_preset=True,
            )
            env.store.update = orig_update  # type: ignore[method-assign]
            self.assertEqual(store_calls, 1)
            self.assertIsNotNone(bound_b4)
            assert bound_b4 is not None
            self.assertEqual(env.presets.get(bound_b4).name, "空白另存预设")
            self.assertEqual(env.deploy.get_record(mids_b4[0]).preset_id, bound_b4)

            # Missing source_preset_id -> 404 not_found.
            with self.assertRaises(ApiError) as ctx_404:
                env.deploy.start_deploy(valid_off, source_preset_id="p-missing", update_preset=False)
            self.assertEqual(ctx_404.exception.code, ErrorCode.not_found)

    def test_b1_stored_plan_that_cannot_be_bundled_fails_before_upload_and_is_released(self) -> None:
        for idle_minutes in (30, 0):
            with self.subTest(idle_minutes=idle_minutes), tempfile.TemporaryDirectory() as td:
                lock_held_during_release: list[bool] = []
                unassigned: list[str] = []
                env_ref: list[_Env] = []

                def unassign_fn(_p: Path, endpoint: str) -> None:
                    # The release makes network calls: _lock must not be held by this thread then.
                    lock = env_ref[0].deploy._lock
                    probe = threading.Thread(target=lambda: lock_held_during_release.append(not _try_lock(lock)))
                    probe.start()
                    probe.join()
                    unassigned.append(endpoint)

                env = _Env(Path(td), unassign_fn=unassign_fn)
                env_ref.append(env)
                env.add_ready_account("a1@example.test")
                pid = env.presets.create(
                    PresetDraft(
                        name="旧计划",
                        idle_minutes=idle_minutes,
                        machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["minimax-h3"])],
                    )
                )
                mid = env.deploy.start_preset(pid)[0]
                env.deploy.apply_allocation_result(
                    mid, allocation.AllocationResult(ok=True, assignment=ServerAssignment("m-s-old", "G4", "GPU", "STANDARD", "t", "u"))
                )
                # A plan stored before the upgrade names the package that was renamed since.
                with env.deploy._lock:
                    args = env.deploy._machines[mid].plan["instances"][0]["entry"]["engine_args"]
                    args["custom_nodes"] = [{"name": "h3_router", "source": "comfy_assets/custom_nodes/h3_router"}]

                env.deploy._bootstrap_vm(mid)

                rec = env.deploy.get_record(mid)
                # Nothing opened, nothing uploaded (the stop path only asks a master to exit, if any).
                self.assertEqual([c.argv for c in env.ssh_runner.calls if c.argv[-3:-1] != ["-O", "exit"]], [])
                self.assertEqual(env.popen_calls, [])
                self.assertTrue(rec.failure["deterministic"])
                self.assertIn("该部署由旧版本发起，内置节点已变更，请重新部署", rec.failure["message"])
                self.assertIn("h3_router", rec.failure["message"])
                if idle_minutes == 0:
                    self.assertEqual(rec.phase, MachinePhase.failed)  # no automatic release of any kind
                    self.assertEqual(unassigned, [])
                else:
                    self.assertEqual(rec.phase, MachinePhase.ended)
                    self.assertEqual(rec.ended_reason, "deterministic_failure")
                    self.assertEqual(unassigned, ["m-s-old"])
                    self.assertEqual(lock_held_during_release, [False])

    def test_bootstrap_records_uploaded_workflow_hashes_even_when_empty(self) -> None:
        """{} marks a machine deployed by this version (no bundled workflow); None marks an older one."""
        for model_id, expected in (
            ("qwen3-8b-fp8", {}),
            ("qwen-image-2.1-uc", {"qwen_image_auto_api.json": hashlib.sha256(
                (Path(__file__).resolve().parents[2] / "comfy_assets" / "workflows" / "qwen_image_auto_api.json").read_bytes()
            ).hexdigest()}),
        ):
            with self.subTest(model=model_id), tempfile.TemporaryDirectory() as td:
                env = _Env(Path(td))
                env.add_ready_account("a1@example.test")
                pid = env.presets.create(
                    PresetDraft(name="哈希", idle_minutes=30, machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=[model_id])])
                )
                mid = env.deploy.start_preset(pid)[0]
                env.deploy.apply_allocation_result(
                    mid, allocation.AllocationResult(ok=True, assignment=ServerAssignment("m-s-h", "G4", "GPU", "STANDARD", "t", "u"))
                )
                self.assertIsNone(env.deploy.get_record(mid).workflow_sha256)
                env.deploy._bootstrap_vm(mid)
                rec = env.deploy.get_record(mid)
                self.assertEqual(rec.workflow_sha256, expected)
                self.assertEqual(len(env.popen_calls), 1)  # the agent still starts
                self.assertEqual(env.store.read()["machines"][mid]["workflow_sha256"], expected)  # persisted

    def test_bootstrap_repeats_a_launch_until_its_agent_runs_and_fails_loudly_when_it_never_does(self) -> None:
        for shows_on, idle_minutes in ((2, 30), (None, 30), (None, 0)):
            with self.subTest(shows_on=shows_on, idle=idle_minutes), tempfile.TemporaryDirectory() as td:
                launches: list[int] = []
                unassigned: list[str] = []

                def popen(argv: list[str], **_kw: Any) -> _FakePopen:
                    if "exec" not in argv:
                        return _FakePopen(rc=0)
                    launches.append(50001 + len(launches))
                    return _FakePopen(pid=launches[-1], block_on=threading.Event())  # alive, its agent never sent

                def ssh(call: Any) -> CommandResult:
                    if shows_on is not None and len(launches) >= shows_on:
                        return env.agent_status(call) or fresh_vm_answer(call)
                    if "cat /content/colab-agent/status.json" in call.argv[-1]:
                        return CommandResult(returncode=1, stderr="cat: /content/colab-agent/status.json: No such file or directory")
                    return fresh_vm_answer(call)

                env = _Env(
                    Path(td),
                    popen_fn=popen,
                    ssh_runner=FakeRunner(handler=ssh),
                    unassign_fn=lambda _p, endpoint: unassigned.append(endpoint),
                )
                env.add_ready_account("a1@example.test")
                pid = env.presets.create(
                    PresetDraft(name="启动", idle_minutes=idle_minutes, machines=[PresetMachineDraft(account="a1@example.test", gpu="L4", models=["qwen3-8b-fp8"])])
                )
                mid = env.deploy.start_preset(pid)[0]
                env.deploy.apply_allocation_result(
                    mid, allocation.AllocationResult(ok=True, assignment=ServerAssignment("m-s-launch", "L4", "GPU", "STANDARD", "t", "u"))
                )
                env.deploy._bootstrap_vm(mid)

                rec = env.deploy.get_record(mid)
                lines = [ln.text for ln in env.deploy.logbook(mid).read(after=0).lines]
                if shows_on is not None:
                    self.assertEqual(rec.phase, MachinePhase.deploying)
                    self.assertEqual(rec.exec_pid, launches[-1])  # the launch the stop path will end
                    self.assertEqual(len(launches), shows_on)
                    self.assertIn("远端 agent 已运行（第 2 次启动）", lines)
                    self.assertEqual(unassigned, [])
                    continue
                self.assertEqual(len(launches), 3)
                if idle_minutes == 0:  # no automatic release of any kind
                    self.assertEqual(rec.phase, MachinePhase.failed)
                    self.assertEqual(unassigned, [])
                    self.assertIn("空闲释放为 0，机器保留并持续计费，请手动停止", rec.failure["message"])
                else:  # released under the agent's own name for a deployment that will not serve
                    self.assertEqual((rec.phase, rec.ended_reason), (MachinePhase.ended, "not_serving"))
                    self.assertEqual(unassigned, ["m-s-launch"])
                    self.assertIn("已通过停止流程释放机器", rec.failure["message"])
                self.assertIn("远端 agent 3 次启动均未运行", rec.failure["message"])
                self.assertIn("No such file or directory", rec.failure["message"])
                self.assertFalse(rec.failure["deterministic"])  # a lost connection is not deterministic

    def test_a_lost_ssh_master_during_the_launch_wait_is_reopened_and_the_running_agent_found(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            masters: list[list[str]] = []
            probes: list[int] = []

            def ssh(call: Any) -> CommandResult:
                if "-M" in call.argv:
                    masters.append(call.argv)
                    return CommandResult()
                if "cat /content/colab-agent/status.json" in call.argv[-1]:
                    probes.append(len(masters))
                    if len(masters) < 2:  # the bootstrap's master dropped right after the launch
                        return CommandResult(returncode=255, stderr="Control socket connect: No such file or directory")
                    return env.agent_status(call) or fresh_vm_answer(call)
                return fresh_vm_answer(call)

            env = _Env(Path(td), ssh_runner=FakeRunner(handler=ssh))
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(name="断线", idle_minutes=30, machines=[PresetMachineDraft(account="a1@example.test", gpu="L4", models=["qwen3-8b-fp8"])])
            )
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=True, assignment=ServerAssignment("m-s-drop", "L4", "GPU", "STANDARD", "t", "u"))
            )
            env.deploy._bootstrap_vm(mid)

            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.failure), (MachinePhase.deploying, None))
            self.assertEqual(len([c for c in env.popen_calls if "exec" in c]), 1)  # no second launch
            self.assertEqual((len(masters), probes), (2, [1, 2]))  # reopened as the bootstrap opened it
            lines = [ln.text for ln in env.deploy.logbook(mid).read(after=0).lines]
            self.assertIn("远端 agent 已运行（第 1 次启动）", lines)

    def test_asset_less_comfyui_model_is_offered_no_entry_reason_once_forwardable(self) -> None:
        def strip_assets(d: dict) -> None:
            for m in d["models"]:
                if m["id"] == "qwen-image-2.1-uc":
                    m["engine_args"].pop("custom_nodes")
                    m["engine_args"].pop("workflows")

        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), catalog_mutate=strip_assets)
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(name="无工作流", idle_minutes=30, machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen-image-2.1-uc"])])
            )
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=True, assignment=ServerAssignment("m-s-n", "G4", "GPU", "STANDARD", "t", "u"))
            )
            env.deploy._bootstrap_vm(mid)
            self.assertEqual(env.deploy.get_record(mid).workflow_sha256, {})
            local = LocalComfy(store=JsonStore(Path(td) / "local_comfy.json"), catalog_store=env.cat_store, project_root=env.cfg.project_root, runtime=PcRuntime())
            service = GenerateService(deploy=env.deploy, project_root=env.cfg.project_root, local=local)

            def generate_reason() -> str | None:
                return env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=lambda r, i: (service.instance_action(r, i), None))[0].instances[0].generate.reason

            self.assertEqual(generate_reason(), not_ready_text(RouteState.deploying))  # still deploying: not "old"
            with env.deploy._lock:
                m = env.deploy._machines[mid]
                m.phase = MachinePhase.running
                m.instances[0].state = InstanceState.ready
                m.instances[0].forward_ready = True
                m.instances[0].sock_path = str(Path(td) / "fwd.sock")
            env.deploy.refresh_routes()
            self.assertEqual(generate_reason(), NO_ENTRY_WORKFLOW)
            view = env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=lambda r, i: (service.instance_action(r, i), None))[0]
            self.assertEqual(view.label, "机器 1 · G4 · a***")

    def test_route_publication_is_observed_inside_the_lock_in_order(self) -> None:
        seen: list[tuple[bool, Any]] = []
        env_ref: list[_Env] = []

        def observe(snap: Any) -> None:
            held = []
            if env_ref:
                probe = threading.Thread(target=lambda: held.append(not _try_lock(env_ref[0].deploy._lock)))
                probe.start()
                probe.join()
            seen.append((held == [True], snap))

        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.deploy.observe_routes(observe)
            env_ref.append(env)
            seen.clear()
            env.add_ready_account("a1@example.test")
            pid = env.presets.create(
                PresetDraft(name="发布", idle_minutes=30, machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen-image-2.1-uc"])])
            )
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid, allocation.AllocationResult(ok=True, assignment=ServerAssignment("m-s-p", "G4", "GPU", "STANDARD", "t", "u"))
            )
            self.assertTrue(seen)
            self.assertTrue(all(held for held, _ in seen))  # every publication observed under the lock
            # A publication from a caller that holds no lock (refresh after a catalog write, startup).
            seen.clear()
            snap = env.deploy.refresh_routes()
            self.assertEqual([(held, s is snap) for held, s in seen], [(True, True)])
            self.assertIs(env.deploy.routes(), snap)

    def test_phase3_bootstrap_vm_bundles_comfy_custom_nodes_and_workflows_via_extra_files(self) -> None:
        import io
        import tarfile

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            uploaded_tars: list[bytes] = []

            def _handler(call):
                if isinstance(call.input_data, bytes):
                    uploaded_tars.append(call.input_data)
                return env.agent_status(call) or fresh_vm_answer(call)

            env = _Env(base, ssh_runner=FakeRunner(handler=_handler))
            env.add_ready_account("a1@example.test", balance=100.0)
            pid = env.presets.create(
                PresetDraft(
                    name="H3视频",
                    idle_minutes=30,
                    machines=[
                        PresetMachineDraft(account="a1@example.test", gpu="G4", models=["minimax-h3"])
                    ],
                )
            )
            mid = env.deploy.start_preset(pid)[0]
            env.deploy.apply_allocation_result(
                mid,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-h3", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )
            env.deploy._bootstrap_vm(mid)
            self.assertEqual(len(uploaded_tars), 1)
            with tarfile.open(fileobj=io.BytesIO(uploaded_tars[0]), mode="r") as tf:
                names = set(tf.getnames())
            self.assertIn("agent/engines/comfy_assets.py", names)
            self.assertIn("comfy_assets/.manifest.json", names)
            self.assertIn("comfy_assets/custom_nodes/colab_routers/__init__.py", names)
            self.assertIn("comfy_assets/custom_nodes/colab_routers/h3.py", names)
            self.assertIn("comfy_assets/workflows/h3_auto_api.json", names)



class TestTakeOver(unittest.TestCase):
    """deploy.take_over (the locked step a take-over's claim runs) and what every bootstrap now does first: write a
    taken machine's session record, retry a busy SSH session slot, and clear another deployment's leftovers."""

    ACCOUNT = "a1@example.test"
    A100 = ServerAssignment("m-s-web-a100", "A100", "GPU", "STANDARD", "tok", "https://p.example.test")
    FIGURE = GpuSpec(id="A100", vram_gib=80.0, disk_gib=230.04, disk_estimated=False)
    FACTS = TakeoverFacts(gpu_name="NVIDIA A100-SXM4-80GB", vram_total_gib=80.0, vram_used_gib=0.0,
                          ram_total_gib=167.0, disk_total_gib=235.62, disk_free_gib=230.04, inspected_at=1_700_000_000.0)

    def _env(self, td: str, **kw: Any) -> _Env:
        env = _Env(Path(td), **kw)
        env.add_ready_account(self.ACCOUNT, assignments=[self.A100])
        return env

    def _draft(self, models: tuple[str, ...] = ("qwen3.8-27b-uc-1m",), idle: int = 30) -> PresetDraft:
        return PresetDraft(name="网页 A100", idle_minutes=idle,
                           machines=[PresetMachineDraft(account=self.ACCOUNT, gpu="A100", models=list(models))])

    def _take(self, env: _Env, **draft: Any) -> str:
        return env.deploy.take_over(self._draft(**draft), Taken(self.A100, self.FIGURE, self.FACTS))

    @staticmethod
    def _verbs(env: _Env) -> list[str]:
        """The SSH commands in order: open (the master), clear (the leftover step), upload, or other."""
        out = []
        for c in env.ssh_runner.calls:
            cmd = c.argv[-1]
            if "-M" in c.argv:
                out.append("open")
            elif "/content/colab-agent/plan.json" in cmd and "/proc/locks" in cmd:
                out.append("clear")
            elif isinstance(c.input_data, bytes):
                out.append("upload")
        return out

    def test_a_take_over_starts_a_deploying_record_on_the_measured_figure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._env(td)
            mid = self._take(env)  # 65 GB: refused on the catalog's A100 (40), allowed on the measured 80
            rec = env.deploy.get_record(mid)
            self.assertTrue(mid.startswith("adhoc-m1-"))
            self.assertEqual(
                (rec.phase, rec.endpoint, rec.preset_id, rec.preset_name, rec.gpu, rec.takeover),
                (MachinePhase.deploying, "m-s-web-a100", None, "网页 A100", "A100", self.FACTS),
            )
            self.assertEqual((rec.alloc_pid, rec.alloc_before_endpoints, rec.allocating), (None, None, None))
            self.assertEqual(rec.plan["gpu"], {"id": "A100", "vram_gib": 80.0})
            self.assertTrue(env.deploy.is_bootstrapping(mid))  # the monitor leaves it to its bootstrap
            [view] = env.deploy.build_machine_views(switch_fn=_any_switch, extras_fn=lambda _r, _i: (None, None))
            self.assertEqual(view.takeover.model_dump(), {"gpu_name": "NVIDIA A100-SXM4-80GB", "vram_gib": 80.0,
                                                          "ram_gib": 167.0, "disk_free_gib": 230.04,
                                                          "inspected_at": 1_700_000_000.0})
            self.assertEqual(MachineRecord.from_dict(rec.to_dict()).takeover, self.FACTS)  # persisted

            env.deploy._bootstrap_vm(mid, adopt=self.A100)
            self.assertEqual(env.adopted, [(rec.session_name, "m-s-web-a100")])  # its session record, first
            self.assertEqual(self._verbs(env)[:3], ["open", "clear", "upload"])
            self.assertEqual(env.deploy.get_record(mid).phase, MachinePhase.deploying)
            self.assertFalse(env.deploy.is_bootstrapping(mid))

    def test_a_take_over_of_a_model_another_machine_serves_is_numbered(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._env(td)
            env.deploy.start_deploy(PresetDraft(name="另一台", idle_minutes=30, machines=[  # the same model, allocated
                PresetMachineDraft(account=self.ACCOUNT, gpu="G4", models=["qwen3.8-27b-uc-1m"])]))
            rec = env.deploy.get_record(self._take(env))
            self.assertEqual((rec.instances[0].served_name, rec.plan["instances"][0]["served_name"]),
                             ("qwen3.8-27b-2", "qwen3.8-27b-2"))

    def test_a_machine_that_is_no_longer_unmanaged_is_refused(self) -> None:
        cases = {
            "gone": lambda env: env.accounts.record_facts(self.ACCOUNT, assignments=[]),
            "taken already": lambda env: self._take(env),
            "held by an ended record": lambda env: self._ended_holder(env),
        }
        texts = {"gone": "不在未受管理机器列表中", "taken already": "不在未受管理机器列表中",
                 "held by an ended record": "这台机器已属于机器记录 "}
        for what, arrange in cases.items():
            with self.subTest(what), tempfile.TemporaryDirectory() as td:
                env = self._env(td)
                arrange(env)
                before = env.deploy.list_records()
                with self.assertRaises(ApiError) as caught:
                    self._take(env)
                self.assertEqual(caught.exception.code, ErrorCode.not_unmanaged)
                self.assertIn(texts[what], caught.exception.message)
                self.assertEqual(len(env.deploy.list_records()), len(before))

    def _ended_holder(self, env: _Env) -> None:
        mid = self._take(env)
        with env.deploy._lock:
            m = env.deploy._machines[mid]
            env.deploy._mark_terminal_locked(m, MachinePhase.ended, ended_reason="user_stop")

    def test_a_take_over_is_refused_while_the_machine_is_being_released(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._env(td)
            with env.deploy.unmanaged_release(self.ACCOUNT, self.A100.endpoint, self.A100):
                with self.assertRaises(ApiError) as caught:
                    self._take(env)
            self.assertEqual((caught.exception.code, caught.exception.message),
                             (ErrorCode.not_unmanaged, "这台机器正在释放：m-s-web-a100"))
            self.assertEqual(env.deploy.list_records(), [])

    def test_a_machine_a_waiting_allocation_could_adopt_is_not_taken_over(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._env(td)
            env.accounts.record_facts(self.ACCOUNT, assignments=[], ccu=CcuSnapshot(100.0, 0.0, 0, ("A100",), ()))
            pid = env.presets.create(PresetDraft(name="等 A100", idle_minutes=30, machines=[
                PresetMachineDraft(account=self.ACCOUNT, gpu="A100", models=["qwen3-8b-fp8"])]))
            [waiting] = env.deploy.start_preset(pid)
            with env.deploy._lock:  # its snapshot taken on the empty account; the web machine came after
                env.deploy._machines[waiting].alloc_before_endpoints = []
                env.deploy._adopting.add(waiting)
            env.accounts.record_facts(self.ACCOUNT, assignments=[self.A100])
            with self.assertRaisesRegex(ApiError, "不在未受管理机器列表中"):
                self._take(env)

    def test_the_fit_still_refuses_on_the_measured_figure_and_the_account(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._env(td)
            with self.assertRaises(ApiError) as caught:  # two 27B models need more than 80 GB
                self._take(env, models=("qwen3.8-27b-uc-1m", "qwen3.8-27b-official-1m"))
            self.assertEqual(caught.exception.code, ErrorCode.deploy_refused)
            self.assertIn("显存", caught.exception.message)
            self.assertFalse(caught.exception.details["ok"])
            env.accounts.record_facts(self.ACCOUNT, ccu=CcuSnapshot(5.0, 0.0, 1, ("G4",), ()))
            with self.assertRaisesRegex(ApiError, "余额") as caught:
                self._take(env)
            self.assertEqual(env.deploy.list_records(), [])

    def test_a_taken_over_machine_counts_once_in_the_overlap_flag(self) -> None:
        other = ServerAssignment("m-s-other", "T4", "GPU", "STANDARD", "tok", "https://p.example.test")
        for listed, overlap in (([self.A100], False), ([self.A100, other], True)):
            with self.subTest(listed=len(listed)), tempfile.TemporaryDirectory() as td:
                env = self._env(td)
                env.accounts.record_facts(self.ACCOUNT, assignments=listed)
                self.assertEqual(env.deploy.get_record(self._take(env)).includes_others, overlap)

    def test_the_leftover_step_clears_another_deployment_and_a_foreign_agent_fails_the_bootstrap(self) -> None:
        answers = {
            "cleared": '{"result": "cleared", "removed": ["agent.log", "plan.json"]}',
            "foreign_agent": '{"result": "foreign_agent", "pid": 812}',
        }
        for result, answer in answers.items():
            with self.subTest(result), tempfile.TemporaryDirectory() as td:
                def ssh(call: Any, answer: str = answer) -> CommandResult:
                    cmd = call.argv[-1]
                    if "/content/colab-agent/plan.json" in cmd and "/proc/locks" in cmd:
                        return CommandResult(stdout=answer + "\n")
                    return env.agent_status(call) or fresh_vm_answer(call)

                env = self._env(td, ssh_runner=FakeRunner(handler=ssh))
                mid = self._take(env)
                env.deploy._bootstrap_vm(mid, adopt=self.A100)
                rec = env.deploy.get_record(mid)
                if result == "cleared":
                    self.assertEqual(self._verbs(env)[:3], ["open", "clear", "upload"])
                    self.assertIn("已清除 VM 上另一个部署留下的代理目录内容：['agent.log', 'plan.json']",
                                  TestDeploy._machine_log(env, mid))
                else:
                    self.assertEqual(self._verbs(env), ["open", "clear"])  # nothing uploaded
                    self.assertEqual(
                        rec.failure["message"],
                        "初始化 VM 失败：VM 上有另一个部署的代理正在运行（pid 812），未部署"
                        "（本次部署的代理未启动，已通过停止流程释放机器）",
                    )
                    self.assertEqual(rec.phase, MachinePhase.ended)  # released: idle release is 30

    def test_a_foreign_agent_with_idle_release_off_keeps_the_machine_and_says_what_was_found(self) -> None:
        def ssh(call: Any) -> CommandResult:
            cmd = call.argv[-1]
            if "/content/colab-agent/plan.json" in cmd and "/proc/locks" in cmd:
                return CommandResult(stdout='{"result": "foreign_agent", "pid": 812}\n')
            return env.agent_status(call) or fresh_vm_answer(call)

        with tempfile.TemporaryDirectory() as td:
            env = self._env(td, ssh_runner=FakeRunner(handler=ssh))
            mid = self._take(env, idle=0)
            env.deploy._bootstrap_vm(mid, adopt=self.A100)
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.failure["message"]), (
                MachinePhase.failed,
                "初始化 VM 失败：VM 上有另一个部署的代理正在运行（pid 812），未部署"
                "（本次部署的代理未启动；空闲释放为 0，机器保留并持续计费，请手动停止）",
            ))

    def _busy_env(self, td: str, refusals: list[str]) -> _Env:
        """A VM whose master opens only after `refusals` (stderr each) have been answered."""
        left = list(refusals)

        def ssh(call: Any) -> CommandResult:
            if "-M" in call.argv and left:
                return CommandResult(returncode=255, stderr=left.pop(0))
            return env.agent_status(call) or fresh_vm_answer(call)

        env = self._env(td, ssh_runner=FakeRunner(handler=ssh))
        return env

    def test_the_bootstrap_retries_a_busy_slot_within_its_bound(self) -> None:
        busy = recorded_new("ssh_busy")[1] + "Connection closed by UNKNOWN port 65535\n"
        with tempfile.TemporaryDirectory() as td:
            env = self._busy_env(td, [busy, busy])
            mid = self._take(env)
            env.deploy._bootstrap_vm(mid, adopt=self.A100)
            self.assertEqual(self._verbs(env)[:5], ["open", "open", "open", "clear", "upload"])
            waits = [x for x in TestDeploy._machine_log(env, mid) if x.startswith("这台机器的 SSH 会话仍被占用，5 秒后重试")]
            self.assertEqual(len(waits), 2)
            self.assertEqual(env.deploy.get_record(mid).phase, MachinePhase.deploying)

    def test_the_bootstrap_fails_after_the_bound(self) -> None:
        limit = recorded_new("ssh_session_limit")[1]
        with tempfile.TemporaryDirectory() as td:
            env = self._busy_env(td, [limit] * 100)
            mid = self._take(env)
            started = env.clock.now()
            env.deploy._bootstrap_vm(mid, adopt=self.A100)
            rec = env.deploy.get_record(mid)
            self.assertEqual(self._verbs(env), ["open"] * 13)  # at 0, 5, ..., 60 s
            self.assertEqual(env.clock.now() - started, 60.0)
            self.assertIn("[colab] SSH session limit reached (HTTP 429)", rec.failure["message"])
            self.assertEqual(rec.phase, MachinePhase.ended)

    def test_another_ssh_error_is_not_retried(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = self._busy_env(td, ["kex_exchange_identification: Connection closed by remote host\n"])
            mid = self._take(env)
            env.deploy._bootstrap_vm(mid, adopt=self.A100)
            self.assertEqual(self._verbs(env), ["open"])
            self.assertIn("kex_exchange_identification", env.deploy.get_record(mid).failure["message"])


if __name__ == "__main__":
    unittest.main()
