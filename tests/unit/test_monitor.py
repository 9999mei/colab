"""Unit tests for manager/monitor.py (cadence, low-balance latch, unmanaged, auth errors — 6 tests)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from manager import allocation
from manager.accounts import AccountManager
from manager.catalog import CatalogStore
from manager.colab_lib import AuthExpiredError, CcuSnapshot, ServerAssignment
from manager.contract import (
    AuthStatus,
    MachineAlert,
    MachinePhase,
    PresetDraft,
    PresetMachineDraft,
    ThresholdAction,
)
from manager.deploy import DeployManager
from manager.monitor import CCU_INTERVAL_S, LIST_INTERVAL_S, Monitor, PROBE_INTERVAL_S
from manager.oauth import OAuthManager
from manager.presets import PresetManager
from manager.ssh_link import MasterMissing, SshLink
from manager.store import JsonStore
from manager.vm import VmStatus
from tests.fixtures.catalog import PROJECT_ROOT, write_catalog_copy
from tests.fixtures.fakes import FakeClock, FakeRunner, make_test_config


def _setup(td: Path, *, list_fn=None, unassign_fn=None):
    cfg = make_test_config(td)
    cat_store = CatalogStore(write_catalog_copy(td / "models.json"), PROJECT_ROOT)
    cat_store.reload()
    store = JsonStore(cfg.state_path, dict)
    clock = FakeClock(start=1_700_000_000.0)
    accounts = AccountManager(cfg, store, OAuthManager(clock_fn=clock.monotonic), clock_fn=clock.now)
    presets = PresetManager(store)
    ssh = SshLink(FakeRunner())
    deploy = DeployManager(
        config=cfg,
        store=store,
        catalog_store=cat_store,
        accounts=accounts,
        presets=presets,
        ssh=ssh,
        clock_fn=clock.now,
        list_fn=list_fn or (lambda _p: []),
        unassign_fn=unassign_fn or (lambda _p, _ep: None),
        verify_identity_fn=lambda _s, _n, _m: True,
        spawn_workers=False,
    )
    # Seed one account + one deploying machine.
    cred = cfg.account_cred_path("a1@example.test")
    cred.parent.mkdir(parents=True, exist_ok=True)
    cred.write_text('{"type":"authorized_user"}', encoding="utf-8")
    store.update(
        lambda d: d.setdefault("accounts", {}).__setitem__(
            "a1@example.test", {"email": "a1@example.test", "threshold": 20.0, "action": "remind"}
        )
    )
    accounts.record_facts(
        "a1@example.test",
        ccu=CcuSnapshot(100.0, 0.0, 0, ("G4",), ()),
        assignments=[],
    )
    pid = presets.create(
        PresetDraft(
            name="监控测试",
            idle_minutes=30,
            machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
        )
    )
    mid = deploy.start_preset(pid)[0]
    deploy.apply_allocation_result(
        mid,
        allocation.AllocationResult(
            ok=True, assignment=ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")
        ),
    )
    return cfg, clock, accounts, deploy, ssh, mid


def _ready_status(dep_id: str, now: float) -> VmStatus:
    return VmStatus(
        deployment_id=dep_id,
        updated_at=now,
        phase="ready",
        steps=(),
        instances=(
            {
                "entry_id": "qwen3-8b-fp8",
                "port": 8001,
                "state": "ready",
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


class TestMonitor(unittest.TestCase):
    def test_cadence_5s_probe_30s_ccu_60s_list(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg, clock, accounts, deploy, ssh, mid = _setup(Path(td))
            rec = deploy.get_record(mid)
            counts = {"ccu": 0, "list": 0, "probe": 0}
            live = [ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")]

            mon = Monitor(
                config=cfg,
                accounts=accounts,
                deploy=deploy,
                ssh=ssh,
                clock_fn=clock.now,
                ccu_fn=lambda _p: (counts.__setitem__("ccu", counts["ccu"] + 1), CcuSnapshot(90.0, 8.7, 1, ("G4",), ()))[1],
                list_fn=lambda _p: (counts.__setitem__("list", counts["list"] + 1), live)[1],
                probe_fn=lambda _s, _t: (counts.__setitem__("probe", counts["probe"] + 1), _ready_status(rec.deployment_id, clock.now()))[1],
                notify_fn=lambda _t, _b: None,
                async_release=False,
            )
            mon.tick()  # t=0 -> all three run once
            self.assertEqual(counts, {"ccu": 1, "list": 1, "probe": 1})

            clock.advance(PROBE_INTERVAL_S)  # t=5s -> only probe
            mon.tick()
            self.assertEqual(counts, {"ccu": 1, "list": 1, "probe": 2})

            clock.advance(CCU_INTERVAL_S - PROBE_INTERVAL_S)  # t=30s -> probe + ccu
            mon.tick()
            self.assertEqual(counts, {"ccu": 2, "list": 1, "probe": 3})

            clock.advance(LIST_INTERVAL_S - CCU_INTERVAL_S)  # t=60s -> probe + ccu + list
            mon.tick()
            self.assertEqual(counts, {"ccu": 3, "list": 2, "probe": 4})

    def test_low_balance_remind_triggers_once_per_crossing_and_resets_above_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg, clock, accounts, deploy, ssh, mid = _setup(Path(td))
            rec = deploy.get_record(mid)
            notifs: list[tuple[str, str]] = []
            balances = iter([18.0, 15.0, 25.0, 12.0])
            live = [ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")]

            mon = Monitor(
                config=cfg,
                accounts=accounts,
                deploy=deploy,
                ssh=ssh,
                clock_fn=clock.now,
                ccu_fn=lambda _p: CcuSnapshot(next(balances), 8.7, 1, ("G4",), ()),
                list_fn=lambda _p: live,
                probe_fn=lambda _s, _t: _ready_status(rec.deployment_id, clock.now()),
                notify_fn=lambda t, b: notifs.append((t, b)),
                async_release=False,
            )
            mon.tick()  # 18 < 20 -> triggers 1st notification
            self.assertEqual(len(notifs), 1)

            clock.advance(CCU_INTERVAL_S)
            mon.tick()  # 15 < 20 (still below) -> MUST NOT re-notify
            self.assertEqual(len(notifs), 1)

            clock.advance(CCU_INTERVAL_S)
            mon.tick()  # 25 >= 20 -> resets latch
            self.assertEqual(len(notifs), 1)

            clock.advance(CCU_INTERVAL_S)
            mon.tick()  # 12 < 20 (new crossing!) -> triggers 2nd notification
            self.assertEqual(len(notifs), 2)

    def test_low_balance_release_stops_account_machines_once_per_crossing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            unassigned: list[str] = []
            cfg, clock, accounts, deploy, ssh, mid = _setup(
                Path(td),
                list_fn=lambda _p: [],
                unassign_fn=lambda _p, ep: unassigned.append(ep),
            )
            accounts.update_threshold("a1@example.test", threshold=20.0, action=ThresholdAction.release)
            rec = deploy.get_record(mid)
            notifs: list[tuple[str, str]] = []
            live = [ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")]

            mon = Monitor(
                config=cfg,
                accounts=accounts,
                deploy=deploy,
                ssh=ssh,
                clock_fn=clock.now,
                ccu_fn=lambda _p: CcuSnapshot(9.0, 8.7, 1, ("G4",), ()),
                list_fn=lambda _p: [] if unassigned else live,
                probe_fn=lambda _s, _t: _ready_status(rec.deployment_id, clock.now()),
                notify_fn=lambda t, b: notifs.append((t, b)),
                async_release=False,
            )
            mon.tick()
            self.assertEqual(unassigned, ["m-s-1"])
            self.assertEqual(deploy.get_record(mid).phase, MachinePhase.ended)
            self.assertEqual(len(notifs), 1)

            clock.advance(CCU_INTERVAL_S)
            mon.tick()
            self.assertEqual(len(notifs), 1)

    def test_unmanaged_detection_excludes_managed_and_alloc_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg, clock, accounts, deploy, ssh, mid = _setup(Path(td))
            rec = deploy.get_record(mid)
            m_ep = ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")
            u_ep = ServerAssignment("m-s-orphan", "T4", "GPU", "STANDARD", "t", "u")

            mon = Monitor(
                config=cfg,
                accounts=accounts,
                deploy=deploy,
                ssh=ssh,
                clock_fn=clock.now,
                ccu_fn=lambda _p: CcuSnapshot(50.0, 8.7, 2, ("G4", "T4"), ()),
                list_fn=lambda _p: [m_ep, u_ep],
                probe_fn=lambda _s, _t: _ready_status(rec.deployment_id, clock.now()),
                notify_fn=lambda _t, _b: None,
                async_release=False,
            )
            mon.tick()
            unmanaged = accounts.unmanaged_assignments(
                "a1@example.test",
                managed_endpoints=deploy.managed_endpoints_by_account().get("a1@example.test", set()),
                in_alloc_window=deploy.is_in_allocation_window,
            )
            self.assertEqual([u.endpoint for u in unmanaged], ["m-s-orphan"])

    def test_auth_expired_sets_status_unknown_and_never_marks_ended(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg, clock, accounts, deploy, ssh, mid = _setup(Path(td))
            rec = deploy.get_record(mid)

            def raise_auth(_p: Path):
                raise AuthExpiredError("token revoked")

            mon = Monitor(
                config=cfg,
                accounts=accounts,
                deploy=deploy,
                ssh=ssh,
                clock_fn=clock.now,
                ccu_fn=raise_auth,
                list_fn=raise_auth,
                probe_fn=lambda _s, _t: _ready_status(rec.deployment_id, clock.now()),
                notify_fn=lambda _t, _b: None,
                async_release=False,
            )
            mon.tick()
            self.assertEqual(accounts.get_facts("a1@example.test").auth, AuthStatus.reauth_required)
            after = deploy.get_record(mid)
            self.assertNotEqual(after.phase, MachinePhase.ended)
            self.assertIsNotNone(after.alert)
            assert after.alert is not None
            self.assertEqual(after.alert.kind, MachineAlert.status_unknown)

    def test_probe_master_missing_triggers_reconnect_and_api_error_does_not_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            list_calls = 0

            def flaky_list(_p: Path):
                nonlocal list_calls
                list_calls += 1
                raise RuntimeError("transient network error")

            cfg, clock, accounts, deploy, ssh, mid = _setup(Path(td), list_fn=flaky_list)
            mon = Monitor(
                config=cfg,
                accounts=accounts,
                deploy=deploy,
                ssh=ssh,
                clock_fn=clock.now,
                ccu_fn=lambda _p: CcuSnapshot(50.0, 8.7, 1, ("G4",), ()),
                list_fn=flaky_list,
                probe_fn=lambda _s, _t: (_ for _ in ()).throw(MasterMissing("gone")),
                notify_fn=lambda _t, _b: None,
                async_release=False,
            )
            mon.tick()
            self.assertGreaterEqual(list_calls, 2)  # list poll + reconnect precheck fresh list
            after = deploy.get_record(mid)
            self.assertNotEqual(after.phase, MachinePhase.ended)
            self.assertIsNotNone(after.alert)
            assert after.alert is not None
            self.assertEqual(after.alert.kind, MachineAlert.forward_reconnecting)


if __name__ == "__main__":
    unittest.main()
