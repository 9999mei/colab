"""Unit tests for manager/release.py (stop_machine ordering, idempotency, unassign_endpoint — 9 tests)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from manager import allocation, release
from manager.accounts import AccountManager
from manager.catalog import CatalogStore
from manager.colab_lib import CcuSnapshot, ServerAssignment
from manager.contract import ApiError, ErrorCode, MachinePhase, PresetDraft, PresetMachineDraft
from manager.deploy import DeployManager
from manager.oauth import OAuthManager
from manager.presets import PresetManager
from manager.ssh_link import MachineSshTarget, SshLink
from manager.store import JsonStore
from tests.fixtures.catalog import PROJECT_ROOT, write_catalog_copy
from tests.fixtures.fakes import CommandResult, FakeClock, FakeRunner, make_test_config


def _target(base: Path) -> MachineSshTarget:
    cred = base / "a.json"
    cred.write_text("{}", encoding="utf-8")
    return MachineSshTarget(
        machine_id="p1-m1",
        session_name="cm-p1-m1-deadbeef",
        master_socket=base / "p1-m1.sock",
        colab_bin=base / "fake-colab",
        ssh_bin=base / "fake-ssh",
        cred_path=cred,
        sessions_path=base / "a.sessions.json",
    )


class TestRelease(unittest.TestCase):
    def test_stop_machine_idempotent_when_already_ended(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg = make_test_config(base)
            cat_store = CatalogStore(write_catalog_copy(base / "models.json"), PROJECT_ROOT)
            cat_store.reload()
            store = JsonStore(cfg.state_path, dict)
            clock = FakeClock()
            accounts = AccountManager(cfg, store, OAuthManager(clock_fn=clock.monotonic), clock_fn=clock.now)
            presets = PresetManager(store)
            unassign_calls: list[str] = []

            cred = cfg.account_cred_path("a1@example.test")
            cred.parent.mkdir(parents=True, exist_ok=True)
            cred.write_text('{"type":"authorized_user"}', encoding="utf-8")
            store.update(
                lambda d: d.setdefault("accounts", {}).__setitem__(
                    "a1@example.test", {"email": "a1@example.test", "threshold": 5.0, "action": "remind"}
                )
            )
            accounts.record_facts(
                "a1@example.test",
                ccu=CcuSnapshot(50.0, 0.0, 0, ("G4",), ()),
                assignments=[],
            )
            pid = presets.create(
                PresetDraft(
                    name="p",
                    idle_minutes=30,
                    machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=["qwen3-8b-fp8"])],
                )
            )
            dep = DeployManager(
                config=cfg,
                store=store,
                catalog_store=cat_store,
                accounts=accounts,
                presets=presets,
                ssh=SshLink(FakeRunner()),
                clock_fn=clock.now,
                list_fn=lambda _p: [],
                unassign_fn=lambda _p, ep: unassign_calls.append(ep),
                spawn_workers=False,
            )
            mid = dep.start_preset(pid)[0]
            dep.apply_allocation_result(
                mid,
                allocation.AllocationResult(
                    ok=True, assignment=ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")
                ),
            )
            dep.stop_machine(mid)
            self.assertEqual(dep.get_record(mid).phase, MachinePhase.ended)
            self.assertEqual(unassign_calls, ["m-s-1"])
            # Second stop is a clean idempotent no-op.
            dep.stop_machine(mid)
            self.assertEqual(unassign_calls, ["m-s-1"])

    def test_stop_machine_order_stops_master_and_reconnect_before_removing_local_session(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = _target(base)
            events: list[str] = []
            runner = FakeRunner(
                handler=lambda call: (events.append("ssh_exit"), CommandResult())[1]
            )
            res = release.stop_machine(
                session_name=target.session_name,
                endpoint="m-s-1",
                exec_pid=4242,
                cred_path=target.cred_path,
                sessions_path=target.sessions_path,
                ssh_target=target,
                forward_sockets=[base / "fwd0.sock"],
                ssh=SshLink(runner),
                stop_worker_and_reconnect=lambda: events.append("stop_reconnect"),
                terminate_fn=lambda _p, _t, **_kw: (events.append("kill_exec"), True)[1],
                unassign_fn=lambda _p, ep: events.append(f"unassign:{ep}"),
                list_fn=lambda _p: (events.append("confirm_list"), [])[1],
                remove_local_fn=lambda _p, name: events.append(f"remove_local:{name}"),
            )
            self.assertTrue(res.ok)
            self.assertTrue(res.local_removed)
            self.assertEqual(
                events,
                [
                    "stop_reconnect",
                    "kill_exec",
                    "ssh_exit",
                    "unassign:m-s-1",
                    "confirm_list",
                    f"remove_local:{target.session_name}",
                ],
            )

    def test_stop_machine_unassign_failure_marks_release_failed_and_keeps_local_session(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = _target(base)
            removed: list[str] = []

            def boom(_p: Path, _ep: str) -> None:
                raise RuntimeError("502 Bad Gateway")

            res = release.stop_machine(
                session_name=target.session_name,
                endpoint="m-s-1",
                exec_pid=None,
                cred_path=target.cred_path,
                sessions_path=target.sessions_path,
                ssh_target=target,
                forward_sockets=[],
                ssh=SshLink(FakeRunner()),
                stop_worker_and_reconnect=lambda: None,
                unassign_fn=boom,
                list_fn=lambda _p: [],
                remove_local_fn=lambda _p, name: removed.append(name),
            )
            self.assertFalse(res.ok)
            self.assertFalse(res.local_removed)
            self.assertEqual(removed, [])
            self.assertIn("502", res.error or "")

    def test_stop_machine_confirms_disappearance_via_fresh_list_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = _target(base)
            still_there = [ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")]
            # unassign returns ok, but fresh list_assignments STILL shows m-s-1 -> MUST fail!
            res = release.stop_machine(
                session_name=target.session_name,
                endpoint="m-s-1",
                exec_pid=None,
                cred_path=target.cred_path,
                sessions_path=target.sessions_path,
                ssh_target=target,
                forward_sockets=[],
                ssh=SshLink(FakeRunner()),
                stop_worker_and_reconnect=lambda: None,
                unassign_fn=lambda _p, _ep: None,
                list_fn=lambda _p: still_there,
                remove_local_fn=lambda _p, _n: None,
            )
            self.assertFalse(res.ok)
            self.assertFalse(res.local_removed)
            self.assertIn("仍在服务器列表", res.error or "")

    def test_unassign_endpoint_releases_unmanaged_and_returns_fresh_list(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cred = Path(td) / "a.json"
            remaining = [ServerAssignment("m-other", "T4", "GPU", "STANDARD", "t", "u")]
            unassigned: list[str] = []
            res = release.unassign_endpoint(
                account="a1@example.test",
                endpoint="m-unmanaged",
                cred_path=cred,
                is_managed_or_in_window=False,
                in_unmanaged_list=True,
                auth_expired=False,
                unassign_fn=lambda _p, ep: unassigned.append(ep),
                list_fn=lambda _p: remaining,
            )
            self.assertTrue(res.released)
            self.assertIsNone(res.error)
            self.assertEqual(unassigned, ["m-unmanaged"])
            self.assertEqual(res.assignments_after, tuple(remaining))

    def test_unassign_endpoint_rejects_managed_or_alloc_window_with_409(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cred = Path(td) / "a.json"
            with self.assertRaises(ApiError) as ctx1:
                release.unassign_endpoint(
                    account="a1@example.test",
                    endpoint="m-managed",
                    cred_path=cred,
                    is_managed_or_in_window=True,
                    in_unmanaged_list=False,
                    auth_expired=False,
                )
            self.assertEqual(ctx1.exception.code, ErrorCode.not_unmanaged)

            with self.assertRaises(ApiError) as ctx2:
                release.unassign_endpoint(
                    account="a1@example.test",
                    endpoint="m-unknown",
                    cred_path=cred,
                    is_managed_or_in_window=False,
                    in_unmanaged_list=False,
                    auth_expired=False,
                )
            self.assertEqual(ctx2.exception.code, ErrorCode.not_found)

            with self.assertRaises(ApiError) as ctx3:
                release.unassign_endpoint(
                    account="a1@example.test",
                    endpoint="m-unmanaged",
                    cred_path=cred,
                    is_managed_or_in_window=False,
                    in_unmanaged_list=True,
                    auth_expired=True,
                )
            self.assertEqual(ctx3.exception.code, ErrorCode.reauth_required)

    def test_unassign_endpoint_fails_when_unassign_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = release.unassign_endpoint(
                account="a1@example.test",
                endpoint="m-u1",
                cred_path=Path(td) / "a.json",
                is_managed_or_in_window=False,
                in_unmanaged_list=True,
                auth_expired=False,
                unassign_fn=lambda _p, _ep: (_ for _ in ()).throw(RuntimeError("upstream 502")),
                list_fn=lambda _p: [],
            )
            self.assertFalse(res.released)
            self.assertIn("upstream 502", res.error or "")

    def test_unassign_endpoint_fails_when_confirm_list_raises(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            res = release.unassign_endpoint(
                account="a1@example.test",
                endpoint="m-u1",
                cred_path=Path(td) / "a.json",
                is_managed_or_in_window=False,
                in_unmanaged_list=True,
                auth_expired=False,
                unassign_fn=lambda _p, _ep: None,
                list_fn=lambda _p: (_ for _ in ()).throw(RuntimeError("list timeout")),
            )
            self.assertFalse(res.released)
            self.assertIn("list timeout", res.error or "")

    def test_unassign_endpoint_fails_when_endpoint_still_present_in_list(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            still = [ServerAssignment("m-u1", "G4", "GPU", "STANDARD", "t", "u")]
            res = release.unassign_endpoint(
                account="a1@example.test",
                endpoint="m-u1",
                cred_path=Path(td) / "a.json",
                is_managed_or_in_window=False,
                in_unmanaged_list=True,
                auth_expired=False,
                unassign_fn=lambda _p, _ep: None,
                list_fn=lambda _p: still,
            )
            self.assertFalse(res.released)
            self.assertEqual(res.assignments_after, tuple(still))
            self.assertIn("仍在服务器列表", res.error or "")


if __name__ == "__main__":
    unittest.main()
