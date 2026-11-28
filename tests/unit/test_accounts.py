"""Unit tests for manager/accounts.py (keyring import once, OAuth, delete guard, record_facts)."""

from __future__ import annotations

import json
import stat
import tempfile
import unittest
from pathlib import Path

from manager.accounts import AccountManager, AccountSettingError
from manager.colab_lib import CcuSnapshot, ServerAssignment
from manager.contract import ApiError, AuthStatus, ErrorCode, ThresholdAction
from manager.oauth import OAuthManager
from manager.store import JsonStore
from tests.fixtures.fakes import FakeClock, make_test_config


class _FakeCreds:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def to_json(self) -> str:
        return json.dumps(self._payload)


class _FakeFlow:
    def __init__(self) -> None:
        self.credentials = _FakeCreds(
            {
                "refresh_token": "ref-1",
                "client_id": "cid",
                "client_secret": "cs",
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        )

    def authorization_url(self, **_kwargs):
        return "https://accounts.google.com/o/oauth2/auth?x=1", "st"

    def fetch_token(self, *, code: str):
        if code == "bad":
            raise ValueError("invalid")


class TestAccounts(unittest.TestCase):
    def _make_mgr(self, td: Path, email_returned: str = "a1@example.test"):
        cfg = make_test_config(td)
        store = JsonStore(cfg.state_path, dict)
        clock = FakeClock()
        oauth = OAuthManager(
            flow_factory=lambda: _FakeFlow(),
            fetch_email=lambda _c: email_returned,
            clock_fn=clock.monotonic,
        )
        mgr = AccountManager(cfg, store, oauth, clock_fn=clock.now)
        return cfg, store, mgr, clock

    def test_keyring_imported_only_once_even_after_delete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg, _store, mgr, _clock = self._make_mgr(Path(td))
            token = {"refresh_token": "kr-ref", "client_id": "cid", "client_secret": "cs"}
            calls = 0

            def fake_export():
                nonlocal calls
                calls += 1
                return dict(token)

            first = mgr.import_keyring_once(
                export_fn=fake_export, fetch_email_fn=lambda _t: "KR@Example.Test"
            )
            self.assertEqual(first, "kr@example.test")
            self.assertEqual(calls, 1)
            cred_file = cfg.account_cred_path("kr@example.test")
            self.assertEqual(stat.S_IMODE(cred_file.stat().st_mode), 0o600)
            self.assertEqual(json.loads(cred_file.read_text())["type"], "authorized_user")

            # User deletes the imported account; a second import_keyring_once MUST NOT re-import.
            mgr.delete_account("kr@example.test", owns_machines_fn=lambda _e: False)
            self.assertEqual(mgr.list_emails(), [])
            second = mgr.import_keyring_once(
                export_fn=fake_export, fetch_email_fn=lambda _t: "kr@example.test"
            )
            self.assertIsNone(second)
            self.assertEqual(calls, 1)
            self.assertEqual(mgr.list_emails(), [])

    def test_oauth_add_and_reauth_email_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _cfg, _store, mgr, _clock = self._make_mgr(Path(td), email_returned="wrong@example.test")
            fid, _ = mgr.start_oauth()
            added = mgr.complete_oauth(fid, "ok-code")
            self.assertEqual(added, "wrong@example.test")

            # Add another account manually via threshold-persisted flow then test reauth mismatch.
            mgr._store.update(
                lambda d: d["accounts"].__setitem__(
                    "target@example.test",
                    {"email": "target@example.test", "threshold": 5.0, "action": "remind"},
                )
            )
            rfid, _ = mgr.start_oauth(reauth_email="target@example.test")
            with self.assertRaises(ApiError) as ctx:
                mgr.complete_oauth(rfid, "ok-code")
            self.assertEqual(ctx.exception.code, ErrorCode.reauth_email_mismatch)

    def test_delete_blocked_when_account_owns_machines(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg, _store, mgr, _clock = self._make_mgr(Path(td), email_returned="a1@example.test")
            fid, _ = mgr.start_oauth()
            mgr.complete_oauth(fid, "ok")

            with self.assertRaises(ApiError) as ctx:
                mgr.delete_account("a1@example.test", owns_machines_fn=lambda e: e == "a1@example.test")
            self.assertEqual(ctx.exception.code, ErrorCode.owns_machines)
            self.assertIn("a1@example.test", mgr.list_emails())
            self.assertTrue(cfg.account_cred_path("a1@example.test").is_file())

    def test_threshold_update_and_below_threshold_view(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _cfg, _store, mgr, _clock = self._make_mgr(Path(td), email_returned="a1@example.test")
            fid, _ = mgr.start_oauth()
            mgr.complete_oauth(fid, "ok")

            updated = mgr.update_threshold(
                "a1@example.test", threshold=20.0, action=ThresholdAction.release
            )
            self.assertEqual(updated.threshold, 20.0)
            self.assertEqual(updated.action, ThresholdAction.release)

            mgr.record_facts(
                "a1@example.test",
                ccu=CcuSnapshot(15.0, 7.5, 1, ("G4",), ("H100",)),
            )
            views = mgr.views(
                catalog=None, active_counts={"a1@example.test": 1}, has_any_machines=lambda _e: True
            )
            self.assertEqual(len(views), 1)
            self.assertTrue(views[0].below_threshold)
            self.assertEqual(views[0].hours_left, 2.0)
            self.assertFalse(views[0].deletable)

    def test_the_accounts_own_machine_cap_is_kept_shown_and_counted_and_none_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _cfg, store, mgr, _clock = self._make_mgr(Path(td), email_returned="a1@example.test")
            fid, _ = mgr.start_oauth()
            mgr.complete_oauth(fid, "ok")

            def seen() -> tuple:
                [view] = mgr.views(catalog=None, active_counts={}, has_any_machines=lambda _e: False)
                facts = mgr.placement_facts(managed_endpoints_by_account={}, hidden=lambda _a, _b: False)
                return mgr.get_config("a1@example.test").max_machines, view.max_machines, facts["a1@example.test"].max_machines

            self.assertEqual(seen(), (None, None, None))  # 不限: Colab decides
            mgr.update_threshold("a1@example.test", threshold=20.0, action=ThresholdAction.release)
            self.assertEqual(mgr.update_max_machines("A1@example.test", 3).max_machines, 3)
            self.assertEqual(seen(), (3, 3, 3))
            kept = store.read()["accounts"]["a1@example.test"]
            self.assertEqual((kept["threshold"], kept["action"]), (20.0, "release"))  # the other settings stay
            mgr.update_max_machines("a1@example.test", None)
            self.assertEqual(seen(), (None, None, None))
            with self.assertRaises(ApiError) as missing:
                mgr.update_max_machines("nobody@example.test", 2)
            self.assertEqual(missing.exception.code, ErrorCode.not_found)

    def test_a_stored_cap_that_cannot_be_used_is_refused_naming_the_file_and_the_value(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg, store, mgr, _clock = self._make_mgr(Path(td), email_returned="a1@example.test")
            fid, _ = mgr.start_oauth()
            mgr.complete_oauth(fid, "ok")
            for bad in ("2", 0, True, 1.5):  # a hand edit of state.json: the page writes only an integer >= 1 or null
                with self.subTest(bad=bad):
                    store.update(lambda d, v=bad: d["accounts"]["a1@example.test"].__setitem__("max_machines", v))
                    facts = lambda: mgr.placement_facts(managed_endpoints_by_account={}, hidden=lambda _a, _b: False)  # noqa: E731
                    for read in (mgr.load, facts):
                        with self.assertRaises(AccountSettingError) as caught:
                            read()
                        self.assertEqual(str(caught.exception), f"{cfg.state_path} 中账号 a1@example.test 的 max_machines "
                                                                f"必须是不小于 1 的整数或 null（不限），读到 {bad!r}")

    def test_record_facts_sole_writer_updates_ccu_assignments_and_placement_facts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            _cfg, _store, mgr, clock = self._make_mgr(Path(td), email_returned="a1@example.test")
            fid, _ = mgr.start_oauth()
            mgr.complete_oauth(fid, "ok")

            # Before list_assignments -> unmanaged_count is None (triggers account_facts_unknown).
            pf0 = mgr.placement_facts(
                managed_endpoints_by_account={}, hidden=lambda _a, _assignment: False
            )
            self.assertIsNone(pf0["a1@example.test"].unmanaged_count)

            a_managed = ServerAssignment("m-s-1", "G4", "GPU", "STANDARD", "t", "u")
            a_window = ServerAssignment("m-s-2", "G4", "GPU", "STANDARD", "t", "u")
            a_unmanaged = ServerAssignment("m-s-3", "T4", "GPU", "STANDARD", "t", "u")
            mgr.record_facts(
                "a1@example.test",
                ccu=CcuSnapshot(80.0, 0.0, 3, ("G4", "T4"), ()),
                assignments=[a_managed, a_window, a_unmanaged],
                at=clock.now(),
            )
            pf1 = mgr.placement_facts(
                managed_endpoints_by_account={"a1@example.test": {"m-s-1"}},
                hidden=lambda _a, assignment: assignment.endpoint == "m-s-2",
            )
            self.assertEqual(pf1["a1@example.test"].unmanaged_count, 1)
            self.assertEqual(pf1["a1@example.test"].balance, 80.0)
            self.assertEqual(pf1["a1@example.test"].eligible_gpus, frozenset({"G4", "T4"}))

            mgr.record_facts("a1@example.test", auth=AuthStatus.reauth_required)
            self.assertEqual(mgr.get_facts("a1@example.test").auth, AuthStatus.reauth_required)


if __name__ == "__main__":
    unittest.main()
