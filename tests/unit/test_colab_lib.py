"""Unit tests for manager/colab_lib.py (single colab_cli boundary)."""

from __future__ import annotations

import json
import stat
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from manager import colab_lib


class _FakeColabClient:
    colab_domain = "https://colab.research.google.com"

    def __init__(self, ccu_payload: dict | None = None, assignments: list | None = None) -> None:
        self.ccu_payload = ccu_payload or {}
        self.assignments = assignments or []
        self.unassigned: list[str] = []
        self.last_url: str | None = None

    def _issue_request(self, url: str, schema=None, **_kwargs):
        self.last_url = url
        if schema is not None:
            return schema.model_validate(self.ccu_payload)
        return self.ccu_payload

    def list_assignments(self):
        return list(self.assignments)

    def unassign(self, endpoint: str):
        self.unassigned.append(endpoint)


class TestColabLib(unittest.TestCase):
    def test_self_check_passes_and_fails_on_missing_attr(self) -> None:
        colab_lib.self_check()
        # Simulate a colab_cli upgrade dropping _issue_request.
        fake_req = (
            (SimpleNamespace(), "missing_attr", "colab_cli.client.Client._issue_request"),
        )
        with patch.object(colab_lib, "_REQUIRED_ATTRS", fake_req):
            with self.assertRaises(colab_lib.ColabLibIncompatibleError) as ctx:
                colab_lib.self_check()
        self.assertIn("_issue_request", str(ctx.exception))

    def test_ccu_info_parses_all_fields_including_eligible_gpus(self) -> None:
        payload = {
            "currentBalance": 123.45,
            "consumptionRateHourly": 8.71,
            "assignmentsCount": 1,
            "eligibleGpus": ["G4", "A100", "L4", "T4"],
            "ineligibleGpus": ["H100"],
        }
        fake = _FakeColabClient(ccu_payload=payload)
        snap = colab_lib.ccu_info(Path("/unused/cred.json"), client=fake)
        self.assertEqual(snap.balance, 123.45)
        self.assertEqual(snap.rate_hourly, 8.71)
        self.assertEqual(snap.assignments_count, 1)
        self.assertEqual(snap.eligible_gpus, ("G4", "A100", "L4", "T4"))
        self.assertEqual(snap.ineligible_gpus, ("H100",))
        self.assertIn("/tun/m/ccu-info", fake.last_url or "")

    def test_adopt_session_roundtrips_with_state_store_and_remove(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sessions_path = Path(td) / "acct.sessions.json"
            exp = datetime(2026, 11, 23, 12, 0, 0, tzinfo=timezone.utc)
            assign = colab_lib.ServerAssignment(
                endpoint="m-s-abc123",
                accelerator="G4",
                variant="GPU",
                machine_shape="STANDARD",
                token="tok-xyz",
                url="https://proxy.example.test",
                token_expires_at=exp,
            )
            colab_lib.adopt_session(sessions_path, "cm-p1-m1-deadbeef", assign)
            mode = stat.S_IMODE(sessions_path.stat().st_mode)
            self.assertEqual(mode, 0o600)

            # Inspect raw JSON on disk AND read back via StateStore.
            raw = json.loads(sessions_path.read_text(encoding="utf-8"))
            self.assertIn("cm-p1-m1-deadbeef", raw)
            self.assertEqual(raw["cm-p1-m1-deadbeef"]["endpoint"], "m-s-abc123")

            got = colab_lib.get_local_session(sessions_path, "cm-p1-m1-deadbeef")
            self.assertIsNotNone(got)
            assert got is not None
            self.assertEqual(got.endpoint, "m-s-abc123")
            self.assertEqual(got.accelerator, "G4")
            self.assertEqual(got.token, "tok-xyz")

            colab_lib.remove_local_session(sessions_path, "cm-p1-m1-deadbeef")
            self.assertIsNone(colab_lib.get_local_session(sessions_path, "cm-p1-m1-deadbeef"))

    def test_remove_local_sessions_removes_only_the_names_with_the_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sessions_path = Path(td) / "acct.sessions.json"
            self.assertEqual(colab_lib.remove_local_sessions(sessions_path, prefix="cm-insp-"), [])  # no file yet
            assign = colab_lib.ServerAssignment("m-s-abc123", "A100", "GPU", "STANDARD", "tok", "https://p.example.test")
            for name in ("cm-insp-1a2b3c4d", "cm-insp-99999999", "cm-p-1a2b3c-m1-deadbeef"):
                colab_lib.adopt_session(sessions_path, name, assign)
            self.assertEqual(
                colab_lib.remove_local_sessions(sessions_path, prefix="cm-insp-"), ["cm-insp-1a2b3c4d", "cm-insp-99999999"]
            )
            self.assertEqual(sorted(json.loads(sessions_path.read_text(encoding="utf-8"))), ["cm-p-1a2b3c-m1-deadbeef"])
            for blank in ("", "  "):
                with self.assertRaises(ValueError):
                    colab_lib.remove_local_sessions(sessions_path, prefix=blank)
            self.assertIsNotNone(colab_lib.get_local_session(sessions_path, "cm-p-1a2b3c-m1-deadbeef"))

    def test_list_assignments_unassign_and_auth_error_translation(self) -> None:
        exp = datetime(2026, 11, 23, 12, 0, 0, tzinfo=timezone.utc)
        proxy = SimpleNamespace(token="t1", url="https://p", expires_at=lambda: exp)
        raw_item = SimpleNamespace(
            endpoint="m-s-999",
            accelerator=SimpleNamespace(value="G4"),
            variant=SimpleNamespace(name="GPU"),
            machine_shape=SimpleNamespace(name="STANDARD"),
            runtime_proxy_info=proxy,
        )
        fake = _FakeColabClient(assignments=[raw_item])
        items = colab_lib.list_assignments(Path("/unused"), client=fake)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0].endpoint, "m-s-999")
        self.assertEqual(items[0].accelerator, "G4")

        colab_lib.unassign(Path("/unused"), "m-s-999", client=fake)
        self.assertEqual(fake.unassigned, ["m-s-999"])

        # Missing credential file must raise AuthExpiredError loudly.
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(colab_lib.AuthExpiredError):
                colab_lib.list_assignments(Path(td) / "missing.json")

    def test_build_client_refreshes_tokenless_adc_file_and_keyring_sets_type(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Test both token-less ADC (no expiry) AND invalid-but-not-expired ADC (token=None, future expiry).
            for idx, payload in enumerate(
                [
                    {
                        "type": "authorized_user",
                        "client_id": "test-client-id.apps.googleusercontent.com",
                        "client_secret": "test-client-secret",
                        "refresh_token": "ref-token-123",
                    },
                    {
                        "type": "authorized_user",
                        "client_id": "test-client-id.apps.googleusercontent.com",
                        "client_secret": "test-client-secret",
                        "refresh_token": "ref-token-456",
                        "token": None,
                        "expiry": "2099-01-01T00:00:00Z",
                    },
                ]
            ):
                cred_path = Path(td) / f"adc_{idx}.json"
                cred_path.write_text(json.dumps(payload), encoding="utf-8")
                refreshed: list[str] = []

                def fake_refresh(self_creds, _request):
                    refreshed.append(self_creds.refresh_token)
                    self_creds.token = "fresh-access-token"

                with patch.object(
                    colab_lib.Credentials, "refresh", autospec=True, side_effect=fake_refresh
                ):
                    client = colab_lib._build_client(cred_path)
                self.assertEqual(refreshed, [payload["refresh_token"]])
                self.assertIsNotNone(client)

        # F-4: export_keyring_token also injects "type": "authorized_user".
        raw_keyring = json.dumps({"refresh_token": "rk", "client_id": "cid", "client_secret": "cs"})
        with patch.object(colab_lib.keyring, "get_password", return_value=raw_keyring):
            exported = colab_lib.export_keyring_token()
        self.assertIsNotNone(exported)
        assert exported is not None
        self.assertEqual(exported["type"], "authorized_user")


    def test_only_a_refusal_means_the_credentials_are_invalid(self) -> None:
        """The one place that decides it (manager/colab_lib.py _load_credentials): a refresh google-auth refuses
        for good is AuthExpiredError; Google not reached, or a refusal it marks retryable, is not."""
        from google.auth.exceptions import RefreshError, TransportError

        payload = {"type": "authorized_user", "client_id": "cid", "client_secret": "cs", "refresh_token": "rt"}
        outcomes = {
            "refused": (RefreshError("invalid_grant: Token has been expired or revoked.", {}, retryable=False), colab_lib.AuthExpiredError),
            "server busy": (RefreshError("temporarily_unavailable", {}, retryable=True), colab_lib.CredentialsUnreachableError),
            "network": (TransportError("('Connection aborted.', ConnectionResetError(54, 'Connection reset by peer'))"), colab_lib.CredentialsUnreachableError),
        }
        with tempfile.TemporaryDirectory() as td:
            cred_path = Path(td) / "acct.json"
            cred_path.write_text(json.dumps(payload), encoding="utf-8")
            for case, (raised, expected) in outcomes.items():
                with self.subTest(case), patch.object(colab_lib.Credentials, "refresh", autospec=True, side_effect=raised):
                    with self.assertRaises(expected):
                        colab_lib.check_credentials(cred_path)
                    with self.assertRaises(expected):
                        colab_lib.list_assignments(cred_path)  # the monitor's and the loop's own calls decide the same
            self.assertNotIsInstance(colab_lib.CredentialsUnreachableError("x"), colab_lib.AuthExpiredError)

    def test_check_credentials_refreshes_even_a_token_that_still_looks_valid(self) -> None:
        payload = {
            "type": "authorized_user", "client_id": "cid", "client_secret": "cs", "refresh_token": "rt",
            "token": "still-valid", "expiry": "2099-01-01T00:00:00Z",
        }
        refreshed: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            cred_path = Path(td) / "acct.json"
            cred_path.write_text(json.dumps(payload), encoding="utf-8")
            with patch.object(colab_lib.Credentials, "refresh", autospec=True, side_effect=lambda c, _r: refreshed.append(c.token)):
                colab_lib._build_client(cred_path)
                self.assertEqual(refreshed, [])  # a valid stored token is used as is
                colab_lib.check_credentials(cred_path)
        self.assertEqual(refreshed, ["still-valid"])

    def test_a_refusal_in_the_middle_of_a_request_follows_the_same_rule(self) -> None:
        from google.auth.exceptions import RefreshError

        class Refusing(_FakeColabClient):
            def __init__(self, exc: Exception) -> None:
                super().__init__()
                self.exc = exc

            def list_assignments(self):
                raise self.exc

        with self.assertRaises(colab_lib.AuthExpiredError):
            colab_lib.list_assignments(Path("/unused"), client=Refusing(RefreshError("invalid_grant", {}, retryable=False)))
        with self.assertRaises(colab_lib.CredentialsUnreachableError):
            colab_lib.list_assignments(Path("/unused"), client=Refusing(RefreshError("server_error", {}, retryable=True)))

if __name__ == "__main__":
    unittest.main()
