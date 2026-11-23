"""Unit tests for manager/oauth.py copy-paste OAuth flow and 0600 credential storage."""

from __future__ import annotations

import json
import stat
import tempfile
import unittest
from pathlib import Path

import google.auth

from manager.contract import ApiError, ErrorCode
from manager.oauth import OAuthManager
from tests.fixtures.fakes import FakeClock


class _FakeCreds:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def to_json(self) -> str:
        return json.dumps(self._payload)


class _FakeFlow:
    def __init__(self, *, fail_code: bool = False) -> None:
        self.fail_code = fail_code
        # Mirror real google.oauth2.credentials.Credentials.to_json() which omits "type".
        self.credentials = _FakeCreds(
            {
                "token": "tok",
                "refresh_token": "ref",
                "token_uri": "https://oauth2.googleapis.com/token",
                "client_id": "test-client-id.apps.googleusercontent.com",
                "client_secret": "test-client-secret",
                "scopes": ["openid"],
            }
        )
        self.fetched_code: str | None = None

    def authorization_url(self, **_kwargs):
        return "https://accounts.google.com/o/oauth2/auth?fake=1", "state-1"

    def fetch_token(self, *, code: str):
        if self.fail_code:
            raise ValueError("invalid_grant")
        self.fetched_code = code


class TestOAuth(unittest.TestCase):
    def test_start_and_finish_flow_writes_0600_creds(self) -> None:
        clock = FakeClock()
        mgr = OAuthManager(
            flow_factory=lambda: _FakeFlow(),
            fetch_email=lambda _c: "UserA@Example.Test",
            clock_fn=clock.monotonic,
        )
        flow_id, url = mgr.start_flow()
        self.assertTrue(url.startswith("https://accounts.google.com/"))

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            email = mgr.finish_flow(
                flow_id, "  valid-code-123  ", cred_path_for=lambda e: out_dir / f"{e}.json"
            )
            self.assertEqual(email, "usera@example.test")
            cred_file = out_dir / "usera@example.test.json"
            self.assertTrue(cred_file.is_file())
            self.assertEqual(stat.S_IMODE(cred_file.stat().st_mode), 0o600)
            written = json.loads(cred_file.read_text(encoding="utf-8"))
            self.assertEqual(written["refresh_token"], "ref")
            self.assertEqual(written["type"], "authorized_user")
            # F-4 regression: google.auth.load_credentials_from_file (used by `colab --auth adc`) MUST succeed.
            loaded_creds, _ = google.auth.load_credentials_from_file(str(cred_file))
            self.assertEqual(loaded_creds.refresh_token, "ref")

            # Reusing a completed flow_id fails with auth_flow_expired (410).
            with self.assertRaises(ApiError) as ctx:
                mgr.finish_flow(flow_id, "valid-code-123", cred_path_for=lambda e: out_dir / f"{e}.json")
            self.assertEqual(ctx.exception.code, ErrorCode.auth_flow_expired)

    def test_finish_flow_errors_expired_invalid_code_and_email_mismatch(self) -> None:
        clock = FakeClock()
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)

            # 1. Expired flow
            mgr_exp = OAuthManager(
                flow_factory=lambda: _FakeFlow(),
                fetch_email=lambda _c: "a@example.test",
                clock_fn=clock.monotonic,
                ttl_s=60.0,
            )
            fid, _ = mgr_exp.start_flow()
            clock.advance(61.0)
            with self.assertRaises(ApiError) as ctx1:
                mgr_exp.finish_flow(fid, "code", cred_path_for=lambda e: out_dir / f"{e}.json")
            self.assertEqual(ctx1.exception.code, ErrorCode.auth_flow_expired)

            # 2. Invalid code
            mgr_bad = OAuthManager(
                flow_factory=lambda: _FakeFlow(fail_code=True),
                fetch_email=lambda _c: "a@example.test",
                clock_fn=clock.monotonic,
            )
            fid2, _ = mgr_bad.start_flow()
            with self.assertRaises(ApiError) as ctx2:
                mgr_bad.finish_flow(fid2, "wrong", cred_path_for=lambda e: out_dir / f"{e}.json")
            self.assertEqual(ctx2.exception.code, ErrorCode.invalid_code)

            # 3. Reauth email mismatch does NOT write credentials
            mgr_mis = OAuthManager(
                flow_factory=lambda: _FakeFlow(),
                fetch_email=lambda _c: "other@example.test",
                clock_fn=clock.monotonic,
            )
            fid3, _ = mgr_mis.start_flow(reauth_email="expected@example.test")
            with self.assertRaises(ApiError) as ctx3:
                mgr_mis.finish_flow(fid3, "ok-code", cred_path_for=lambda e: out_dir / f"{e}.json")
            self.assertEqual(ctx3.exception.code, ErrorCode.reauth_email_mismatch)
            self.assertFalse((out_dir / "other@example.test.json").exists())


if __name__ == "__main__":
    unittest.main()
