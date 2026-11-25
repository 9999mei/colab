"""Unit tests for manager/colab_cmd.py command builder and error classification."""

from __future__ import annotations

import os
import tempfile
import unittest
from unittest import mock
from pathlib import Path

from manager.colab_cmd import (
    NewErrorKind,
    build_exec_cmd,
    build_new_cmd,
    build_proxy_command,
    classify_new_error,
)


class TestColabCmd(unittest.TestCase):
    def test_build_new_cmd_absolute_paths_and_env(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cred = base / "acct.json"
            cred.write_text("{}", encoding="utf-8")
            sessions = base / "acct.sessions.json"
            colab_bin = base / "fake-colab"
            argv, env = build_new_cmd(
                colab_bin, cred, sessions, session_name="cm-p1-m1-abcd1234", gpu="G4", high_mem=True
            )
            self.assertTrue(os.path.isabs(argv[0]))
            self.assertEqual(argv[1:4], ["--auth", "adc", "--config"])
            self.assertEqual(argv[4], str(sessions.resolve()))
            self.assertEqual(argv[5:], ["new", "-s", "cm-p1-m1-abcd1234", "--gpu", "G4", "--high-mem"])
            self.assertEqual(env["GOOGLE_APPLICATION_CREDENTIALS"], str(cred.resolve()))
            # The CLI's own retry runs (re-posting under one notebook ID); nothing switches it off.
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("COLAB_CLI_ASSIGN_RETRIES", None)
                _argv, env = build_new_cmd(colab_bin, cred, sessions, session_name="s", gpu="G4", high_mem=True)
            self.assertNotIn("COLAB_CLI_ASSIGN_RETRIES", env)
            argv, _env = build_new_cmd(colab_bin, cred, sessions, session_name="s2", gpu="L4", high_mem=False)
            self.assertEqual(argv[5:], ["new", "-s", "s2", "--gpu", "L4"])

    def test_build_cmd_rejects_missing_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            missing = base / "does-not-exist.json"
            with self.assertRaises(FileNotFoundError):
                build_new_cmd(
                    base / "fake-colab", missing, base / "s.json", session_name="s1", gpu="G4", high_mem=True
                )
            with self.assertRaises(FileNotFoundError):
                build_exec_cmd(
                    base / "fake-colab",
                    missing,
                    base / "s.json",
                    session_name="s1",
                    script_path=base / "launch.py",
                )

    def test_build_exec_and_proxy_cmd(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cred = base / "acct.json"
            cred.write_text("{}", encoding="utf-8")
            sessions = base / "acct.sessions.json"
            script = base / "launch.py"
            argv, env = build_exec_cmd(
                base / "fake-colab",
                cred,
                sessions,
                session_name="cm-p1-m1-1234",
                script_path=script,
                timeout=0,
            )
            self.assertIn("--timeout", argv)
            self.assertEqual(argv[argv.index("-f") + 1], str(script.resolve()))
            self.assertEqual(env["GOOGLE_APPLICATION_CREDENTIALS"], str(cred.resolve()))

            proxy_str, p_env = build_proxy_command(
                base / "fake-colab", cred, sessions, session_name="cm-p1-m1-1234"
            )
            self.assertIn("--auth adc", proxy_str)
            self.assertIn("ssh --proxy-mode -s cm-p1-m1-1234", proxy_str)
            self.assertEqual(p_env["GOOGLE_APPLICATION_CREDENTIALS"], str(cred.resolve()))

    def test_classify_503_unavailable(self) -> None:
        self.assertEqual(
            classify_new_error(1, "ColabRequestError: 503 Service Unavailable"),
            NewErrorKind.unavailable_503,
        )
        self.assertEqual(classify_new_error(0, "ok"), NewErrorKind.ok)

    def test_classify_the_clis_last_503_after_its_own_retries(self) -> None:
        """colab CLI 0.8.0 re-raises its last POST error once its own retries are spent (client.py:285-305);
        `colab new` exits with the traceback, whose last line is the CLI's own message (client.py:238-239)."""
        output = (
            "[colab] Creating session 'cm-p1-m1-abcd1234'...\n"
            "Assignment request failed; retrying in 10s\nAssignment request failed; retrying in 20s\n"
            "Assignment request failed; retrying in 40s\nTraceback (most recent call last):\n  ...\n"
            "colab_cli.client.ColabRequestError: Failed to issue request POST https://colab.research.google.com"
            "/tun/m/assign?authuser=0&nbh=AbC&variant=GPU&accelerator=G4&shape=hm: Service Unavailable\n"
        )
        self.assertEqual(classify_new_error(1, output), NewErrorKind.unavailable_503)

    def test_classify_412_too_many_assignments(self) -> None:
        self.assertEqual(
            classify_new_error(
                1, "[colab] Allocation refused (precondition failed). Too many active sessions."
            ),
            NewErrorKind.too_many_412,
        )
        self.assertEqual(
            classify_new_error(1, "TooManyAssignmentsError: HTTP 412"),
            NewErrorKind.too_many_412,
        )

    def test_classify_400_rejected_accelerator_and_auth(self) -> None:
        self.assertEqual(
            classify_new_error(1, "[colab] Backend rejected accelerator 'H100'."),
            NewErrorKind.rejected_400,
        )
        self.assertEqual(
            classify_new_error(1, "google.auth.exceptions.RefreshError: token expired"),
            NewErrorKind.auth_error,
        )
        self.assertEqual(classify_new_error(1, "unexpected crash"), NewErrorKind.other)


if __name__ == "__main__":
    unittest.main()
