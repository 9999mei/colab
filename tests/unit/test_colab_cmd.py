"""Unit tests for manager/colab_cmd.py command builder and error classification."""

from __future__ import annotations

import os
import tempfile
import unittest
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
                colab_bin, cred, sessions, session_name="cm-p1-m1-abcd1234", gpu="G4"
            )
            self.assertTrue(os.path.isabs(argv[0]))
            self.assertEqual(argv[1:4], ["--auth", "adc", "--config"])
            self.assertEqual(argv[4], str(sessions.resolve()))
            self.assertEqual(argv[5:], ["new", "-s", "cm-p1-m1-abcd1234", "--gpu", "G4"])
            self.assertEqual(env["GOOGLE_APPLICATION_CREDENTIALS"], str(cred.resolve()))
            self.assertEqual(env["COLAB_CLI_ASSIGN_RETRIES"], "0")

    def test_build_cmd_rejects_missing_credentials(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            missing = base / "does-not-exist.json"
            with self.assertRaises(FileNotFoundError):
                build_new_cmd(
                    base / "fake-colab", missing, base / "s.json", session_name="s1", gpu="G4"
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
