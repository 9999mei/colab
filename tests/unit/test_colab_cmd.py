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
    new_error_cause,
    new_error_evidence,
    ssh_slot_busy,
)
from tests.fixtures.colab_new_outputs import recorded_cases, recorded_new, recorded_ssh_cases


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

    def test_new_prints_uncaught_errors_as_a_plain_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cred = Path(td) / "acct.json"
            cred.write_text("{}", encoding="utf-8")
            _argv, env = build_new_cmd(Path(td) / "colab", cred, Path(td) / "s.json", session_name="s", gpu="G4", high_mem=False)
        self.assertEqual(env["TYPER_STANDARD_TRACEBACK"], "1")


class TestSshSlotBusy(unittest.TestCase):
    def test_ssh_slot_busy_reads_only_the_clis_429_lines(self) -> None:
        self.assertEqual(recorded_ssh_cases(), ["ssh_busy", "ssh_session_limit"])
        for case in recorded_ssh_cases():
            with self.subTest(case):
                rc, output = recorded_new(case)
                self.assertEqual(rc, 1)
                self.assertTrue(ssh_slot_busy(output))
                # as ssh passes it on: the bridge's line, then ssh's own
                self.assertTrue(ssh_slot_busy(output + "Connection closed by UNKNOWN port 65535\n"))
        near_misses = [
            "429",
            "Too Many Requests (HTTP 429)",
            "[colab] WebSocket upgrade rejected (HTTP 429): busy",  # not one of the CLI's two taken-session lines
            "[colab] Endpoint not found (HTTP 404): this runtime does not expose the /colab/ssh endpoint.",
            "[colab] Bad gateway (HTTP 502): the runtime's local sshd is unreachable.",
            "kex_exchange_identification: Connection closed by remote host",
            "Connection closed by UNKNOWN port 65535",
            "  [colab] Already-active SSH session (HTTP 429): quoted, not at a line's start",
            "",
        ]
        for text in near_misses:
            with self.subTest(text=text):
                self.assertFalse(ssh_slot_busy(text))


class TestClassifyNewError(unittest.TestCase):
    """Over what the installed CLI printed (tests/fixtures/colab_new, recorded by scripts/gate/colab_new_outputs.py)."""

    EXPECTED = {
        "ok": NewErrorKind.ok,
        "post_503": NewErrorKind.unavailable_503,
        "get_503": NewErrorKind.unavailable_503,
        "post_412": NewErrorKind.too_many_412,
        "get_412": NewErrorKind.too_many_412,
        "post_400": NewErrorKind.rejected_400,
        "post_401": NewErrorKind.auth_error,
        "post_502": NewErrorKind.server_error,
        "post_504": NewErrorKind.server_error,
        "post_401_refresh_reset": NewErrorKind.network,
        "post_401_refresh_refused": NewErrorKind.auth_unconfirmed,
        "post_401_refresh_unavailable": NewErrorKind.auth_unconfirmed,
        "post_connection_reset": NewErrorKind.network,
        "post_connection_reset_rich": NewErrorKind.network,
        "post_connection_reset_rich_prefix": NewErrorKind.network,
        "post_read_timeout": NewErrorKind.network,
        "get_connection_refused": NewErrorKind.network,
        "get_dns_failure": NewErrorKind.network,
        "post_tls_interrupted": NewErrorKind.network,
        "start_refresh_reset": NewErrorKind.auth_unconfirmed,
        "start_refresh_refused": NewErrorKind.auth_unconfirmed,
    }

    def test_every_recorded_output_has_its_kind(self) -> None:
        self.assertEqual(sorted(self.EXPECTED), recorded_cases())
        for case, kind in self.EXPECTED.items():
            with self.subTest(case):
                self.assertEqual(classify_new_error(*recorded_new(case)), kind)

    def test_a_boxed_traceback_of_a_connection_reset_is_not_read_as_412(self) -> None:
        """The CLI's default traceback prints the source around each frame: for an error out of
        `state.client.assign(...)` that includes `except TooManyAssignmentsError:` (commands/session.py:170),
        and its paths and line numbers may hold 412, 400, 401 and 503. None of that is the cause."""
        _rc, rich = recorded_new("post_connection_reset_rich")
        self.assertIn("except TooManyAssignmentsError:", rich)
        _rc, prefixed = recorded_new("post_connection_reset_rich_prefix")
        for digits in ("412", "400", "401", "503"):
            self.assertIn(digits, prefixed)
        for output in (rich, prefixed):
            self.assertEqual(classify_new_error(1, output), NewErrorKind.network)
            self.assertEqual(
                new_error_cause(output), "ConnectionError: ('Connection aborted.', ConnectionResetError(54, 'Connection reset by peer'))"
            )

    def test_the_cause_is_the_last_error_line(self) -> None:
        self.assertEqual(
            new_error_cause(recorded_new("post_connection_reset")[1]),
            "requests.exceptions.ConnectionError: ('Connection aborted.', ConnectionResetError(54, 'Connection reset by peer'))",
        )
        self.assertTrue(new_error_cause(recorded_new("post_503")[1]).endswith(": Service Unavailable"))
        self.assertTrue(new_error_cause(recorded_new("post_412")[1]).startswith("[colab] Allocation refused (precondition failed)."))

    def test_a_failed_refresh_reads_the_same_whatever_failed(self) -> None:
        """The output cannot tell a refusal from Google unreachable or failing: the manager checks itself."""
        reset, refused = recorded_new("start_refresh_reset"), recorded_new("start_refresh_refused")
        self.assertEqual(reset, refused)
        self.assertEqual(new_error_evidence(reset[1]), "No valid default credentials found. To authenticate, run:")
        refused, unavailable = recorded_new("post_401_refresh_refused")[1], recorded_new("post_401_refresh_unavailable")[1]
        self.assertEqual(new_error_cause(refused), new_error_cause(unavailable))
        self.assertEqual(new_error_evidence(refused), "google.auth.exceptions.RefreshError")

    def test_a_refusal_of_the_assignment_call_is_an_authorization_answer(self) -> None:
        for reason in ("Unauthorized", "Forbidden"):
            output = f"colab_cli.client.ColabRequestError: Failed to issue request POST https://colab.research.google.com/tun/m/assign?nbh=x: {reason}"
            self.assertEqual(classify_new_error(1, output), NewErrorKind.auth_error, reason)

    def test_anything_else_stays_other(self) -> None:
        for output in (
            "unexpected crash",
            "Traceback (most recent call last):\n  File \"x.py\", line 412, in f\n    raise ValueError(503)\nValueError: 503 Service Unavailable 412",
            # an HTTP error of another call than the assignment
            "colab_cli.client.ColabRequestError: Failed to issue request GET https://colab.research.google.com/tun/m/ccu-info: Service Unavailable",
            # a status the classifier does not give a meaning
            "colab_cli.client.ColabRequestError: Failed to issue request POST https://colab.research.google.com/tun/m/assign?nbh=x: Internal Server Error",
        ):
            with self.subTest(output=output[:40]):
                self.assertEqual(classify_new_error(1, output), NewErrorKind.other)


if __name__ == "__main__":
    unittest.main()
