"""Unit tests for manager/ssh_link.py anti-auto-create SSH command shapes (B1)."""

from __future__ import annotations

import os
import signal
import sys
import tempfile
import unittest
from pathlib import Path

from manager.ssh_link import (
    MachineSshTarget,
    MasterMissing,
    PrecheckFailedError,
    PrecheckProof,
    SshCommandError,
    SshLink,
    SubprocessRunner,
)
from tests.fixtures.fakes import CommandResult, FakeRunner


def _make_target(base: Path) -> MachineSshTarget:
    cred = base / "acct.json"
    cred.write_text("{}", encoding="utf-8")
    return MachineSshTarget(
        machine_id="p1-m1",
        session_name="cm-p1-m1-deadbeef",
        master_socket=base / "ssh" / "p1-m1.sock",
        colab_bin=base / "fake-colab",
        ssh_bin=base / "fake-ssh",
        cred_path=cred,
        sessions_path=base / "acct.sessions.json",
    )


class TestSshLink(unittest.TestCase):
    def test_open_master_argv_and_env_with_precheck(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = _make_target(Path(td))
            runner = FakeRunner()
            ssh = SshLink(runner)
            proof = PrecheckProof(
                local_record_exists=True, server_has_endpoint=True, endpoint="m-s-1"
            )
            ssh.open_master(target, proof)

            self.assertEqual(len(runner.calls), 1)
            call = runner.calls[0]
            argv = call.argv
            self.assertEqual(argv[0], str(target.ssh_bin))
            self.assertIn("-F", argv)
            self.assertEqual(argv[argv.index("-F") + 1], "/dev/null")
            self.assertIn("-M", argv)
            self.assertIn("ControlMaster=yes", argv)
            self.assertIn("StreamLocalBindUnlink=yes", argv)
            self.assertIn("StreamLocalBindMask=0177", argv)
            self.assertEqual(argv[-1], "p1-m1.colab")
            proxy_opts = [a for a in argv if a.startswith("ProxyCommand=")]
            self.assertEqual(len(proxy_opts), 1)
            self.assertIn("ssh --proxy-mode -s cm-p1-m1-deadbeef", proxy_opts[0])
            self.assertIsNotNone(call.env)
            assert call.env is not None
            self.assertEqual(call.env["GOOGLE_APPLICATION_CREDENTIALS"], str(target.cred_path.resolve()))

    def test_open_master_rejects_missing_or_failed_precheck(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = _make_target(Path(td))
            runner = FakeRunner()
            ssh = SshLink(runner)

            for bad in (
                None,
                PrecheckProof(local_record_exists=False, server_has_endpoint=True, endpoint="m-s-1"),
                PrecheckProof(local_record_exists=True, server_has_endpoint=False, endpoint="m-s-1"),
                PrecheckProof(local_record_exists=True, server_has_endpoint=True, endpoint=""),
                PrecheckProof(
                    local_record_exists=True,
                    server_has_endpoint=True,
                    endpoint="m-s-1",
                    fresh_list=False,
                ),
            ):
                with self.assertRaises(PrecheckFailedError):
                    ssh.open_master(target, bad)

            # ZERO runner calls must have occurred!
            self.assertEqual(runner.calls, [])

    def test_all_mux_commands_use_no_proxy_quad_and_invalid_host(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = _make_target(base)
            runner = FakeRunner()
            ssh = SshLink(runner)
            fwd_sock = base / "fwd" / "p1-m1-0.sock"

            ssh.run(target, "echo hi")
            ssh.upload(target, b"tarbytes", "/content/colab-agent")
            self.assertTrue(ssh.check(target))
            ssh.forward(target, fwd_sock, 8001)
            ssh.cancel_forward(target, fwd_sock, 8001)
            ssh.exit_master(target)

            self.assertEqual(len(runner.calls), 6)
            for call in runner.calls:
                argv = call.argv
                # Every non-open_master command must contain the exact anti-auto-create quad + .invalid.
                self.assertIn("-F", argv)
                self.assertEqual(argv[argv.index("-F") + 1], "/dev/null")
                self.assertIn("ControlMaster=no", argv)
                self.assertIn("ProxyCommand=none", argv)
                self.assertIn("ProxyJump=none", argv)
                self.assertIn("p1-m1.invalid", argv)
                self.assertNotIn("p1-m1.colab", argv)
                self.assertFalse(any("proxy-mode" in a for a in argv))

    def test_exit_255_maps_to_master_missing_and_nonzero_to_ssh_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = _make_target(Path(td))
            runner = FakeRunner()
            ssh = SshLink(runner)

            runner.enqueue(CommandResult(returncode=255, stderr="Control socket connect: No such file"))
            with self.assertRaises(MasterMissing):
                ssh.run(target, "cat /content/colab-agent/status.json")

            runner.enqueue(CommandResult(returncode=1, stderr="No such file or directory"))
            with self.assertRaises(SshCommandError) as ctx:
                ssh.run(target, "cat /missing")
            self.assertEqual(ctx.exception.returncode, 1)

            runner.enqueue(CommandResult(returncode=255, stderr="not running"))
            self.assertFalse(ssh.check(target))

    def test_subprocess_runner_background_fork_does_not_hang_on_inherited_stderr(self) -> None:
        """Regression from R1: `ssh -M -f -N` ProxyCommand keeps stderr open after parent exits."""
        with tempfile.TemporaryDirectory() as td:
            pid_file = Path(td) / "child.pid"
            child_code = (
                "import os, subprocess, sys, pathlib;"
                "sys.stderr.write('fork-ok\\n'); sys.stderr.flush();"
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(5)']);"
                "pathlib.Path(sys.argv[1]).write_text(str(p.pid));"
                "sys.exit(0)"
            )
            runner = SubprocessRunner()
            try:
                res = runner.run(
                    [sys.executable, "-c", child_code, str(pid_file), "-M", "-f"],
                    timeout=1.5,
                )
                self.assertEqual(res.returncode, 0)
                self.assertIn("fork-ok", res.stderr)
            finally:
                if pid_file.is_file():
                    try:
                        os.kill(int(pid_file.read_text().strip()), signal.SIGTERM)
                    except OSError:
                        pass


if __name__ == "__main__":
    unittest.main()
