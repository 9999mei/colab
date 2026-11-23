"""Anti-auto-create SSH multiplexing layer (logic §4.1-1, B1).

Only two SSH command shapes exist in the entire project, both defined solely here:
1. open_master(target, precheck): the ONLY command with ProxyCommand, gated on PrecheckProof.
2. All other commands (run, upload, check, forward, cancel, exit):
   -F /dev/null -S <sock> -o ControlMaster=no -o ProxyCommand=none -o ProxyJump=none ... <id>.invalid
   so that if the master socket is gone, ssh falls back to resolving RFC 6761 `.invalid` and fails
   with exit code 255 -> MasterMissing without ever touching colab proxy or ~/.ssh/config.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from manager.colab_cmd import build_proxy_command


class PrecheckFailedError(RuntimeError):
    """Raised if open_master is called without a passing local+server precheck proof."""


class MasterMissing(RuntimeError):
    """Raised when a mux SSH command exits with 255 (master socket absent/dead)."""


class SshCommandError(RuntimeError):
    """Raised when an SSH command fails with a non-255 non-zero exit code."""

    def __init__(self, returncode: int, stderr: str, argv: list[str]) -> None:
        super().__init__(f"ssh failed (rc={returncode}): {stderr.strip()}")
        self.returncode = returncode
        self.stderr = stderr
        self.argv = argv


@dataclass(frozen=True)
class PrecheckProof:
    """Verified evidence required before open_master may invoke colab ProxyCommand."""

    local_record_exists: bool
    server_has_endpoint: bool
    endpoint: str
    fresh_list: bool = True

    @property
    def passed(self) -> bool:
        return bool(
            self.local_record_exists
            and self.server_has_endpoint
            and self.endpoint
            and self.fresh_list
        )


@dataclass(frozen=True)
class MachineSshTarget:
    machine_id: str
    session_name: str
    master_socket: Path
    colab_bin: Path
    ssh_bin: Path
    cred_path: Path
    sessions_path: Path


class CommandRunner(Protocol):
    def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        input_data: bytes | str | None = None,
        timeout: float | None = None,
    ) -> Any: ...


@dataclass(frozen=True)
class SubprocessResult:
    returncode: int
    stdout: str
    stderr: str
    stdout_bytes: bytes | None = None


def _run_background_fork(
    argv: list[str],
    *,
    env: dict[str, str] | None = None,
    cwd: str | None = None,
    timeout: float | None = None,
) -> SubprocessResult:
    """Run a command that forks a long-lived background child (e.g. `ssh -M -f -N` + ProxyCommand).

    Using subprocess.PIPE would hang until timeout waiting for the background ProxyCommand to
    close its inherited stderr fd. An anonymous memfd (or unlinked temp file) lets proc.wait()
    return the instant the parent exits while still capturing full stderr on failure.
    """
    memfd: int | None = None
    tmp_fp: Any = None
    try:
        if hasattr(os, "memfd_create"):
            memfd = os.memfd_create("ssh-master-err")
            err_target: Any = memfd
        else:
            tmp_fp = tempfile.TemporaryFile(mode="w+b")
            err_target = tmp_fp

        proc = subprocess.Popen(
            argv,
            env=env,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=err_target,
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise

        if memfd is not None:
            os.lseek(memfd, 0, os.SEEK_SET)
            chunks: list[bytes] = []
            while True:
                piece = os.read(memfd, 65536)
                if not piece:
                    break
                chunks.append(piece)
            stderr_text = b"".join(chunks).decode("utf-8", errors="replace")
        else:
            tmp_fp.seek(0)
            stderr_text = tmp_fp.read().decode("utf-8", errors="replace")
        return SubprocessResult(returncode=rc, stdout="", stderr=stderr_text)
    finally:
        if memfd is not None:
            os.close(memfd)
        if tmp_fp is not None:
            tmp_fp.close()


class SubprocessRunner:
    """Default production command runner backed by subprocess.run."""

    def run(
        self,
        argv: list[str],
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        input_data: bytes | str | None = None,
        timeout: float | None = None,
    ) -> SubprocessResult:
        if input_data is None and "-M" in argv and "-f" in argv:
            return _run_background_fork(argv, env=env, cwd=cwd, timeout=timeout)
        if isinstance(input_data, bytes):
            proc = subprocess.run(
                argv,
                env=env,
                cwd=cwd,
                input=input_data,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            return SubprocessResult(
                returncode=proc.returncode,
                stdout=proc.stdout.decode("utf-8", errors="replace"),
                stderr=proc.stderr.decode("utf-8", errors="replace"),
                stdout_bytes=proc.stdout,
            )
        proc = subprocess.run(
            argv,
            env=env,
            cwd=cwd,
            input=input_data,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return SubprocessResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
        )


def _mux_base_argv(target: MachineSshTarget) -> list[str]:
    """Shape 2 (no-proxy quad + -F /dev/null): used by EVERY SSH command except open_master."""
    return [
        str(target.ssh_bin),
        "-F",
        "/dev/null",
        "-S",
        str(target.master_socket),
        "-o",
        "ControlMaster=no",
        "-o",
        "ProxyCommand=none",
        "-o",
        "ProxyJump=none",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=5",
        "-o",
        "LogLevel=ERROR",
    ]


def _invalid_host(target: MachineSshTarget) -> str:
    # RFC 6761 guarantees `.invalid` never resolves, so fallback direct connect always fails.
    return f"{target.machine_id}.invalid"


class SshLink:
    """Manages SSH ControlMaster connections and no-proxy mux operations."""

    def __init__(self, runner: CommandRunner | None = None) -> None:
        self._runner: CommandRunner = runner or SubprocessRunner()

    def open_master(
        self,
        target: MachineSshTarget,
        precheck: PrecheckProof | None,
        *,
        timeout: float = 60.0,
    ) -> None:
        """Shape 1: open ControlMaster via colab ProxyCommand. Requires passing PrecheckProof."""
        if not isinstance(precheck, PrecheckProof) or not precheck.passed:
            raise PrecheckFailedError(
                f"refusing open_master for {target.machine_id}: precheck not passed ({precheck!r})"
            )
        proxy_cmd, env = build_proxy_command(
            target.colab_bin,
            target.cred_path,
            target.sessions_path,
            session_name=target.session_name,
        )
        target.master_socket.parent.mkdir(parents=True, exist_ok=True)
        target.master_socket.unlink(missing_ok=True)
        argv = [
            str(target.ssh_bin),
            "-F",
            "/dev/null",
            "-M",
            "-S",
            str(target.master_socket),
            "-f",
            "-N",
            "-o",
            "ControlMaster=yes",
            "-o",
            f"ProxyCommand={proxy_cmd}",
            "-o",
            "BatchMode=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "StreamLocalBindUnlink=yes",
            "-o",
            "StreamLocalBindMask=0177",
            "-o",
            "User=root",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            f"{target.machine_id}.colab",
        ]
        res = self._runner.run(argv, env=env, timeout=timeout)
        if res.returncode != 0:
            raise SshCommandError(res.returncode, res.stderr, argv)

    def _run_mux(
        self,
        argv: list[str],
        *,
        input_data: bytes | str | None = None,
        timeout: float = 30.0,
    ) -> Any:
        res = self._runner.run(argv, input_data=input_data, timeout=timeout)
        if res.returncode == 255:
            raise MasterMissing(res.stderr.strip() or "SSH master connection missing (exit 255)")
        if res.returncode != 0:
            raise SshCommandError(res.returncode, res.stderr, argv)
        return res

    def check(self, target: MachineSshTarget, *, timeout: float = 10.0) -> bool:
        argv = [*_mux_base_argv(target), "-O", "check", _invalid_host(target)]
        res = self._runner.run(argv, timeout=timeout)
        return res.returncode == 0

    def forward(
        self,
        target: MachineSshTarget,
        local_sock: Path,
        vm_port: int,
        *,
        timeout: float = 15.0,
    ) -> None:
        local_sock.parent.mkdir(parents=True, exist_ok=True)
        local_sock.unlink(missing_ok=True)
        argv = [
            *_mux_base_argv(target),
            "-O",
            "forward",
            "-L",
            f"{local_sock}:127.0.0.1:{vm_port}",
            _invalid_host(target),
        ]
        self._run_mux(argv, timeout=timeout)

    def cancel_forward(
        self,
        target: MachineSshTarget,
        local_sock: Path,
        vm_port: int,
        *,
        timeout: float = 15.0,
    ) -> None:
        argv = [
            *_mux_base_argv(target),
            "-O",
            "cancel",
            "-L",
            f"{local_sock}:127.0.0.1:{vm_port}",
            _invalid_host(target),
        ]
        self._run_mux(argv, timeout=timeout)
        local_sock.unlink(missing_ok=True)

    def exit_master(self, target: MachineSshTarget, *, timeout: float = 15.0) -> None:
        argv = [*_mux_base_argv(target), "-O", "exit", _invalid_host(target)]
        self._run_mux(argv, timeout=timeout)

    def run(
        self,
        target: MachineSshTarget,
        remote_cmd: str,
        *,
        input_data: bytes | str | None = None,
        timeout: float = 30.0,
    ) -> str:
        argv = [*_mux_base_argv(target), _invalid_host(target), remote_cmd]
        res = self._run_mux(argv, input_data=input_data, timeout=timeout)
        return str(res.stdout)

    def upload(
        self,
        target: MachineSshTarget,
        tar_bytes: bytes,
        dest_dir: str,
        *,
        timeout: float = 60.0,
    ) -> None:
        remote_cmd = f"mkdir -p {shlex.quote(dest_dir)} && tar -xf - -C {shlex.quote(dest_dir)}"
        argv = [*_mux_base_argv(target), _invalid_host(target), remote_cmd]
        self._run_mux(argv, input_data=tar_bytes, timeout=timeout)
