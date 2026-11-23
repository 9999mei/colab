"""Unit tests for manager/vm.py (bundle tar, strict status parsing, offset logs, idle-minutes)."""

from __future__ import annotations

import contextlib
import io
import json
import shlex
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import protocol
from manager import vm
from manager.ssh_link import MachineSshTarget, SshLink
from tests.fixtures.fakes import CommandResult, FakeRunner


def _valid_status_dict() -> dict:
    return {
        "deployment_id": "dep-1234",
        "updated_at": 1700000000.0,
        "phase": "ready",
        "steps": [{"key": "install:vllm", "state": "done", "progress": None}],
        "instances": [
            {
                "entry_id": "qwen3-8b-fp8",
                "port": 8001,
                "state": "ready",
                "error": None,
                "busy": False,
                "activity": "idle",
                "view": {"running": 0},
            }
        ],
        "resources": {
            "vram_used_gib": 12.0,
            "vram_total_gib": 96.0,
            "ram_used_gib": 10.0,
            "ram_total_gib": 180.0,
            "disk_used_gib": 25.0,
            "disk_total_gib": 235.0,
            "at": 1700000000.0,
        },
        "idle": {
            "minutes": 30,
            "idle_seconds": 120.0,
            "kind": "serving_idle",
            "since": 1699999880.0,
        },
        "error": None,
        "deterministic": False,
        "release_reason": None,
        "release_error": None,
    }


def _target(base: Path) -> MachineSshTarget:
    cred = base / "acct.json"
    cred.write_text("{}", encoding="utf-8")
    return MachineSshTarget(
        machine_id="p1-m1",
        session_name="cm-p1-m1-1234",
        master_socket=base / "p1-m1.sock",
        colab_bin=base / "fake-colab",
        ssh_bin=base / "fake-ssh",
        cred_path=cred,
        sessions_path=base / "acct.sessions.json",
    )


class TestVm(unittest.TestCase):
    def test_parse_status_valid_strict(self) -> None:
        raw = json.dumps(_valid_status_dict())
        st = vm.parse_status(raw)
        self.assertEqual(st.deployment_id, "dep-1234")
        self.assertEqual(st.phase, "ready")
        self.assertEqual(st.instances[0]["port"], 8001)
        self.assertEqual(st.idle["minutes"], 30)

    def test_parse_status_rejects_missing_or_extra_keys_and_bad_enum(self) -> None:
        missing = _valid_status_dict()
        del missing["release_error"]
        with self.assertRaises(vm.VmProtocolError):
            vm.parse_status(json.dumps(missing))

        extra = _valid_status_dict()
        extra["unexpected_field"] = 1
        with self.assertRaises(vm.VmProtocolError):
            vm.parse_status(json.dumps(extra))

        bad_phase = _valid_status_dict()
        bad_phase["phase"] = "bogus"
        with self.assertRaises(vm.VmProtocolError):
            vm.parse_status(json.dumps(bad_phase))

    def test_build_bundle_tar_contains_agent_package_and_plan_without_pycache(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        tar_bytes = vm.build_bundle_tar(
            repo_root / "agent",
            {"deployment_id": "dep1", "instances": []},
            extra_files={"workflows/demo.json": b"{}"},
        )
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r") as tf:
            names = tf.getnames()
            self.assertIn("agent/main.py", names)
            self.assertIn("agent/protocol.py", names)
            self.assertIn("agent/engines/vllm.py", names)
            self.assertIn(protocol.PLAN_FILENAME, names)
            self.assertIn("workflows/demo.json", names)
            self.assertFalse(any("__pycache__" in n or n.endswith(".pyc") for n in names))
            plan_doc = json.loads(tf.extractfile(protocol.PLAN_FILENAME).read().decode("utf-8"))
            self.assertEqual(plan_doc["deployment_id"], "dep1")

    def test_read_log_offset_and_filename_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = _target(base)
            log_file = base / "agent.log"
            log_file.write_text("line1\nline2\nline3\n", encoding="utf-8")

            # Execute the ACTUAL remote Python script emitted by vm.read_log against real temp files!
            def run_remote_script(call):
                tokens = shlex.split(call.argv[-1])
                self.assertEqual(tokens[:2], ["python3", "-c"])
                code_str = tokens[2]
                compiled = compile(code_str, "<vm_read_log>", "exec")
                remote_target = Path(tokens[3])
                local_mapped = base / remote_target.name
                buf = io.StringIO()
                with (
                    patch.object(sys, "argv", ["<vm_read_log>", str(local_mapped), tokens[4], tokens[5]]),
                    contextlib.redirect_stdout(buf),
                ):
                    exec(compiled, {})  # noqa: S102
                return CommandResult(stdout=buf.getvalue())

            runner = FakeRunner(handler=run_remote_script)
            ssh = SshLink(runner)

            # 1. Existing file from offset=0 with max_bytes cap
            t1, n1 = vm.read_log(ssh, target, "agent.log", offset=0, max_bytes=6)
            self.assertEqual(t1, "line1\n")
            self.assertEqual(n1, 6)

            # 2. Incremental offset
            t2, n2 = vm.read_log(ssh, target, "agent.log", offset=n1)
            self.assertEqual(t2, "line2\nline3\n")
            self.assertEqual(n2, 18)

            # 3. Rotated/shrunk file (offset > file size resets to 0)
            log_file.write_text("new\n", encoding="utf-8")
            t3, n3 = vm.read_log(ssh, target, "agent.log", offset=n2)
            self.assertEqual(t3, "new\n")
            self.assertEqual(n3, 4)

            # 4. Missing file returns empty text and next=0
            t4, n4 = vm.read_log(ssh, target, "missing.log", offset=10)
            self.assertEqual(t4, "")
            self.assertEqual(n4, 0)

            calls_before = len(runner.calls)
            with self.assertRaises(ValueError) as ctx:
                vm.read_log(ssh, target, "../etc/passwd")
            self.assertNotIsInstance(ctx.exception, vm.VmProtocolError)
            self.assertEqual(len(runner.calls), calls_before)

    def test_write_idle_minutes_validates_and_writes_atomic_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = _target(Path(td))
            runner = FakeRunner()
            ssh = SshLink(runner)

            vm.write_idle_minutes(ssh, target, 60)
            self.assertEqual(len(runner.calls), 1)
            remote_cmd = runner.calls[0].argv[-1]
            self.assertIn("60", remote_cmd)
            self.assertIn("/content/colab-agent/idle-minutes.tmp", remote_cmd)
            self.assertIn("mv -f", remote_cmd)

            with self.assertRaises(ValueError):
                vm.write_idle_minutes(ssh, target, 25)


if __name__ == "__main__":
    unittest.main()
