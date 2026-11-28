"""Zero-unit run of the paid switch run's VM side (tests/real/test_real_switch_cpu.py) on this machine.

Rule, as for the other paid runs: no statement of a paid run executes for the first time on a billed machine. The
packages the paid run uploads are built here as it builds them and resolve their engines; deployment A's plan runs
under the real agent with the real tree-probe engine (tests/real/tree_probe_engine.py), so its process tree, its
stop by request, and the launch that comes after that stop run here as on the VM. What only a Colab kernel shows
(how it runs a second `colab exec`, the cell's end, its module cache) is the paid run's own.
"""

from __future__ import annotations

import io
import json
import os
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from agent.main import run_agent
from agent.protocol import AGENT_LOG_FILENAME, STATUS_FILENAME, STOP_REQUEST_FILENAME
from manager import vm
from tests.real import test_real_switch_cpu as paid_switch
from tests.real.tree_probe_engine import TreeProbeEngine, probe_plan, process_mark


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _marked(deployment_id: str) -> int:
    """Live processes (zombies excluded) whose command line carries the deployment's tree mark."""
    mark = process_mark(deployment_id).encode()
    count = 0
    for proc in Path("/proc").iterdir():
        try:
            if mark in (proc / "cmdline").read_bytes() and (proc / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":
                count += 1
        except OSError:
            continue
    return count


def _end_marked(deployment_id: str) -> None:
    """Whatever of the deployment's tree a failed run left running (its processes lead groups of their own, so they
    outlive this test process)."""
    mark = process_mark(deployment_id).encode()
    for proc in Path("/proc").iterdir():
        try:
            if proc.name.isdigit() and mark in (proc / "cmdline").read_bytes():
                os.kill(int(proc.name), signal.SIGKILL)
        except OSError:
            continue


def _until(condition: Any, within_s: float = 20.0) -> bool:
    give_up_at = time.monotonic() + within_s
    while not condition():
        if time.monotonic() >= give_up_at:
            return False
        time.sleep(0.05)  # polling the agent's files and the process table until the condition holds
    return True


class TestPaidSwitchPackages(unittest.TestCase):
    def test_both_uploaded_bundles_resolve_their_plans_engines(self) -> None:
        """Each package as the paid run uploads it (vm.build_bundle_tar), unpacked as the VM's agent directory."""
        with tempfile.TemporaryDirectory() as td:
            run_dir = Path(td)
            cases = (
                (paid_switch.agent_a, probe_plan("dep-rts-a", "rts1"), "TreeProbeEngine"),
                (paid_switch.agent_b, paid_switch._cpu_test_plan("dep-rts-b", "rts1", idle_minutes=0, disk_need_gib=999999.0), "VllmEngine"),
            )
            for build, plan, expect in cases:
                with self.subTest(build.__name__):
                    bundle = run_dir / f"bundle-{build.__name__}"
                    with tarfile.open(fileobj=io.BytesIO(vm.build_bundle_tar(build(run_dir), plan))) as tar:
                        tar.extractall(bundle, filter="data")
                    code = ("import sys; sys.path.insert(0, sys.argv[1]); from agent.engines import get_engine; "
                            "from agent.plan import load_plan; "
                            "print(type(get_engine(load_plan(sys.argv[1] + '/plan.json').instances[0].engine)).__name__)")
                    out = subprocess.run([sys.executable, "-I", "-c", code, str(bundle)],
                                         capture_output=True, text=True, timeout=60, check=True, cwd=td)
                    self.assertEqual(out.stdout.strip(), expect)
            self.assertIn(paid_switch.B_LINE, (run_dir / "bundle-agent_b" / "agent" / "main.py").read_text(encoding="utf-8"))


@unittest.skipUnless(sys.platform.startswith("linux"), "the agent runs on Linux; reads /proc")
class TestTreeProbeUnderTheAgent(unittest.TestCase):
    def _agent(self, agent_dir: Path, stop: threading.Event) -> dict[str, Any]:
        result: dict[str, Any] = {}

        def run() -> None:
            result["rc"] = run_agent(
                agent_dir / "plan.json", agent_dir=agent_dir, engine_factory=lambda _n: TreeProbeEngine(),
                disk_fn=lambda: (100.0, 10.0, 90.0),
                resources_fn=lambda: {"vram_used_gib": 0.0, "vram_total_gib": 0.0, "ram_used_gib": 1.0,
                                      "ram_total_gib": 16.0, "disk_used_gib": 10.0, "disk_total_gib": 100.0,
                                      "at": time.time()},
                unassign_fn=lambda: result.setdefault("released", True),
                sleep_fn=lambda s: time.sleep(min(s, 0.1)), stop_event=stop, heartbeat_interval_s=0.1,
            )

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        result["thread"] = thread
        return result

    def test_deployment_a_runs_its_tree_its_stop_ends_all_of_it_and_a_launch_after_it_starts_nothing(self) -> None:
        dep = "dep-rts-a"
        self.addCleanup(_end_marked, dep)  # runs last
        with tempfile.TemporaryDirectory() as td, mock.patch("agent.plan.BASE_PORT", _free_port()):
            agent_dir = Path(td)
            (agent_dir / "plan.json").write_text(json.dumps(probe_plan(dep, "rts1")), encoding="utf-8")
            stop = threading.Event()
            self.addCleanup(stop.set)
            status = agent_dir / STATUS_FILENAME
            run = self._agent(agent_dir, stop)
            self.assertTrue(_until(lambda: status.exists() and json.loads(status.read_text(encoding="utf-8"))["phase"] == "ready"))
            self.assertEqual(_marked(dep), 2)  # the main process and the worker it started

            (agent_dir / STOP_REQUEST_FILENAME).write_text(dep + "\n", encoding="utf-8")
            run["thread"].join(timeout=30)
            self.assertFalse(run["thread"].is_alive())
            stopped = json.loads(status.read_text(encoding="utf-8"))
            self.assertEqual((run["rc"], stopped["phase"], stopped["error"], run.get("released")), (0, "stopped", None, None))
            self.assertTrue(_until(lambda: _marked(dep) == 0), "a process of the tree outlived the stop")

            stop_again = threading.Event()
            self.addCleanup(stop_again.set)
            again = self._agent(agent_dir, stop_again)  # the launch queued behind the stopped agent's cell
            again["thread"].join(timeout=10)
            self.assertEqual(again["rc"], 0)
            self.assertEqual(json.loads(status.read_text(encoding="utf-8")), stopped)
            self.assertIn(paid_switch.STOP_LINE, (agent_dir / AGENT_LOG_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(_marked(dep), 0)


if __name__ == "__main__":
    unittest.main()
