"""Unit tests for manager/agent_launch.py: a launch of the VM agent counts once its status file shows it."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from manager.agent_launch import AGENT_SHOW_S, LAUNCH_ATTEMPTS, PROBE_INTERVAL_S, CannotLook, launch_agent
from manager.vm import VmStatus
from tests.fixtures.fakes import FakeClock

DEP = "dep-launch-1"
NO_FILE = "ssh failed (rc=1): cat: /content/colab-agent/status.json: No such file or directory"
LOST = "RuntimeError: Connection was lost."


def _status(dep: str) -> VmStatus:
    return VmStatus(
        deployment_id=dep,
        updated_at=0.0,
        phase="preparing",
        steps=(),
        instances=(),
        resources=None,
        idle=None,
        error=None,
        deterministic=False,
        release_reason=None,
        release_error=None,
    )


class _Launch:
    """A `colab exec` launch: alive until stopped (as after a lost connection), or ended with a code."""

    def __init__(self, pid: int, exit_code: int | None) -> None:
        self.pid = pid
        self.exit_code = exit_code
        self.stopped = False

    def poll(self) -> int | None:
        return -15 if self.stopped else self.exit_code


class _Vm:
    """The launches, the status file they lead to, and what each step saw."""

    def __init__(self, td: Path, *, shows_on: int | None, exit_code: int | None = None, other: str | None = None) -> None:
        self.exec_log = td / "m.exec.log"
        self.clock = FakeClock()
        self.shows_on = shows_on  # the launch whose agent writes this deployment's status file
        self.exit_code = exit_code
        self.other = other  # a status file of another deployment, present all along
        self.launches: list[_Launch] = []
        self.stopped: list[int] = []
        self.logs: list[str] = []
        self.waited = 0.0
        self.stop_after_waits: int | None = None
        self.keep = True
        self.blind_for: float | None = None  # seconds from the start during which nothing can be looked at
        self.started = self.clock.now()

    def start(self) -> _Launch:
        n = len(self.launches) + 1
        with open(self.exec_log, "a", encoding="utf-8") as fp:
            fp.write(f"launch {n}\n╰──────╯\n{LOST}\n" if n != self.shows_on else "")
        launch = _Launch(50000 + n, self.exit_code)
        self.launches.append(launch)
        return launch

    def stop(self, launch: _Launch) -> None:
        launch.stopped = True
        self.stopped.append(launch.pid)

    def probe(self) -> VmStatus:
        if self.blind_for is not None and self.clock.now() - self.started < self.blind_for:
            raise CannotLook("SSH 主连接已断开，重新建立失败：master socket missing")
        if self.shows_on is not None and len(self.launches) >= self.shows_on:
            return _status(DEP)
        if self.other is not None:
            return _status(self.other)
        raise RuntimeError(NO_FILE)

    def wait(self, seconds: float) -> bool:
        self.clock.advance(seconds)
        self.waited += seconds
        return self.stop_after_waits is not None and self.waited >= self.stop_after_waits * seconds

    def run(self) -> Any:
        return launch_agent(
            deployment_id=DEP,
            exec_log=self.exec_log,
            start_fn=self.start,
            keep_fn=lambda _p: self.keep,
            stop_fn=self.stop,
            probe_fn=self.probe,
            log_fn=self.logs.append,
            wait_fn=self.wait,
            clock_fn=self.clock.now,
        )


class TestLaunchAgent(unittest.TestCase):
    def test_a_launch_that_lost_its_connection_and_stays_alive_is_ended_and_repeated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), shows_on=2)
            res = vm.run()
            self.assertIs(res.proc, vm.launches[1])
            self.assertIsNone(res.error)
            self.assertEqual(vm.stopped, [50001])  # the stuck first launch, never the one whose agent runs
            self.assertEqual(vm.waited, AGENT_SHOW_S)  # the first launch's whole window, then no wait
            self.assertIn(f"第 1 次启动后 agent 未运行：{AGENT_SHOW_S:.0f} 秒内状态文件未出现", vm.logs[1])
            self.assertIn(NO_FILE, vm.logs[1])
            self.assertIn(f"启动输出最后一行：{LOST}", vm.logs[1])
            self.assertEqual(vm.logs[-1], "远端 agent 已运行（第 2 次启动）")

    def test_a_launch_that_ends_early_is_repeated_without_waiting_out_its_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), shows_on=None, exit_code=1)
            res = vm.run()
            self.assertEqual(vm.waited, 0.0)
            self.assertEqual(len(vm.launches), LAUNCH_ATTEMPTS)
            self.assertIn("启动进程已结束（退出码 1）", res.error or "")

    def test_an_agent_that_never_shows_fails_after_every_launch_with_the_last_launchs_own_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), shows_on=None, other="dep-older")
            res = vm.run()
            self.assertIsNone(res.proc)
            self.assertEqual(vm.stopped, [50001, 50002, 50003])
            self.assertEqual(vm.waited, LAUNCH_ATTEMPTS * AGENT_SHOW_S)
            self.assertIn(f"远端 agent {LAUNCH_ATTEMPTS} 次启动均未运行", res.error or "")
            self.assertIn("状态文件属于另一次部署 dep-older", res.error or "")  # not this deployment's agent
            self.assertIn(f"启动输出最后一行：{LOST}", res.error or "")
            self.assertIn(str(vm.exec_log), res.error or "")

    def test_a_probe_that_cannot_look_is_no_evidence_and_looking_goes_on_past_the_window(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), shows_on=1)
            vm.blind_for = AGENT_SHOW_S + 30  # the agent runs; the connection is back only after the window
            res = vm.run()
            self.assertIs(res.proc, vm.launches[0])
            self.assertEqual((len(vm.launches), vm.stopped), (1, []))  # never judged absent, never relaunched

    def test_a_vm_that_cannot_be_looked_at_for_the_whole_bound_fails_as_such_without_another_launch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), shows_on=None)
            vm.blind_for = float("inf")
            res = vm.run()
            self.assertEqual((len(vm.launches), vm.stopped), (1, []))
            self.assertEqual(vm.waited, LAUNCH_ATTEMPTS * AGENT_SHOW_S)
            self.assertIn(f"{LAUNCH_ATTEMPTS * AGENT_SHOW_S:.0f} 秒内无法查看 VM 上的状态文件，无法确认远端 agent 是否运行", res.error or "")
            self.assertIn("master socket missing", res.error or "")
            self.assertNotIn("均未运行", res.error or "")

    def test_a_machine_stopped_while_launching_is_not_launched_again(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), shows_on=None)
            vm.stop_after_waits = 2
            res = vm.run()
            self.assertTrue(res.stopped)
            self.assertEqual(len(vm.launches), 1)
            self.assertEqual(vm.waited, 2 * PROBE_INTERVAL_S)
            self.assertEqual(vm.stopped, [])  # the stop path ends the launch it finds recorded
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), shows_on=1)
            vm.keep = False  # stopped between the spawn and its record: the launch is ended here
            res = vm.run()
            self.assertTrue(res.stopped)
            self.assertEqual(vm.stopped, [50001])


if __name__ == "__main__":
    unittest.main()
