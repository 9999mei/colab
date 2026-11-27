"""The take-over service (manager/takeover.py): the inspection's lifecycle and its certain close, one at a time per
machine with the take-over, the kept result, the refusal rules, and the startup sweep.

The session records go through the colab CLI's real state store on a temp file; the processes an inspection must
end are real child processes carrying its command-line tokens; SSH itself is a FakeRunner."""

from __future__ import annotations

import signal
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from manager import colab_lib, procs, takeover
from manager.catalog import GpuSpec
from manager.colab_lib import ServerAssignment
from manager.contract import ApiError, ErrorCode
from manager.deploy_models import TakeoverFacts
from manager.ssh_link import SshCommandError, SshLink
from manager.takeover import TakeoverService, gpu_figure, offered, refusal
from manager.vm_inspect import GpuReading, Inspection, InspectionError
from tests.fixtures.fakes import CommandResult, FakeClock, FakeRunner, RecordedCall, make_test_config

ACCOUNT = "a1@example.test"
A100 = ServerAssignment("m-s-a100", "A100", "GPU", "STANDARD", "tok", "https://p.example.test")
CPU = ServerAssignment("m-s-cpu", "NONE", "CPU", "STANDARD", "tok", "https://p.example.test")
INSP_HEX = "1a2b3c4d"

PROBE = Inspection(  # the A100 of logic §3's probe
    gpus=(GpuReading("NVIDIA A100-SXM4-80GB", 81920.0, 0.0),),
    gpu_note=None,
    ram_total_gib=167.0,
    disk_total_bytes=253_000_000_000,
    disk_free_bytes=247_000_000_000,
    agent_pid=None,
    agent_deployment_id=None,
    leftovers=(),
)


def _inspection(**changes: Any) -> Inspection:
    return Inspection(**{**PROBE.__dict__, **changes})


def _ssh_answer(exit_rc: int = 0) -> Any:
    def answer(call: RecordedCall) -> CommandResult:
        if "-O" in call.argv and "exit" in call.argv:
            return CommandResult(returncode=exit_rc, stderr="" if exit_rc == 0 else "Control socket connect: refused")
        return CommandResult()

    return answer


def _stand_in(test: unittest.TestCase, *args: str, exits_after: float = 120) -> subprocess.Popen:
    """A live process whose command line carries `args`, as a master or bridge would; it ends by itself after
    `exits_after` seconds (a closing bridge), or is still there (one left running)."""
    proc = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({exits_after})", *args])
    test.addCleanup(proc.wait)
    test.addCleanup(proc.kill)
    return proc


class _Env:
    """A TakeoverService over a temp config, one account whose list the test sets, and a scripted inspection."""

    def __init__(self, test: unittest.TestCase, root: Path, *, exit_rc: int = 0,
                 end_matching_fn: Any = procs.end_matching) -> None:
        self.config = make_test_config(root)
        self.config.accounts_dir.mkdir(parents=True, exist_ok=True)
        self.config.account_cred_path(ACCOUNT).write_text("{}", encoding="utf-8")  # the proxy command needs it
        self.runner = FakeRunner(handler=_ssh_answer(exit_rc))
        self.clock = FakeClock()
        self.listed: list[ServerAssignment] = [A100, CPU]
        self.managed: set[str] = set()
        self.releasing: set[str] = set()
        self.events: list[str] = []
        self.inspection: Inspection | Exception = PROBE
        self.inspect_calls = 0
        self.on_inspect: Any = None
        self.service = TakeoverService(
            config=self.config,
            ssh=SshLink(runner=self.runner),
            account_emails=lambda: [ACCOUNT],
            refresh_account=self._refresh,
            listed_unmanaged=lambda _acct, ep: next(
                (a for a in self.listed if a.endpoint == ep and ep not in self.managed), None
            ),
            is_being_released=lambda _acct, ep: ep in self.releasing,
            inspect_fn=self._inspect,
            end_matching_fn=end_matching_fn,
            new_id_fn=lambda: INSP_HEX,
            clock_fn=self.clock.now,
        )

    @property
    def sessions_path(self) -> Path:
        return self.config.account_sessions_path(ACCOUNT)

    @property
    def socket(self) -> Path:
        return self.config.master_socket(f"insp-{INSP_HEX}")

    def _refresh(self, account: str) -> list[ServerAssignment]:
        self.events.append(f"list {account}")
        return list(self.listed)

    def _inspect(self, _ssh: SshLink, target: Any) -> Inspection:
        self.inspect_calls += 1
        self.events.append("inspect")
        self.record_during = colab_lib.get_local_session(self.sessions_path, target.session_name)
        target.master_socket.parent.mkdir(parents=True, exist_ok=True)
        target.master_socket.write_bytes(b"")  # as the master's socket would be
        if self.on_inspect is not None:
            self.on_inspect()
        if isinstance(self.inspection, Exception):
            raise self.inspection
        return self.inspection

    def ssh_verbs(self) -> list[str]:
        return ["open" if "-M" in c.argv else c.argv[c.argv.index("-O") + 1] for c in self.runner.calls]

    def master_tokens(self) -> list[str]:
        return ["-S", str(self.socket), f"insp-{INSP_HEX}.colab"]

    def bridge_tokens(self) -> list[str]:
        return ["--config", str(self.sessions_path.resolve()), "ssh", "--proxy-mode", "-s", f"cm-insp-{INSP_HEX}"]


class TestRules(unittest.TestCase):
    def test_only_an_nvidia_gpu_accelerator_is_offered(self) -> None:
        for accelerator in ("NONE", "V5E1", "V6E1"):
            self.assertEqual(offered(accelerator).model_dump(),
                             {"allowed": False, "reason": "不是 NVIDIA GPU 机器，不能接管"})
        for accelerator in ("A100", "H100", "L4", "T4", "G4"):
            self.assertEqual(offered(accelerator).model_dump(), {"allowed": True, "reason": None})

    def test_the_refusal_rules_in_order(self) -> None:
        cases = [
            (_inspection(gpus=(), gpu_note="nvidia-smi 不存在"), "没有 NVIDIA GPU（nvidia-smi 不存在）"),
            (_inspection(gpus=PROBE.gpus * 2), "有 2 块 GPU，只支持 1 块"),
            (_inspection(gpus=(GpuReading("NVIDIA L4", 23034.0, 1025.0),)), "显存已被占用 1.0 GiB"),
            (_inspection(agent_pid=812, agent_deployment_id="dep-old"), "机器上有正在运行的代理（部署 dep-old）"),
            (_inspection(agent_pid=0), "机器上有正在运行的代理（部署 未知）"),  # a pid is never judged by truth
            (_inspection(gpus=(GpuReading("NVIDIA L4", 23034.0, 1024.0),)), None),  # exactly 1.0 GiB used
            (_inspection(leftovers=("/content/colab-agent", "/content/models")), None),  # shown, cleared later
        ]
        for inspection, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(refusal(inspection), expected)

    def test_the_view_names_an_agent_only_while_one_holds_its_lock(self) -> None:
        def view(**changes: Any) -> Any:
            insp = _inspection(**changes)
            return takeover.InspectionResult(ACCOUNT, A100.endpoint, "A100", insp, 1.0, 601.0, refusal(insp)).view()

        self.assertIsNone(view(agent_deployment_id="dep-old").agent_deployment_id)  # a dead agent's status file
        self.assertEqual(view(agent_pid=812, agent_deployment_id="dep-old").agent_deployment_id, "dep-old")
        none = view(gpus=(), gpu_note="nvidia-smi 不存在")
        self.assertEqual((none.gpu_name, none.gpu_count, none.vram_total_gib, none.refusal),
                         (None, 0, None, "没有 NVIDIA GPU（nvidia-smi 不存在）"))

    def test_the_figure_is_the_listed_id_the_measured_card_and_the_free_disk(self) -> None:
        self.assertEqual(gpu_figure(PROBE, "A100"), GpuSpec(id="A100", vram_gib=80.0, disk_gib=230.04,
                                                            disk_estimated=False))


class TestInspection(unittest.TestCase):
    def test_an_inspection_measures_and_leaves_nothing_behind(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td))
            result = env.service.inspect(ACCOUNT, A100.endpoint)
            self.assertEqual((result.accelerator, result.refusal, result.inspection), ("A100", None, PROBE))
            self.assertEqual(result.expires_at - result.inspected_at, 600.0)
            self.assertIsNotNone(env.record_during)  # the session record existed while connected
            self.assertIsNone(colab_lib.get_local_session(env.sessions_path, f"cm-insp-{INSP_HEX}"))
            self.assertFalse(env.socket.exists())
            self.assertEqual(env.ssh_verbs(), ["open", "exit"])
            self.assertEqual(env.events, [f"list {ACCOUNT}", "inspect"])
            self.assertIs(env.service.fresh_result(ACCOUNT, A100.endpoint), result)

    def test_every_failure_still_closes_and_keeps_nothing(self) -> None:
        cases = [
            ("open", SshCommandError(1, "kex_exchange_identification: Connection closed", ["ssh"]), ["open"]),
            ("measure", InspectionError("nvidia-smi 没有结束：timed out after 20 s"), ["open", "exit"]),
        ]
        for what, exc, verbs in cases:
            with self.subTest(what=what), tempfile.TemporaryDirectory() as td:
                env = _Env(self, Path(td))
                if what == "open":
                    env.runner.enqueue(CommandResult(returncode=1, stderr=str(exc.stderr)))
                else:
                    env.inspection = exc
                with self.assertRaises(ApiError) as caught:
                    env.service.inspect(ACCOUNT, A100.endpoint)
                self.assertEqual(caught.exception.code, ErrorCode.vm_unreachable)
                self.assertIn("检查这台机器失败", str(caught.exception))
                self.assertEqual(env.ssh_verbs(), verbs)
                self.assertIsNone(colab_lib.get_local_session(env.sessions_path, f"cm-insp-{INSP_HEX}"))
                self.assertFalse(env.socket.exists())
                self.assertIsNone(env.service.fresh_result(ACCOUNT, A100.endpoint))

    def test_a_refused_machine_is_answered_and_forgotten(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td))
            env.inspection = _inspection(gpus=(GpuReading("NVIDIA A100-SXM4-80GB", 81920.0, 6144.0),))
            result = env.service.inspect(ACCOUNT, A100.endpoint)
            self.assertEqual(result.refusal, "显存已被占用 6.0 GiB")
            self.assertIsNone(env.service.fresh_result(ACCOUNT, A100.endpoint))
            with self.assertRaises(ApiError) as caught:
                env.service.take_over(ACCOUNT, A100.endpoint, lambda *_a: self.fail("claimed a refused machine"))
            self.assertEqual(caught.exception.code, ErrorCode.inspection_required)
            env.inspection = PROBE  # the user freed the memory: the next press inspects again
            self.assertIsNone(env.service.inspect(ACCOUNT, A100.endpoint).refusal)
            self.assertEqual(env.inspect_calls, 2)

    def test_a_failed_exit_ends_the_inspections_processes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td), exit_rc=1)
            master = _stand_in(self, *env.master_tokens())
            bridge = _stand_in(self, *env.bridge_tokens())
            with self.assertRaises(ApiError) as caught:
                env.service.inspect(ACCOUNT, A100.endpoint)
            self.assertEqual(caught.exception.code, ErrorCode.vm_unreachable)
            self.assertIsNotNone(master.wait(timeout=10))  # ended, not left holding the session slot
            self.assertIsNotNone(bridge.wait(timeout=10))
            self.assertIsNone(colab_lib.get_local_session(env.sessions_path, f"cm-insp-{INSP_HEX}"))

    def test_processes_ending_on_their_own_soon_after_the_exit_are_a_clean_close(self) -> None:
        """OpenSSH's -O exit returns before the master has gone, and the bridge ends after it: not a forced close."""
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td))
            master = _stand_in(self, *env.master_tokens(), exits_after=0.5)
            bridge = _stand_in(self, *env.bridge_tokens(), exits_after=takeover.SELF_EXIT_WAIT_S - 2)
            self.assertIsNone(env.service.inspect(ACCOUNT, A100.endpoint).refusal)  # a result, kept
            self.assertEqual((master.wait(timeout=10), bridge.wait(timeout=10)), (0, 0))  # never signalled

    def test_a_forced_close_keeps_no_result_and_the_take_over_needs_an_inspection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td))  # the exit itself works; the bridge outlives the wait for it
            bridge = _stand_in(self, *env.bridge_tokens(), exits_after=takeover.SELF_EXIT_WAIT_S + 10)
            with self.assertRaises(ApiError) as caught:
                env.service.inspect(ACCOUNT, A100.endpoint)
            self.assertEqual((caught.exception.code, caught.exception.message),
                             (ErrorCode.vm_unreachable, "这次检查的连接未能正常关闭，请过几分钟再检查这台机器"))
            self.assertEqual(bridge.wait(timeout=10), -signal.SIGTERM)  # signalled once the wait was over
            with self.assertRaises(ApiError) as caught:
                env.service.take_over(ACCOUNT, A100.endpoint, lambda *_a: self.fail("claimed without a result"))
            self.assertEqual(caught.exception.code, ErrorCode.inspection_required)

    def test_a_failing_process_list_still_removes_the_record_and_the_socket(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            def ps_fails(*_a: Any, **_k: Any) -> Any:
                raise RuntimeError("ps 列出进程失败（退出码 1）：ps: boom")

            env = _Env(self, Path(td), end_matching_fn=ps_fails)
            with self.assertRaisesRegex(RuntimeError, "ps 列出进程失败"):
                env.service.inspect(ACCOUNT, A100.endpoint)
            self.assertIsNone(colab_lib.get_local_session(env.sessions_path, f"cm-insp-{INSP_HEX}"))
            self.assertFalse(env.socket.exists())

    def test_a_machine_that_cannot_be_inspected_is_refused_before_connecting(self) -> None:
        cases = [
            ("gone", lambda env: env.listed.remove(A100), ErrorCode.not_unmanaged, "这台机器已不在账号下"),
            ("managed", lambda env: env.managed.add(A100.endpoint), ErrorCode.not_unmanaged, "不在未受管理机器列表中"),
            ("releasing", lambda env: env.releasing.add(A100.endpoint), ErrorCode.not_unmanaged, "这台机器正在释放"),
        ]
        for what, arrange, code, text in cases:
            with self.subTest(what=what), tempfile.TemporaryDirectory() as td:
                env = _Env(self, Path(td))
                arrange(env)
                with self.assertRaises(ApiError) as caught:
                    env.service.inspect(ACCOUNT, A100.endpoint)
                self.assertEqual(caught.exception.code, code)
                self.assertIn(text, str(caught.exception))
                self.assertEqual(env.runner.calls, [])
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td))
            with self.assertRaisesRegex(ApiError, "不是 NVIDIA GPU 机器，不能接管") as caught:
                env.service.inspect(ACCOUNT, CPU.endpoint)
            self.assertEqual((caught.exception.code, env.runner.calls), (ErrorCode.not_offered, []))

    def test_a_result_lasts_ten_minutes_and_goes_with_the_machine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td))
            env.service.inspect(ACCOUNT, A100.endpoint)
            env.clock.advance(599)
            self.assertEqual(env.service.check_figure(ACCOUNT, A100.endpoint)[1].vram_gib, 80.0)
            env.clock.advance(1)
            with self.assertRaises(ApiError) as caught:
                env.service.check_figure(ACCOUNT, A100.endpoint)
            self.assertEqual(caught.exception.code, ErrorCode.inspection_required)

            env.clock.advance(-600)  # a fresh result again, then the machine leaves the account
            env.service.inspect(ACCOUNT, A100.endpoint)
            env.listed = [CPU]
            with self.assertRaises(ApiError):
                env.service.inspect(ACCOUNT, A100.endpoint)
            self.assertIsNone(env.service.fresh_result(ACCOUNT, A100.endpoint))


class TestOneAtATime(unittest.TestCase):
    def _blocked_inspection(self, env: _Env) -> tuple[threading.Event, threading.Event, list[Any]]:
        inside, release = threading.Event(), threading.Event()

        def block() -> None:
            inside.set()
            self.assertTrue(release.wait(timeout=10))

        env.on_inspect = block
        results: list[Any] = []
        threading.Thread(target=lambda: results.append(env.service.inspect(ACCOUNT, A100.endpoint)),
                         daemon=True).start()
        self.assertTrue(inside.wait(timeout=10))
        env.on_inspect = None
        return inside, release, results

    def test_a_second_inspection_waits_and_gets_the_first_result(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td))
            _inside, release, results = self._blocked_inspection(env)
            second: list[Any] = []
            waiter = threading.Thread(target=lambda: second.append(env.service.inspect(ACCOUNT, A100.endpoint)))
            waiter.start()
            waiter.join(timeout=0.3)
            self.assertTrue(waiter.is_alive())  # waiting on the machine's lock
            release.set()
            waiter.join(timeout=10)
            self.assertEqual(env.inspect_calls, 1)
            self.assertIs(second[0], results[0])

    def test_a_take_over_waits_for_a_running_inspection_of_the_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td))
            _inside, release, _results = self._blocked_inspection(env)
            claimed: list[Any] = []

            def claim(assignment: ServerAssignment, figure: GpuSpec, facts: TakeoverFacts) -> str:
                env.events.append("claim")
                claimed.append((assignment, figure, facts))
                return "adhoc-m1-0001"

            taker = threading.Thread(target=lambda: env.service.take_over(ACCOUNT, A100.endpoint, claim))
            taker.start()
            taker.join(timeout=0.3)
            self.assertEqual(env.events, [f"list {ACCOUNT}", "inspect"])  # nothing of the take-over yet
            release.set()
            taker.join(timeout=10)
            # its fresh list only after the inspection had closed its connection
            self.assertEqual(env.events, [f"list {ACCOUNT}", "inspect", f"list {ACCOUNT}", "claim"])
            self.assertEqual(env.ssh_verbs(), ["open", "exit"])
            assignment, figure, facts = claimed[0]
            self.assertEqual((assignment, figure.vram_gib), (A100, 80.0))
            self.assertEqual((facts.gpu_name, facts.vram_total_gib, facts.disk_free_gib), ("NVIDIA A100-SXM4-80GB", 80.0, 230.04))
            self.assertIsNone(env.service.fresh_result(ACCOUNT, A100.endpoint))  # consumed


class TestSweep(unittest.TestCase):
    def test_the_sweep_ends_processes_left_by_a_crash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(self, Path(td))
            ssh_dir = env.config.ssh_dir
            ssh_dir.mkdir(parents=True, exist_ok=True)
            master = _stand_in(self, *env.master_tokens())
            bridge = _stand_in(self, *env.bridge_tokens())
            record_master = _stand_in(self, "-S", str(ssh_dir / "p-1a2b3c-m1-0001.sock"), "p-1a2b3c-m1-0001.colab")
            env.socket.write_bytes(b"")
            (ssh_dir / "p-1a2b3c-m1-0001.sock").write_bytes(b"")
            for name in (f"cm-insp-{INSP_HEX}", "cm-p-1a2b3c-m1-deadbeef"):
                colab_lib.adopt_session(env.sessions_path, name, A100)

            env.service.sweep()

            self.assertIsNotNone(master.wait(timeout=10))
            self.assertIsNotNone(bridge.wait(timeout=10))
            self.assertIsNone(record_master.poll())  # a record's master is not the sweep's
            self.assertEqual(sorted(p.name for p in ssh_dir.iterdir()), ["p-1a2b3c-m1-0001.sock"])
            self.assertIsNone(colab_lib.get_local_session(env.sessions_path, f"cm-insp-{INSP_HEX}"))
            self.assertIsNotNone(colab_lib.get_local_session(env.sessions_path, "cm-p-1a2b3c-m1-deadbeef"))


if __name__ == "__main__":
    unittest.main()
