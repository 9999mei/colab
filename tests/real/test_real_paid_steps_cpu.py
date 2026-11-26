"""Zero-unit run of the paid tests' whole post-deployment code (precondition of every paid run).

Rule: no statement of a paid run's post-deployment code executes for the first time on a billed machine.
Each paid run's after_deploy (image, video, combined, language model) is what its _run calls once the
machine is running; here the same function runs, with the same output handling and the same assertions,
inside a real PaidSession (entered and exited: its budget watch, require_room, its stop through the manager,
the settle window, and the PROOF line), against a manager started as the paid runs start it. Only the
outermost external effects are stand-ins, all of them ones the project already has:
  - the instance: a local CPU ComfyUI with the real colab_routers and the stand-ins for the heavy model nodes
    (test_real_image_cpu / test_real_video_cpu); for the language model, a handler-driven Unix-socket server
    (tests/fixtures/fakes.py start_unix_http_server, as tests/unit/test_gateway.py uses one) answering each
    request kind in vLLM's shapes (tests/real/llm_answers.py, the same answers its unit test checks);
  - the VM over SSH: the manager's SshLink runs on tests/fixtures/fakes.py FakeRunner (as the deploy unit
    tests use it), which records each command and answers it from _ScriptedVm below;
  - the Colab account: tests/fixtures/fakes.py FakeColabAccount (the paid-session unit tests' account), for
    the session (paid.colab_lib) and for the manager (build_real_app's account), listing the machine's
    session until it is released or the VM releases itself.
Four machines, as the four paid runs deploy: the image model, the video model, both on one machine (the
combined run's catalog), and the language model.

Where an assertion cannot hold against a stand-in, it is a hook the paid run passes and this run does not:
check_size (image) and check_video (video), the sizes only the real weights produce. Everything else runs.
What only a real machine shows: the real models' outputs and speed, a real deployment's log, the VM's real
answers over SSH (files, agent pid, figures, its own release), and the real account's rate and emptying.

Run: TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v tests.real.test_real_paid_steps_cpu
"""

from __future__ import annotations

import json
import os
import time
import unittest
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from unittest import mock

from manager.colab_lib import ServerAssignment
from manager.contract import LogSource
from manager.logbook import DEFAULT_INITIAL_LINES
from scripts.gate import comfy_cpu
from tests.fixtures.fakes import CommandResult, FakeColabAccount, FakeRunner, start_unix_http_server
from tests.real import isolated_real_dir, llm_answers, paid, persist_running_machine
from tests.real import test_real_combined_gpu as combined
from tests.real import test_real_image_gpu as image_checks
from tests.real import test_real_llm_gpu as llm_checks
from tests.real import test_real_video_gpu as video_checks
from tests.real.paid import PaidSession, Timing, choose_gpu, run_config, start_manager, stop_manager
from tests.real.test_real_comfy_cpu import _http_call, _UnixToTcpBridge
from tests.real.test_real_image_cpu import start_stand_in_image_instance
from tests.real.test_real_video_cpu import StandInInstance, _stop_proc, start_stand_in_video_instance

ACCOUNT = "paid-steps@example.test"
# The paid timing, shortened where it waits on Colab (each read is answered at once here).
ZERO = Timing(check_s=1.0, read_timeout_s=2.0, release_allowance_s=0.0, settle_s=1.0, quiet_settle_s=0.2,
              list_interval_s=0.1, children_wait_s=3.0, stale_tolerance_s=900.0)
# The machine's log a real deployment writes (manager/deploy.py, manager/agent_launch.py, the agent), as long as
# one is: the launch lines first, then more install and download lines than the page's first read returns
# (DEFAULT_INITIAL_LINES; a real image deployment logged 172 between them), then READY.
DEPLOYMENT_LOG = (
    (LogSource.local, "本机", "已上传代理包"),
    (LogSource.local, "本机", "第 1/3 次启动远端 agent，等待它写出状态文件（最多 120 秒）"),
    (LogSource.local, "本机", "远端 agent 已运行（第 1 次启动）"),
    *((LogSource.agent, "agent", f"    下载权重 {i}/{DEFAULT_INITIAL_LINES + 50}") for i in range(1, DEFAULT_INITIAL_LINES + 51)),
    (LogSource.agent, "agent", "[00:11:30] READY"),
)


@dataclass
class _ScriptedVm:
    """The VM's answers to the manager's SSH commands, by command; each command is recorded by FakeRunner."""

    account: FakeColabAccount
    status: dict[str, Any] = field(default_factory=dict)  # status.json once the machine exists (without updated_at)
    unscripted: list[str] = field(default_factory=list)

    def answer(self, call: Any) -> CommandResult:
        argv, cmd = call.argv, call.argv[-1]
        if "-O" in argv:  # the master: check, exit
            return CommandResult()
        if "cat /content/colab-agent/status.json" in cmd:
            return CommandResult(stdout=json.dumps({**self.status, "updated_at": time.time()}))
        if "cat /content/colab-agent/agent.lock" in cmd:
            return CommandResult(stdout="4242\n")
        if cmd == paid.IDLE_LIMIT_ONE_MINUTE:
            self.account.live = []  # the agent then releases the VM by itself (after a minute on a real one)
            return CommandResult()
        if cmd.startswith("nvidia-smi"):
            return CommandResult(stdout="NVIDIA L4, 580.82.07, 23034 MiB, 0 MiB\n")
        if "MemTotal" in cmd:
            return CommandResult(stdout="53.0GiB")
        if "disk_usage" in cmd:
            return CommandResult(stdout="free=200.0GiB of 235.7GiB\n")
        if "consolesmoke_" in cmd:  # the self-test's cleanup, and the check that nothing is left
            return CommandResult()
        if "'next'" in cmd:  # the agent log read (vm.read_log): nothing new
            return CommandResult(stdout='{"text": "", "next": 0}')
        self.unscripted.append(cmd)
        return CommandResult()


@dataclass(frozen=True)
class Machine:
    """A paid run's state after its deployment, as the zero-unit run sets it up."""

    app: Any
    srv: Any
    mid: str
    session: PaidSession
    run_dir: Path
    cfg: Any
    start: Any  # how this run starts a manager (offline, the scripted VM, the stand-in account)
    account: FakeColabAccount
    vm: _ScriptedVm


class TestRealPaidStepsCpu(unittest.TestCase):
    work: Path
    image: StandInInstance
    video: StandInInstance
    _stack: ExitStack

    @classmethod
    def setUpClass(cls) -> None:
        missing = comfy_cpu.missing()
        if missing is not None:
            raise unittest.SkipTest(missing)
        cls._stack = ExitStack()
        cls.work = cls._stack.enter_context(isolated_real_dir("paid-steps"))
        cls.image = start_stand_in_image_instance(cls.work / "image-instance")
        cls._stack.callback(_stop_proc, cls.image.proc)
        cls.video = start_stand_in_video_instance(cls.work / "video-instance", deployment_id="dep-paid-steps")
        cls._stack.callback(_stop_proc, cls.video.proc)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._stack.close()

    @contextmanager
    def _paid_run(
        self, name: str, gpu_var: str, models: list[str], changes: tuple[Any, ...] = (), *, default_gpu: str = "G4"
    ) -> Iterator[Machine]:
        """A paid run from its session's start to its end, around its machine as a finished deployment leaves
        it: the session refuses an account that already lists a session, so the machine's appears after."""
        run_dir = self.work / name
        run_dir.mkdir()
        account = FakeColabAccount([100.0], rate=0.5)
        vm = _ScriptedVm(account)
        with mock.patch.object(paid, "colab_lib", account), \
                PaidSession(name, run_dir / "no-credentials.json", 5.0, account=ACCOUNT, timing=ZERO) as session:
            with mock.patch.dict(os.environ, {gpu_var: default_gpu}):  # each paid run's default GPU
                gpu = choose_gpu(gpu_var, models, run_dir, changes, default=default_gpu)
            cfg = run_config(run_dir, gpu)
            start = partial(start_manager, offline=True, account=account, ssh_runner=FakeRunner(handler=vm.answer))
            app, srv = start(cfg)
            session.attach(app)
            try:
                endpoint = f"m-zero-{name}"
                mid = persist_running_machine(app, ACCOUNT, self._instances(name, models), endpoint=endpoint)
                rec = app.deploy.get_record(mid)
                vm.status = _status(rec)
                account.live = [ServerAssignment(endpoint, "L4", "GPU", "STANDARD", "t", "u")]
                for src, tag, text in DEPLOYMENT_LOG:
                    app.deploy.append_log(mid, src, tag, text)
                yield Machine(app, srv, mid, session, run_dir, cfg, start, account, vm)
            finally:
                stop_manager(app, srv)
        # The session's exit ran: the stop through the manager, the settle window, the PROOF line (it raises
        # without the proof).
        self.assertEqual(vm.unscripted, [], "SSH commands this scripted VM does not answer")

    def _instances(self, name: str, models: list[str]) -> dict[str, Path]:
        ports = {image_checks.MODEL: self.image.port, video_checks.MODEL: self.video.port}
        sockets = {}
        for model in models:
            sock = self.work / f"{name}-{model[:5]}.sock"  # short: an AF_UNIX path stays under 100 bytes
            sockets[model] = sock
            if model == llm_checks.MODEL:  # the stand-in instance (see the docstring)
                llm_answers.Instance.seen = []
                self.addCleanup(start_unix_http_server(sock, llm_answers.Instance).close)
                continue
            # A new deployment starts with nothing cached: ComfyUI would otherwise answer an earlier test's
            # identical prompt from its cache, without running the router whose plan the step checks.
            st, raw = _http_call(ports[model], "POST", "/free", headers={"Content-Type": "application/json"},
                                 body=b'{"free_memory": true, "unload_models": true}')
            self.assertEqual(st, 200, raw)
            bridge = _UnixToTcpBridge(sock, ports[model])
            self.addCleanup(bridge.close)
        return sockets

    def test_the_image_run_after_its_deployment(self) -> None:
        with self._paid_run("image", "P2_GPU", [image_checks.MODEL]) as m:
            image_checks.after_deploy(m.session, m.app, m.srv, m.mid, m.run_dir, check=None)
            self._image_outputs(m.run_dir)
        self.assertEqual(m.account.unassigned, ["m-zero-image"])  # stopped through the manager at the exit

    def test_the_video_run_after_its_deployment(self) -> None:
        with self._paid_run("video", "VIDEO_GPU", [video_checks.MODEL]) as m:
            video_checks.after_deploy(m.session, m.app, m.srv, m.mid, m.run_dir, check=None)
            self._video_outputs(m.run_dir)
            self.assertEqual(m.account.unassigned, ["m-zero-video"])  # its own stop through the manager

    def test_the_combined_run_after_its_deployment(self) -> None:
        with self._paid_run("combined", "COMBINED_GPU", list(combined.MODELS), combined.RUN_ONLY) as m:
            combined.after_deploy(m.session, m.app, m.srv, m.mid, m.run_dir, image_check=None, video_check=None)
            self._image_outputs(m.run_dir)
            self._video_outputs(m.run_dir)

    def test_the_language_model_run_after_its_deployment(self) -> None:
        with self._paid_run("llm", "LLM_GPU", [llm_checks.MODEL], default_gpu="L4") as m:
            llm_checks.after_deploy(m.session, m.app, m.srv, m.cfg, m.mid, start=m.start, holder=llm_checks.agent_lock_holder)
            self.assertIsNot(m.session.app, m.app)  # any exit from here stops the machine through the second manager
            # Every request reached the instance through the gateway: the run's five, the page's self-test (a
            # stream), and the chat that shows the second manager's gateway answering again.
            self.assertEqual(llm_answers.Instance.seen, [
                "/v1/chat/completions chat", "/v1/messages message", "/v1/messages message-stream",
                "/v1/chat/completions stream", "/v1/chat/completions tools", "/v1/chat/completions stream",
                "/v1/chat/completions chat",
            ])
            self.assertEqual(m.account.live, [])  # released by the VM itself, with no manager left

    def _image_outputs(self, run_dir: Path) -> None:
        """What the paid run leaves for review, where it leaves it."""
        for case in ("t2i", "edit", "4k"):
            self.assertEqual(len(list((run_dir / "image-client" / case).glob("*.png"))), 1, case)
            self.assertTrue((run_dir / "image-page" / f"{case}.png").is_file(), case)
        self.assertTrue((run_dir / "page-result.png").is_file())

    def _video_outputs(self, run_dir: Path) -> None:
        self.assertEqual(len(list((run_dir / "video-client").glob("*.mp4"))), 1)


def _status(rec: Any) -> dict[str, Any]:
    """The VM agent's status.json for a running machine (agent/protocol.py STATUS_KEYS)."""
    return {
        "deployment_id": rec.deployment_id,
        "phase": "ready",
        "steps": [],
        "instances": [
            {"entry_id": inst.entry_id, "port": inst.port, "state": "ready", "error": None, "busy": False, "activity": None, "view": None}
            for inst in rec.instances
        ],
        "resources": None,
        "idle": {"minutes": 30, "idle_seconds": None, "kind": None, "since": None},
        "error": None,
        "deterministic": False,
        "release_reason": None,
        "release_error": None,
    }


if __name__ == "__main__":
    unittest.main()
