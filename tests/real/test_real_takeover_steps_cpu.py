"""Zero-unit run of the take-over chain (precondition of the paid take-over run, RT2-1).

Rule, as for test_real_paid_steps_cpu: no statement of a paid run executes for the first time on a billed machine.
A machine the user started from the Colab web page is taken over through the page's API by the paid harness's own
step function (tests/real/paid.py take_over_and_wait), against a manager started as the paid runs start it and
inside a real PaidSession: the machine is listed as unmanaged and offered; inspected over the manager's own
connection by its own script; checked and taken over on the measured figure; bootstrapped by the manager's own
worker (the machine's session record, its connection, the leftover step, the upload, the launch) until its
agent's status shows; its instance forwarded and identity-checked; then it answers on the LAN through the gateway
(the language-model run's model steps, llm_steps); then its models are switched through the page's API (更换模型,
paid.switch_and_wait: the old agent asked to stop and reporting it, the old forward cancelled and its launch
ended, the agent directory cleared, the new set uploaded and launched on the same connection with the chosen idle
release in its plan (release_policy after_ready: the agent puts it in force once ready, the manager writes none),
forwarded and identity-checked) and the new model answers through the gateway in place of the old one; then the
session stops it through the manager and proves the account empty.

Only the outermost external effects are stand-ins, all of them ones the project already has:
  - the instance: the language-model stand-in (tests/real/llm_answers.py) on the socket the manager's forward
    opens; it answers /v1/models as vLLM does, so the manager's identity check runs as on a machine (after the
    switch, as the switched-to model: _SwitchedInstance). (The CPU
    ComfyUI cannot stand in here: the identity check of a ComfyUI instance requires the VM's own user directory
    in its command line, which a local ComfyUI cannot carry.)
  - the VM over SSH: FakeRunner answered by _WebMachineVm below (the inspection script's output on logic §3's
    A100, a fresh VM to the leftover step, the agent's status once launched; the rest as _ScriptedVm answers);
  - `colab exec`: a child process carrying the launch's command line, running as long as an agent's launch does;
  - the Colab account: FakeColabAccount, listing the web machine until it is released.

Nothing here needs the page's take-over wiring (F2): every step goes through the API the page calls. What the page
shows for a take-over is checked by the screenshot tool (GT1). RT2-1's own steps after the take-over (the kernel
comparison, the running-cell trial, the closed tab) are not written yet; they join this run when they are.

Run: TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v tests.real.test_real_takeover_steps_cpu
"""

from __future__ import annotations

import io
import json
import shlex
import subprocess
import sys
import tarfile
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from unittest import mock

from agent import protocol
from manager import colab_lib, netinfo
from manager.catalog import load_catalog
from manager.colab_lib import ServerAssignment
from tests.fixtures.fakes import CommandResult, FakeColabAccount, FakeRunner, UnixHttpTestServer, start_unix_http_server
from tests.fixtures.web_machine import probe_inspection_output
from tests.real import PROJECT_ROOT, isolated_real_dir, llm_answers, make_isolated_config, paid, register_account
from tests.real import test_real_llm_gpu as llm_checks
from tests.real.paid import PaidSession, start_manager, stop_manager
from tests.real.test_real_paid_steps_cpu import ZERO, _ScriptedVm

ACCOUNT = "takeover-steps@example.test"
# Running takes about 5 s here (the monitor's first probe after the launch); a bootstrap that never starts must
# fail the run in seconds, not after the plan's deadline the paid run waits for.
RUNNING_WITHIN_S = 30.0
WEB = ServerAssignment("m-zero-web", "A100", "GPU", "STANDARD", "t", "u")
# 更换模型 to the 512K variant (55 GB of the measured 80): the old agent stops within one heartbeat here, the new
# set runs after the monitor's next probes; a switch that never finishes must fail in seconds.
SWITCH_TO, SWITCHED_SERVED = "qwen3.8-27b-uc-512k", "qwen3.8-27b-512k"
SWITCHED_WITHIN_S = 60.0
SWITCHED_MAX_LEN = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT).models[SWITCH_TO].engine_args["max_model_len"]


class _SwitchedInstance(llm_answers.Instance):
    """The stand-in as the switched-to model: /v1/models names it (the manager's identity check of the new
    forward and the gateway's model list); every other answer as the stand-in's."""

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            doc = {"object": "list", "data": [{"id": SWITCHED_SERVED, "object": "model", "owned_by": "vllm",
                                               "max_model_len": SWITCHED_MAX_LEN}]}
            self._send("models", "application/json", json.dumps(doc).encode())
        else:
            super().do_GET()


@dataclass
class _WebMachineVm(_ScriptedVm):
    """The web-started A100: its inspection, then the fresh VM the bootstrap finds (no agent directory); once
    launched, its agent's status names the uploaded plan with each instance ready, and each forward the manager
    opens reaches the instance. Every other command as _ScriptedVm answers a running machine."""

    verbs: list[str] = field(default_factory=list)  # the manager's SSH steps, in order
    plan: dict[str, Any] | None = None
    launched: bool = False
    instances: list[UnixHttpTestServer] = field(default_factory=list)
    forwards: dict[str, UnixHttpTestServer] = field(default_factory=dict)  # by socket, while forwarded

    def answer(self, call: Any) -> CommandResult:
        argv, cmd = call.argv, call.argv[-1]
        if "-M" in argv:
            self.verbs.append("open")
            return CommandResult()
        if "-O" in argv and "exit" in argv:
            self.verbs.append("exit")
            return CommandResult()
        if "-O" in argv and "forward" in argv:
            sock = argv[argv.index("-L") + 1].split(":127.0.0.1:", 1)[0]
            llm_answers.Instance.seen = []
            assert self.plan is not None
            served = self.plan["instances"][0]["served_name"]
            server = start_unix_http_server(Path(sock), _SwitchedInstance if served == SWITCHED_SERVED else llm_answers.Instance)
            self.instances.append(server)
            self.forwards[sock] = server
            self.verbs.append("forward")
            return CommandResult()
        if "-O" in argv and "cancel" in argv:  # the old forward, at a switch
            sock = argv[argv.index("-L") + 1].split(":127.0.0.1:", 1)[0]
            self.forwards.pop(sock).close()
            self.verbs.append("cancel")
            return CommandResult()
        if f"{protocol.AGENT_DIR}/{protocol.STOP_REQUEST_FILENAME}" in cmd:  # the switch's stop request
            self.verbs.append("stop-request")
            asked = shlex.split(cmd)[-1]
            assert self.plan is not None and asked == self.plan["deployment_id"], (asked, self.plan)
            self.status = {**self.status, "phase": "stopped",
                           "instances": [{**i, "state": "stopped"} for i in self.status["instances"]]}
            return CommandResult(stdout='{"written": true}\n')
        if "/proc/meminfo" in cmd:  # the inspection script (manager/vm_inspect.py)
            self.verbs.append("inspect")
            return CommandResult(stdout=probe_inspection_output())
        if f"{protocol.AGENT_DIR}/{protocol.PLAN_FILENAME}" in cmd and "/proc/locks" in cmd:  # the leftover step
            self.verbs.append("clear")
            if self.plan is None:
                return CommandResult(stdout='{"result": "absent"}\n')
            assert self.status.get("phase") == "stopped", "the leftover step under a running agent"
            self.launched = False  # the directory is emptied: no status file until the next launch
            return CommandResult(stdout='{"result": "cleared", "removed": ["plan.json", "status.json", "stop-request"]}\n')
        if isinstance(call.input_data, bytes):  # the bundle
            self.verbs.append("upload")
            with tarfile.open(fileobj=io.BytesIO(call.input_data)) as tar:
                member = tar.extractfile(protocol.PLAN_FILENAME)
                assert member is not None
                self.plan = json.loads(member.read().decode("utf-8"))
            return CommandResult()
        if "cat /content/colab-agent/status.json" in cmd and not self.launched:
            return CommandResult(returncode=1, stderr="cat: /content/colab-agent/status.json: No such file or directory")
        return super().answer(call)

    def launch(self) -> None:
        """The agent runs: its status names the uploaded plan's deployment, each instance ready, the plan's idle
        release in force (an after_ready plan's agent puts it in force once its instances are ready)."""
        assert self.plan is not None, "a launch before the upload"
        self.status = {
            "deployment_id": self.plan["deployment_id"],
            "phase": "ready",
            "steps": [],
            "instances": [
                {"entry_id": i["entry_id"], "port": protocol.BASE_PORT + idx, "state": "ready", "error": None,
                 "busy": False, "activity": None, "view": None}  # the agent's ports (agent/plan.py)
                for idx, i in enumerate(self.plan["instances"])
            ],
            "resources": None,
            "idle": {"minutes": self.plan["idle_minutes"], "idle_seconds": None, "kind": None, "since": None},
            "error": None,
            "deterministic": False,
            "release_reason": None,
            "release_error": None,
        }
        self.launched = True

    def close(self) -> None:
        for server in self.instances:
            server.close()


class TestRealTakeoverStepsCpu(unittest.TestCase):
    def test_a_machine_started_from_the_web_page_is_taken_over_and_serves(self) -> None:
        with isolated_real_dir("takeover") as work:
            account = FakeColabAccount([100.0], rate=0.5)
            vm = _WebMachineVm(account)
            self.addCleanup(vm.close)
            launches: list[subprocess.Popen[Any]] = []

            def launch(argv: list[str], **kw: Any) -> subprocess.Popen[Any]:
                """`colab exec`: a child carrying its command line (the manager ends it by that), alive as an
                agent's launch stays; the VM's agent starts with it."""
                self.assertIn("exec", argv)
                proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3600)", *argv[1:]], **kw)
                self.addCleanup(proc.wait)
                self.addCleanup(proc.kill)
                launches.append(proc)
                vm.launch()
                return proc

            with mock.patch.object(paid, "colab_lib", account), \
                    PaidSession("takeover", work / "no-credentials.json", 5.0, account=ACCOUNT, timing=ZERO) as session:
                account.live = [WEB]  # the user starts it from the web page, after the session's empty start
                cfg = make_isolated_config(work)
                app, srv = start_manager(cfg, offline=True, account=account, ssh_runner=FakeRunner(handler=vm.answer),
                                         popen_fn=launch, spawn_workers=True)
                session.attach(app)
                try:
                    register_account(app, ACCOUNT, [WEB])
                    # named by the manager's SSH commands and the launch, never read: FakeRunner runs no ssh
                    cred = cfg.account_cred_path(ACCOUNT)
                    cred.parent.mkdir(parents=True, exist_ok=True)
                    cred.write_text('{"type": "authorized_user"}', encoding="utf-8")
                    mid = paid.take_over_and_wait(session, app, srv.bound_port, ACCOUNT, WEB.endpoint,
                                                  name="网页 A100", models=[llm_checks.MODEL], idle_minutes=30,
                                                  facts_wait_s=10.0, poll_s=0.5, running_within_s=RUNNING_WITHIN_S)
                    rec = app.deploy.get_record(mid)
                    self.assertEqual((rec.endpoint, rec.preset_id, rec.takeover.vram_total_gib), (WEB.endpoint, None, 80.0))
                    self.assertEqual(rec.plan["gpu"], {"id": "A100", "vram_gib": 80.0})  # the measured figure
                    # the inspection's own connection, opened and closed before the take-over's
                    self.assertEqual(vm.verbs[:6], ["open", "inspect", "exit", "open", "clear", "upload"])
                    self.assertIn("forward", vm.verbs)
                    self.assertEqual(len(launches), 1)
                    sessions = app.config.account_sessions_path(ACCOUNT)
                    self.assertEqual(sorted(json.loads(sessions.read_text(encoding="utf-8"))), [rec.session_name])
                    self.assertIsNotNone(colab_lib.get_local_session(sessions, rec.session_name))
                    lan_ip = netinfo.detect_lan_ip() or "127.0.0.1"
                    llm_checks.llm_steps(session, srv.bound_port, app.gateway.bound_port, app.key_store.current_key(), lan_ip)
                    self.assertIn("/v1/chat/completions chat", llm_answers.Instance.seen)

                    # 更换模型: the same machine, its spend and connection kept, runs the new model instead.
                    before = app.deploy.get_record(mid)
                    vm.verbs.clear()
                    paid.switch_and_wait(session, srv.bound_port, mid, name="网页 A100 · 512K", models=[SWITCH_TO],
                                         idle_minutes=15, within_s=SWITCHED_WITHIN_S, poll_s=0.5)
                    after = app.deploy.get_record(mid)
                    self.assertEqual((after.endpoint, after.session_name, after.start_balance, after.takeover),
                                     (before.endpoint, before.session_name, before.start_balance, before.takeover))
                    self.assertNotEqual(after.deployment_id, before.deployment_id)
                    self.assertEqual((after.preset_name, after.idle_minutes, after.switch), ("网页 A100 · 512K", 15, None))
                    self.assertEqual(vm.verbs[:2], ["stop-request", "cancel"])
                    self.assertNotIn("open", vm.verbs)  # the machine's one SSH session, kept
                    self.assertEqual([v for v in vm.verbs if v in ("clear", "upload", "forward")],
                                     ["clear", "upload", "forward"])
                    self.assertEqual((vm.plan["idle_minutes"], vm.plan["release_policy"]), (15, "after_ready"))
                    self.assertEqual(len(launches), 2)
                    self.assertIsNotNone(launches[0].wait(timeout=10))  # the old launch was ended at the switch
                    key, gport = app.key_store.current_key(), app.gateway.bound_port
                    st, raw = paid.http_req(lan_ip, gport, "GET", "/v1/models", headers={"Authorization": f"Bearer {key}"})
                    self.assertEqual((st, [m["id"] for m in json.loads(raw)["data"]]), (200, [SWITCHED_SERVED]))
                    st, raw = paid.http_req(lan_ip, gport, "POST", "/v1/chat/completions",
                                            headers={"Authorization": f"Bearer {key}"},
                                            body={"model": llm_checks.SERVED, "messages": [{"role": "user", "content": "hi"}]})
                    self.assertEqual((st, b"not_deployed" in raw), (503, True), raw)  # the old model runs nowhere now
                finally:
                    stop_manager(app, srv)
            # The session's exit ran: the stop through the manager, the settle window, the PROOF line.
            self.assertEqual(account.unassigned, [WEB.endpoint])
            self.assertIsNotNone(launches[-1].wait(timeout=10))  # the launch was ended by the stop
            self.assertEqual(vm.unscripted, [], "SSH commands this scripted VM does not answer")


if __name__ == "__main__":
    unittest.main()
