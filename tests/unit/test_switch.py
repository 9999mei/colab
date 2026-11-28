"""Unit tests for 更换模型 (manager/switch.py and its record steps in manager/deploy.py and manager/deploy_models.py):
the rule, the fit on the measured figure, the record guard, and the switch on a scripted VM."""

from __future__ import annotations

import dataclasses
import io
import json
import shlex
import tarfile
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from manager import allocation, switch
from manager.catalog import GpuSpec, load_catalog
from manager.colab_lib import CcuSnapshot, ServerAssignment
from manager.contract import (
    ApiError,
    AuthStatus,
    ErrorCode,
    FailureKind,
    MachineAlert,
    MachineAlertView,
    MachinePhase,
    MachineSwitchRequest,
    ModelKind,
    PresetDraft,
    PresetMachineDraft,
    RouteState,
    SwitchStep,
)
from manager.deploy import HEARTBEAT_STALE_S, DeployManager
from manager.deploy_models import (
    KEPT_ON_REDEPLOY,
    REDEPLOYED_FIELDS,
    MachineInstanceRecord,
    MachineRecord,
    SwitchState,
    TakeoverFacts,
    record_field_names,
    redeployed,
)
from manager.placement import AccountFacts, ActiveMachineInfo
from manager.vm import VmStatus
from tests.fixtures.fakes import CommandResult, FakeRunner
from tests.unit.test_deploy import _Env, _FakePopen

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACCOUNT = "a1@example.test"
NOW = 1_700_000_000.0
RESOURCES = {"vram_used_gib": 20.0, "vram_total_gib": 96.0, "ram_used_gib": 10.0, "ram_total_gib": 180.0,
             "disk_used_gib": 60.0, "disk_total_gib": 235.0, "at": NOW}


def _record(**changes: Any) -> MachineRecord:
    """A running machine deployed by this version, last heard from just now."""
    rec = MachineRecord(
        id="p1-m1-ab12", deployment_id="dep-old", preset_id="p1", preset_name="日常对话", index=0, account=ACCOUNT,
        gpu="G4", session_name="cm-p1-m1-ab12cd34", idle_minutes=30, phase=MachinePhase.running, endpoint="m-s-1",
        instances=[MachineInstanceRecord(index=0, entry_id="qwen3-8b-fp8", name="Qwen3-8B FP8", kind=ModelKind.llm,
                                         served_name="qwen3-8b", port=8001)],
        resources=dict(RESOURCES), data_at=NOW - 5.0, agent_stops=True,
    )
    return dataclasses.replace(rec, **changes)


def _action(rec: MachineRecord, *, bootstrapping: bool = False, catalog: Any = None) -> tuple[bool, str | None]:
    a = switch.switch_action(rec, now=NOW, bootstrapping=bootstrapping, catalog=catalog)
    return a.allowed, a.reason


class TestSwitchRule(unittest.TestCase):
    """switch_action: the one rule of MachineView.switch and of the claim."""

    def test_a_running_or_failed_machine_whose_agent_stops_and_answers_may_switch(self) -> None:
        self.assertEqual(_action(_record()), (True, None))
        self.assertEqual(_action(_record(phase=MachinePhase.failed)), (True, None))

    def test_each_reason(self) -> None:
        in_progress = SwitchState(
            from_deployment_id="dep-old", from_phase=MachinePhase.running, from_failed_switch=False, from_models=(),
            to_models=(), deployment_id="dep-new", plan={}, instances=(), name="x", idle_minutes=30, step="stopping",
            started_at=NOW,
        )
        cases = {
            "ended": (_record(phase=MachinePhase.ended), switch.ENDED),
            "alloc_failed": (_record(phase=MachinePhase.alloc_failed), switch.ENDED),
            "releasing": (_record(phase=MachinePhase.releasing), switch.RELEASING),
            "release_failed": (_record(phase=MachinePhase.release_failed), switch.RELEASE_FAILED),
            "allocating": (_record(phase=MachinePhase.allocating), switch.DEPLOYING),
            "deploying": (_record(phase=MachinePhase.deploying), switch.DEPLOYING),
            "switching": (_record(phase=MachinePhase.deploying, switch=in_progress), switch.SWITCHING),
            "self-releasing": (_record(ended_reason="idle"), switch.SELF_RELEASING),
            "old agent": (_record(agent_stops=False), switch.OLD_AGENT),
            "stale": (_record(data_at=NOW - HEARTBEAT_STALE_S - 1), switch.STALE),
            "never heard": (_record(data_at=None), switch.STALE),
            "task lost": (_record(alert=MachineAlertView(kind=MachineAlert.task_lost, message="x")), switch.STALE),
            "no figure": (_record(resources=None), switch.NO_FIGURE),
        }
        for what, (rec, reason) in cases.items():
            with self.subTest(what):
                self.assertEqual(_action(rec), (False, reason))
        self.assertEqual(_action(_record(), bootstrapping=True), (False, switch.DEPLOYING))

    def test_a_failure_kept_with_no_agent_may_switch_without_a_live_agent(self) -> None:
        """Nothing to stop there (decision 3): neither the old-agent flag nor a fresh heartbeat is needed."""
        rec = _record(phase=MachinePhase.failed, no_agent=True, agent_stops=False, data_at=None)
        self.assertEqual(_action(rec), (True, None))


class TestMeasuredFigure(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT)

    def test_the_last_report_then_the_inspection_then_the_catalog(self) -> None:
        self.assertEqual(switch.measured_figure(_record(), self.catalog), GpuSpec("G4", 96.0, 175.0, False))
        facts = TakeoverFacts(gpu_name="NVIDIA A100", vram_total_gib=80.0, vram_used_gib=0.0, ram_total_gib=167.0,
                              disk_total_gib=235.6, disk_free_gib=230.04, inspected_at=NOW)
        self.assertEqual(switch.measured_figure(_record(resources=None, takeover=facts), self.catalog),
                         GpuSpec("G4", 80.0, 230.04, False))
        self.assertEqual(switch.measured_figure(_record(resources=None), self.catalog), self.catalog.gpus["G4"])
        self.assertIsNone(switch.measured_figure(_record(resources=None, gpu="NOPE"), self.catalog))


class TestSwitchFit(unittest.TestCase):
    def setUp(self) -> None:
        self.catalog = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT)

    def _fit(
        self, models: list[str], *, balance: float = 100.0, unmanaged: int = 0, others: tuple[str, ...] = (),
        used: float = 60.0, cap: int | None = None, serves: list[MachineInstanceRecord] | None = None,
    ) -> Any:
        rec = _record(resources={**RESOURCES, "disk_used_gib": used}, **({"instances": serves} if serves else {}))
        facts = AccountFacts(email=ACCOUNT, auth=AuthStatus.ok, balance=balance, threshold=10.0,
                             eligible_gpus=frozenset({"T4"}), unmanaged_count=unmanaged, max_machines=cap)
        active = [ActiveMachineInfo(rec.id, ACCOUNT, frozenset(i.served_name for i in rec.instances)),
                  ActiveMachineInfo("other-m1", ACCOUNT, frozenset(others))]
        figure = switch.measured_figure(rec, self.catalog)
        assert figure is not None
        return switch.check_fit(rec, MachineSwitchRequest(name="新名字", idle_minutes=30, models=models),
                                catalog=self.catalog, catalog_error=None, accounts={ACCOUNT: facts},
                                active_machines=active, figure=figure)

    def test_its_own_models_are_not_taken_and_neither_the_account_limit_nor_the_gpu_list_applies(self) -> None:
        fit = self._fit(["qwen3-8b-fp8", "qwen-image-2.1-uc"], unmanaged=5, cap=1)  # G4 not on the account's list
        self.assertTrue(fit.ok, fit.reasons)
        self.assertEqual((fit.machines[0].disk.need, fit.machines[0].disk.have), (98.0, 175.0))  # free disk now
        # the model it serves now keeps its name
        self.assertEqual(fit.machines[0].served_names, {"qwen3-8b-fp8": "qwen3-8b", "qwen-image-2.1-uc": "qwen-image-2.1"})

    def test_a_name_another_machine_serves_is_numbered_past_the_others_but_not_its_own(self) -> None:
        fit = self._fit(["qwen-image-2.1-uc", "qwen3-8b-fp8"], others=("qwen-image-2.1", "qwen-image-2.1-2"))
        self.assertTrue(fit.ok, fit.reasons)
        self.assertEqual(fit.machines[0].served_names, {"qwen-image-2.1-uc": "qwen-image-2.1-3", "qwen3-8b-fp8": "qwen3-8b"})

    def test_a_model_it_serves_again_keeps_its_name_and_a_new_one_gets_the_lowest_free(self) -> None:
        # it serves the image model as qwen-image-2.1-3 (the -2 machine has ended); another one serves the base names
        image = MachineInstanceRecord(index=0, entry_id="qwen-image-2.1-uc", name="Qwen-Image 2.1", kind=ModelKind.image,
                                      served_name="qwen-image-2.1-3", port=8001)
        fit = self._fit(["qwen-image-2.1-uc", "qwen3-8b-fp8"], serves=[image], others=("qwen-image-2.1", "qwen3-8b"))
        self.assertTrue(fit.ok, fit.reasons)
        self.assertEqual(fit.machines[0].served_names,
                         {"qwen-image-2.1-uc": "qwen-image-2.1-3", "qwen3-8b-fp8": "qwen3-8b-2"})

    def test_the_measured_card_its_free_disk_and_the_balance_refuse(self) -> None:
        refusals = {
            "vram": (dict(models=["qwen3.8-27b-uc-1m", "minimax-h3"]), "vram_over"),
            "disk": (dict(models=["qwen-image-2.1-uc", "minimax-h3"], used=100.0), "disk_over"),  # 151 GB > 135 free
            "balance": (dict(models=["qwen3-8b-fp8"], balance=5.0), "balance_low"),
        }
        for what, (kw, code) in refusals.items():
            with self.subTest(what):
                fit = self._fit(**kw)
                self.assertFalse(fit.ok)
                self.assertIn(code, [r.code.value for r in fit.reasons])


class TestSwitchRecord(unittest.TestCase):
    def test_every_record_field_is_either_replaced_or_kept_by_a_redeploy(self) -> None:
        """Guard: a field added to MachineRecord must be classified, so redeployed() cannot forget it."""
        self.assertEqual(REDEPLOYED_FIELDS & KEPT_ON_REDEPLOY, frozenset())
        self.assertEqual(REDEPLOYED_FIELDS | KEPT_ON_REDEPLOY, record_field_names())

    def test_redeployed_replaces_the_deployment_and_keeps_the_machine(self) -> None:
        facts = TakeoverFacts(gpu_name="g", vram_total_gib=1.0, vram_used_gib=0.0, ram_total_gib=1.0,
                              disk_total_gib=1.0, disk_free_gib=1.0, inspected_at=NOW)
        new_inst = MachineInstanceRecord(index=0, entry_id="qwen-image-2.1-uc", name="Qwen-Image", kind=ModelKind.image,
                                         served_name="qwen-image-2.1", port=8001)
        state = SwitchState(
            from_deployment_id="dep-old", from_phase=MachinePhase.running, from_failed_switch=False,
            from_models=("Qwen3-8B FP8",), to_models=("Qwen-Image",), deployment_id="dep-new",
            plan={"deployment_id": "dep-new", "idle_minutes": 0}, instances=(new_inst,), name="生图",
            idle_minutes=15, step="stopping", started_at=NOW,
        )
        old = _record(
            phase=MachinePhase.deploying, switch=state, takeover=facts, start_balance=100.0, current_balance=90.0,
            started_at=NOW - 3600, exec_pid=4321, steps=[{"key": "install:vllm", "state": "done", "progress": None}],
            log_offsets={"agent.log": 99}, workflow_sha256={}, failure={"message": "x"}, idle={"minutes": 30},
            plan={"deployment_id": "dep-old"},
        )
        new = redeployed(old)
        for name in KEPT_ON_REDEPLOY:
            self.assertEqual(getattr(new, name), getattr(old, name), name)
        self.assertEqual(
            (new.deployment_id, new.plan, [i.entry_id for i in new.instances], new.steps, new.exec_pid, new.failure,
             new.idle, new.data_at, new.log_offsets, new.workflow_sha256, new.idle_minutes, new.preset_id,
             new.preset_name, new.agent_stops, new.no_agent, new.switch.step),
            ("dep-new", state.plan, ["qwen-image-2.1-uc"], [], None, None, None, None, {}, None, 0, None, "生图",
             False, False, SwitchStep.deploying.value),
        )
        self.assertEqual(MachineRecord.from_dict(new.to_dict()), new)  # persisted whole
        with self.assertRaises(ValueError):
            redeployed(new)  # only from step stopping


# ---------------------------------------------------------------------- the switch on a scripted VM


def _status_doc(dep: str, phase: str, entry_ids: list[str], at: float, *, error: str | None = None,
                state: str = "ready", idle: dict[str, Any] | None = None, release_reason: str | None = None) -> dict[str, Any]:
    return {
        "deployment_id": dep, "updated_at": at, "phase": phase, "steps": [],
        "instances": [{"entry_id": e, "port": 8001 + i, "state": state, "error": None, "busy": False,
                       "activity": None, "view": None} for i, e in enumerate(entry_ids)],
        "resources": {**RESOURCES, "at": at},
        "idle": idle or {"minutes": 30, "idle_seconds": 0.0, "kind": None, "since": None},
        "error": error, "deterministic": False, "release_reason": release_reason, "release_error": None,
    }


class _Vm:
    """One Colab VM as the manager's SSH commands see it: its agent directory's plan, the agent running there
    (its deployment and phase), and how that agent answers a stop request ("stop": at once, "error": stopped with
    a port still held, "ignore": never, "releasing": it is releasing the machine itself). Its status's idle
    minutes are the agent's: for a plan with release_policy after_ready, 0 until the deployment is ready, then the
    plan's; whatever the manager wrote to the idle-minutes file once it did."""

    def __init__(self, env: _Env) -> None:
        self.env = env
        self.plan: dict[str, Any] | None = None
        self.agent: tuple[str, str] | None = None  # (deployment, phase) of the agent writing status.json
        self.on_stop = "stop"
        self.stop_requests: list[str] = []
        self.request_on_vm = False
        self.upload_fails = False
        self.withdraw_fails = False
        self.idle_written: int | None = None
        self.verbs: list[str] = []

    @property
    def plan_dep(self) -> str | None:
        return None if self.plan is None else self.plan["deployment_id"]

    @property
    def entries(self) -> list[str]:
        return [] if self.plan is None else [i["entry_id"] for i in self.plan["instances"]]

    def status(self, phase: str, *, state: str = "ready", error: str | None = None) -> dict[str, Any]:
        assert self.plan is not None
        armed = phase == "ready" or self.plan.get("release_policy") != "after_ready"
        minutes = self.idle_written if self.idle_written is not None else (self.plan["idle_minutes"] if armed else 0)
        since = self.env.clock.now() if phase == "failed" and minutes else None
        idle = {"minutes": minutes, "idle_seconds": 0.0, "kind": "not_serving" if since else None, "since": since}
        return _status_doc(self.plan["deployment_id"], phase, self.entries, self.env.clock.now(), error=error,
                           state=state, idle=idle, release_reason="idle" if phase == "releasing" else None)

    def answer(self, call: Any) -> CommandResult:
        cmd = call.argv[-1] if call.argv else ""
        if "-M" in call.argv:
            self.verbs.append("open")
            return CommandResult()
        if "-O" in call.argv:
            self.verbs.append(call.argv[call.argv.index("-O") + 1])
            return CommandResult()
        if isinstance(call.input_data, bytes):
            self.verbs.append("upload")
            if self.upload_fails:
                return CommandResult(returncode=1, stderr="tar: write error: No space left on device\n")
            with tarfile.open(fileobj=io.BytesIO(call.input_data)) as tf:
                self.plan = json.loads(tf.extractfile("plan.json").read())  # type: ignore[union-attr]
            self.agent = (self.plan["deployment_id"], "preparing")  # the launch that follows starts it
            self.idle_written = None
            return CommandResult()
        if "cat /content/colab-agent/status.json" in cmd:
            if self.agent is None:
                return CommandResult(returncode=1, stderr="cat: No such file or directory\n")
            phase = self.agent[1]
            error = "端口 8001（qwen3-8b-fp8）仍有服务应答" if phase == "stopped" and self.on_stop == "error" else None
            return CommandResult(stdout=json.dumps(self.status(phase, state=phase if phase == "stopped" else "ready", error=error)))
        args = shlex.split(cmd)
        if "/content/colab-agent/stop-request" in cmd:
            if args[-1] != self.plan_dep:
                return CommandResult(stdout=json.dumps({"written": False, "plan_deployment_id": self.plan_dep}))
            if args[-2] == "-":
                self.verbs.append("withdraw")
                if self.withdraw_fails:
                    return CommandResult(returncode=1, stderr="python3: I/O error\n")
                self.request_on_vm = False
                return CommandResult(stdout='{"written": true}')
            self.verbs.append("stop-request")
            self.stop_requests.append(args[-1])
            self.request_on_vm = True
            if self.agent is not None and self.on_stop in ("stop", "error"):
                self.agent = (self.agent[0], "stopped")
            elif self.agent is not None and self.on_stop == "releasing":
                self.agent = (self.agent[0], "releasing")
            return CommandResult(stdout='{"written": true}')
        if "/content/colab-agent/idle-minutes" in cmd:
            self.verbs.append(f"idle={args[-2]}")
            written = args[-1] == self.plan_dep
            if written:
                self.idle_written = int(args[-2])
            return CommandResult(stdout=json.dumps({"written": written}))
        if "/proc/locks" in cmd:
            self.verbs.append("clear")
            if args[-1] == self.plan_dep:
                return CommandResult(stdout='{"result": "own"}')
            if self.agent is not None and self.agent[1] != "stopped":
                return CommandResult(stdout='{"result": "foreign_agent", "pid": 812}')
            self.request_on_vm = False
            return CommandResult(stdout='{"result": "cleared", "removed": ["plan.json", "stop-request"]}')
        return CommandResult()


class TestSwitchFlow(unittest.TestCase):
    """The switch end to end on a scripted VM, through the business service and the deploy layer's steps."""

    def _env(self, td: str, *, idle: int = 30) -> tuple[_Env, _Vm, switch.SwitchService, str]:
        holder: dict[str, _Vm] = {}
        env = _Env(Path(td), ssh_runner=FakeRunner(handler=lambda call: holder["vm"].answer(call)))
        vm = holder["vm"] = _Vm(env)
        env.add_ready_account(ACCOUNT)
        pid = env.presets.create(PresetDraft(name="日常对话", idle_minutes=idle, machines=[
            PresetMachineDraft(account=ACCOUNT, gpu="G4", models=["qwen3-8b-fp8"])]))
        [mid] = env.deploy.start_preset(pid)
        assign = ServerAssignment(f"m-s-{mid}", "G4", "GPU", "STANDARD", "t", "u")
        env.deploy.apply_allocation_result(mid, allocation.AllocationResult(ok=True, assignment=assign))
        env.deploy._bootstrap_vm(mid)
        self._observe(env, mid, vm, "ready")
        self.assertEqual(env.deploy.get_record(mid).phase, MachinePhase.running)
        env.accounts.record_facts(ACCOUNT, ccu=CcuSnapshot(90.0, 6.0, 1, ("G4",), ()))
        env.deploy.observe_ccu(ACCOUNT, CcuSnapshot(90.0, 6.0, 1, ("G4",), ()))
        vm.verbs.clear()
        service = switch.SwitchService(deploy=env.deploy, accounts=env.accounts, catalog_store=env.cat_store,
                                       ssh=env.ssh, clock_fn=env.clock.now)
        return env, vm, service, mid

    @staticmethod
    def _observe(env: _Env, mid: str, vm: _Vm, phase: str, *, state: str = "ready", error: str | None = None,
                 deploy: DeployManager | None = None) -> None:
        """What the monitor's probe brings: the agent's status in `phase` (the VM's agent now in it)."""
        assert vm.plan_dep is not None
        vm.agent = (vm.plan_dep, phase)
        doc = vm.status(phase, state=state, error=error)
        (deploy or env.deploy).observe_probe(
            mid, VmStatus(**{**doc, "steps": tuple(doc["steps"]), "instances": tuple(doc["instances"])}))

    @staticmethod
    def _req(models: list[str], *, idle: int = 15) -> MachineSwitchRequest:
        return MachineSwitchRequest(name="生图机", idle_minutes=idle, models=models)

    @staticmethod
    def _routes(env: _Env) -> dict[str, RouteState]:
        return {r.served_name: r.state for r in env.deploy.routes().views if r.machine_id}

    @staticmethod
    def _view(env: _Env, service: switch.SwitchService) -> Any:
        [view] = env.deploy.build_machine_views(lambda _r, _i: (None, None), service.action)
        return view

    def test_the_old_agent_is_stopped_and_the_new_set_deployed_on_the_same_machine(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            before = env.deploy.get_record(mid)
            resp = service.switch(mid, self._req(["qwen3.8-27b-uc-512k"]))
            self.assertEqual((resp.machine_ids, resp.preset_id), ([mid], None))

            rec = env.deploy.get_record(mid)
            self.assertEqual(vm.stop_requests, [before.deployment_id])  # asked of the old agent, by its deployment
            # the live master checked, the stop asked, the old forward cancelled; then the bootstrap on that master
            self.assertEqual(vm.verbs[:3], ["check", "stop-request", "cancel"])
            self.assertNotIn("open", vm.verbs)  # never a second SSH master
            self.assertEqual([v for v in vm.verbs[3:] if v != "check"][:2], ["clear", "upload"])
            self.assertEqual(rec.id, mid)
            self.assertNotEqual(rec.deployment_id, before.deployment_id)
            self.assertEqual(vm.plan_dep, rec.deployment_id)
            self.assertEqual((rec.phase, rec.preset_id, rec.preset_name), (MachinePhase.deploying, None, "生图机"))
            self.assertEqual((rec.endpoint, rec.session_name, rec.started_at, rec.start_balance),
                             (before.endpoint, before.session_name, before.started_at, before.start_balance))
            self.assertEqual([i.entry_id for i in rec.instances], ["qwen3.8-27b-uc-512k"])
            # the chosen idle release travels with the plan; its agent holds 0 until the new set is ready
            self.assertEqual((rec.plan["idle_minutes"], rec.plan["release_policy"], rec.idle_minutes),
                             (15, "after_ready", 0))
            self.assertEqual((rec.switch.step, rec.agent_stops), ("deploying", True))
            self.assertFalse(env.deploy.is_bootstrapping(mid))  # the monitor takes it from here
            self.assertEqual(self._routes(env), {"qwen3.8-27b-512k": RouteState.deploying})  # the old name is gone
            view = self._view(env, service)
            self.assertEqual(
                (view.switching.step, view.switching.from_models, view.switching.to_models, view.switching.idle_minutes,
                 view.switch.reason, view.switch_defaults),
                (SwitchStep.deploying, ["Qwen3-8B FP8"], ["Qwen3.8-27B 无审查版（512K）"], 15, switch.SWITCHING, None),
            )
            self.assertEqual(view.spend.value, 10.0)  # the same spend, still counting

            self._observe(env, mid, vm, "preparing", state="downloading")
            self.assertEqual(env.deploy.get_record(mid).idle_minutes, 0)
            self._observe(env, mid, vm, "ready")
            rec = env.deploy.get_record(mid)
            self.assertFalse([v for v in vm.verbs if v.startswith("idle=")])  # the agent put it in force, not the manager
            self.assertEqual((rec.phase, rec.switch, rec.idle_minutes), (MachinePhase.running, None, 15))
            self.assertEqual(self._routes(env), {"qwen3.8-27b-512k": RouteState.available})

    def test_the_new_set_is_planned_under_the_names_the_check_gave_it(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, _vm, service, mid = self._env(td)
            env.deploy.start_deploy(PresetDraft(name="另一台", idle_minutes=30, machines=[  # serves the 512K model
                PresetMachineDraft(account=ACCOUNT, gpu="G4", models=["qwen3.8-27b-uc-512k"])]))
            service.switch(mid, self._req(["qwen3.8-27b-uc-512k", "qwen3-8b-fp8"]))
            rec = env.deploy.get_record(mid)
            expected = ["qwen3.8-27b-512k-2", "qwen3-8b"]  # numbered past the other machine; its own name kept
            self.assertEqual(([i.served_name for i in rec.instances], [i["served_name"] for i in rec.plan["instances"]]),
                             (expected, expected))

    def test_the_names_a_switch_will_serve_are_taken_while_it_stops_the_old_models(self) -> None:
        """Claimed with the switch, they reach the record's instances only at its commit; meanwhile (up to 120 s, and
        across a restart) another deployment of that model is numbered past them."""
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            vm.on_stop = "ignore"  # the old agent keeps the switch at step stopping
            seen: list[tuple[str, str]] = []

            def deploy_meanwhile(_ev: Any, _seconds: float) -> None:
                if seen:
                    return
                rec = env.deploy.get_record(mid)
                [other] = env.deploy.start_deploy(PresetDraft(name="另一台", idle_minutes=30, machines=[
                    PresetMachineDraft(account=ACCOUNT, gpu="G4", models=["qwen-image-2.1-uc"])]))[0]
                seen.append((rec.switch.step, env.deploy.get_record(other).instances[0].served_name))

            env.on_wait = deploy_meanwhile
            service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            self.assertEqual(seen, [("stopping", "qwen-image-2.1-2")])

    def test_an_old_agent_that_does_not_stop_in_time_leaves_the_old_deployment_as_it_was(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            vm.on_stop = "ignore"
            before = env.deploy.get_record(mid)
            started = env.clock.now()
            service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            rec = env.deploy.get_record(mid)
            self.assertGreaterEqual(env.clock.now() - started, switch.SWITCH_STOP_WAIT_S)
            self.assertEqual((rec.phase, rec.deployment_id, rec.switch.step, rec.preset_id),
                             (MachinePhase.running, before.deployment_id, "aborted", before.preset_id))
            self.assertEqual((vm.verbs[-1], vm.request_on_vm), ("withdraw", False))  # the request withdrawn
            self.assertEqual(rec.alert.kind, MachineAlert.switch_aborted)
            self.assertIn("旧模型 120 秒内未停止", rec.alert.message)
            self.assertTrue(rec.alert.message.endswith("；原部署保持不变"))
            self.assertEqual(env.notified[-1], ("Colab 机器更换模型未进行", f"日常对话 {mid}：{rec.alert.message}"))
            self.assertNotIn("upload", vm.verbs)
            self.assertEqual(self._routes(env), {"qwen3-8b": RouteState.available})  # served again at once
            self._observe(env, mid, vm, "ready")  # the monitor's next probe of the old deployment
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.alert.kind, rec.switch.step), (MachineAlert.switch_aborted, "aborted"))  # until the user acts
            view = self._view(env, service)
            self.assertEqual((view.switch.allowed, view.failure, view.switch_defaults), (True, None, None))

    def test_a_stop_request_that_cannot_be_withdrawn_is_named_in_the_alert(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            vm.on_stop, vm.withdraw_fails = "ignore", True
            service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            alert = env.deploy.get_record(mid).alert
            self.assertIn("；停止请求未能撤回（SshCommandError: ssh failed (rc=1): python3: I/O error），旧模型的代理之后仍可能停止",
                          alert.message)

    def test_an_old_agent_that_stops_after_the_switch_gave_up_keeps_the_machine_as_the_switchs_failure(self) -> None:
        """The agent read the request just before it was withdrawn: its "stopped" comes to the monitor."""
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            vm.on_stop = "ignore"
            service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            notified = len(env.notified)
            self._observe(env, mid, vm, "stopped", state="stopped")
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.no_agent, rec.switch.step, rec.alert), (MachinePhase.failed, True, "failed", None))
            self.assertIn("更换模型放弃后，VM 上的代理仍按停止请求结束了实例", rec.failure["message"])
            self.assertEqual(env.notified[notified][0], "Colab 机器更换模型失败")
            view = self._view(env, service)
            self.assertEqual((view.failure.kind, view.failure.kept_billing, view.switch.allowed),
                             (FailureKind.switch, True, True))
            self.assertEqual(view.switch_defaults.model_dump(), {"name": "生图机", "idle_minutes": 15, "models": ["qwen-image-2.1-uc"]})
            env.clock.advance(HEARTBEAT_STALE_S + 10)  # the stopped agent's status file never moves again
            self._observe(env, mid, vm, "stopped", state="stopped")
            env.deploy.observe_probe(mid, dataclasses.replace(self._probe(env, mid), updated_at=env.clock.now() - HEARTBEAT_STALE_S - 10))
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.alert, rec.phase), (None, MachinePhase.failed))  # no agent: no heartbeat to miss
            self.assertEqual(len(env.notified), notified + 1)

    @staticmethod
    def _probe(env: _Env, mid: str) -> VmStatus:
        from manager import vm as vm_ops
        return vm_ops.probe(env.ssh, env.deploy.ssh_target_for(env.deploy.get_record(mid)))

    def test_an_error_after_the_old_agent_stopped_keeps_the_machine_and_never_goes_back(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            with mock.patch("manager.deploy.procs.terminate_verified", side_effect=RuntimeError("无法运行 ps 读取进程")):
                service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.no_agent, rec.switch.step, rec.alert), (MachinePhase.failed, True, "failed", None))
            self.assertIn("旧模型的代理已停止，随后出错：更换模型出错：RuntimeError: 无法运行 ps 读取进程", rec.failure["message"])
            self.assertNotIn("withdraw", vm.verbs)
            self.assertEqual(env.notified[-1][0], "Colab 机器更换模型失败")

    def test_an_old_agent_that_is_releasing_the_machine_ends_the_wait_at_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            vm.on_stop = "releasing"
            started = env.clock.now()
            service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            rec = env.deploy.get_record(mid)
            self.assertLess(env.clock.now() - started, switch.SWITCH_STOP_WAIT_S)
            self.assertEqual(rec.alert.message, "更换模型未进行：机器上的代理已开始自我释放这台机器（idle），机器即将结束")
            self.assertNotIn("原部署保持不变", rec.alert.message)

    def test_an_old_agent_that_stopped_with_a_port_held_keeps_the_machine_with_no_agent(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            vm.on_stop = "error"
            service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.no_agent, rec.switch.step), (MachinePhase.failed, True, "failed"))
            self.assertIn("旧模型的代理已停止，但端口 8001（qwen3-8b-fp8）仍有服务应答", rec.failure["message"])
            self.assertIn("不会空闲释放：机器保留，仍在计费", rec.failure["message"])
            self.assertNotIn("upload", vm.verbs)
            self.assertEqual(env.notified[-1][0], "Colab 机器更换模型失败")
            view = self._view(env, service)
            self.assertEqual((view.failure.kind, view.failure.kept_billing, view.switch.allowed),
                             (FailureKind.switch, True, True))
            with self.assertRaises(ApiError) as caught:  # nothing on the VM would read it
                env.deploy.update_idle(mid, 30)
            self.assertEqual(caught.exception.code, ErrorCode.not_running)
            self.assertIn("上没有运行中的代理，空闲释放不会生效", caught.exception.message)
            self.assertFalse([v for v in vm.verbs if v.startswith("idle=")])

    def test_a_new_deployment_that_fails_before_its_agent_is_kept_and_may_switch_again_with_nothing_to_stop(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td, idle=30)
            vm.upload_fails = True
            service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.no_agent, rec.switch.step), (MachinePhase.failed, True, "failed"))  # not released
            self.assertIn("VM 上没有运行中的代理，不会空闲释放：机器保留，仍在计费，请重新选择模型或停止", rec.failure["message"])
            self.assertEqual(env.notified[-1][0], "Colab 机器更换模型失败")
            self.assertTrue(service.action(rec).allowed)
            self.assertEqual(self._view(env, service).switch_defaults.models, ["qwen-image-2.1-uc"])

            vm.upload_fails = False
            vm.verbs.clear()
            service.switch(mid, self._req(["qwen3-8b-fp8"]))
            self.assertNotIn("stop-request", vm.verbs)  # no agent to stop
            self.assertEqual([v for v in vm.verbs if v != "check"][:2], ["clear", "upload"])
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.switch.step, rec.no_agent), (MachinePhase.deploying, "deploying", False))

    def test_an_agent_that_runs_after_all_takes_a_kept_failure_back_and_finishes_the_switch(self) -> None:
        """The manager kept the machine as having no agent (here: an upload it saw fail), yet the new deployment's
        agent reports: the record follows it, and once it is ready the switch is done with its idle release."""
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            vm.upload_fails = True
            service.switch(mid, self._req(["qwen3.8-27b-uc-512k"]))
            rec = env.deploy.get_record(mid)
            vm.plan = {**rec.plan}  # what reached the VM after all, and its agent runs
            self._observe(env, mid, vm, "preparing", state="downloading")
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.no_agent, rec.failure, rec.switch.step),
                             (MachinePhase.deploying, False, None, "deploying"))
            self._observe(env, mid, vm, "ready")
            self._observe(env, mid, vm, "ready")  # after its forward
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.switch, rec.failure, rec.idle_minutes), (MachinePhase.running, None, None, 15))
            self.assertNotIn(MachinePhase.failed, [v.phase for v in env.deploy.build_machine_views(lambda _r, _i: (None, None), service.action)])

    def test_a_model_that_fails_after_the_new_agent_runs_is_kept_as_the_switchs_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            crash = "实例 qwen-image-2.1-uc 进程提前退出（退出码 1）"
            self._observe(env, mid, vm, "failed", state="failed", error=crash)
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.switch.step, rec.failure["auto_release_at"]), (MachinePhase.failed, "failed", None))
            self.assertIn("更换模型后的部署就绪前不自动释放：机器保留，仍在计费", rec.failure["message"])
            self.assertEqual(env.notified[-1][0], "Colab 机器更换模型失败")
            view = self._view(env, service)
            self.assertEqual((view.failure.kind, view.failure.kept_billing, view.switch.allowed),
                             (FailureKind.switch, True, True))

            env.deploy.update_idle(mid, 30)  # the user turns idle release on for the kept machine: its agent reads it
            self._observe(env, mid, vm, "failed", state="failed", error=crash)
            rec = env.deploy.get_record(mid)
            self.assertEqual(rec.failure["message"], crash)  # no longer claims it is kept
            self.assertEqual(rec.failure["auto_release_at"], env.clock.now() + 30 * 60)
            self.assertFalse(self._view(env, service).failure.kept_billing)

    def test_the_switch_is_refused_with_the_rule_or_the_fit_and_changes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            with self.assertRaises(ApiError) as caught:
                service.switch(mid, self._req(["qwen3.8-27b-uc-1m", "minimax-h3"]))
            self.assertEqual(caught.exception.code, ErrorCode.deploy_refused)
            self.assertFalse(caught.exception.details["ok"])
            self.assertEqual(env.deploy.get_record(mid).phase, MachinePhase.running)
            with env.deploy._lock:
                env.deploy._machines[mid].agent_stops = False
            for call in (service.check, service.switch):
                with self.assertRaises(ApiError) as caught:
                    call(mid, self._req(["qwen3-8b-fp8"]))
                self.assertEqual((caught.exception.code, caught.exception.message), (ErrorCode.not_running, switch.OLD_AGENT))
            self.assertEqual(vm.verbs, [])
            with self.assertRaises(ApiError) as caught:
                service.check("nope", self._req(["qwen3-8b-fp8"]))
            self.assertEqual(caught.exception.code, ErrorCode.not_found)

    def test_idle_release_cannot_be_changed_while_the_switch_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            service.switch(mid, self._req(["qwen-image-2.1-uc"]))
            with self.assertRaises(ApiError) as caught:
                env.deploy.update_idle(mid, 60)
            self.assertIn("正在更换模型", caught.exception.message)

    def test_a_probe_of_the_old_deployment_landing_while_it_stops_changes_nothing(self) -> None:
        """The monitor's probe begun before the claim: the switch owns the record while it stops the old agent."""
        with tempfile.TemporaryDirectory() as td:
            env, vm, service, mid = self._env(td)
            env.deploy.claim_switch(mid, switch.switch_draft(env.deploy.get_record(mid), self._req(["qwen-image-2.1-uc"])),
                                    lambda rec: (service.check(mid, self._req(["qwen-image-2.1-uc"])), switch.measured_figure(rec, None)))
            self._observe(env, mid, vm, "ready")
            rec = env.deploy.get_record(mid)
            self.assertEqual((rec.phase, rec.switch.step), (MachinePhase.deploying, "stopping"))

    def test_a_restart_finishes_the_switch_from_its_step(self) -> None:
        for step in ("stopping", "deploying"):
            with self.subTest(step), tempfile.TemporaryDirectory() as td:
                env, vm, service, mid = self._env(td)
                if step == "stopping":  # the manager ended while it waited for the old agent
                    vm.on_stop = "ignore"
                    env.on_wait = lambda _ev, _s: (_ for _ in ()).throw(KeyboardInterrupt())
                    with self.assertRaises(KeyboardInterrupt):
                        service.switch(mid, self._req(["qwen-image-2.1-uc"]))
                    vm.on_stop = "stop"
                else:  # it ended after the new agent was launched
                    service.switch(mid, self._req(["qwen-image-2.1-uc"]))
                env.on_wait = None
                vm.verbs.clear()
                restarted, again = self._restart(env)
                rec = restarted.get_record(mid)
                self.assertEqual((rec.phase, rec.switch.step, vm.plan_dep), (MachinePhase.deploying, "deploying", rec.deployment_id))
                self.assertFalse(restarted.is_bootstrapping(mid))
                if step == "stopping":
                    self.assertEqual(vm.verbs[:2], ["check", "stop-request"])  # asked again, then on as before
                    self.assertIn("upload", vm.verbs)
                else:
                    self.assertNotIn("upload", vm.verbs)  # its agent runs: nothing uploaded or launched again

    def test_a_restart_after_the_launch_waits_for_that_launchs_agent_and_never_launches_twice(self) -> None:
        """The status is not visible at the restart (the agent has not written it yet): a second launch would queue
        behind the first in the kernel, so the recorded launch is waited for; only a launch gone without its agent
        is followed by a new one."""
        for launch_alive in (True, False):
            with self.subTest(launch_alive=launch_alive), tempfile.TemporaryDirectory() as td:
                env, vm, service, mid = self._env(td)
                service.switch(mid, self._req(["qwen-image-2.1-uc"]))
                dep = env.deploy.get_record(mid).deployment_id
                vm.agent = None  # nothing to read yet
                vm.verbs.clear()
                waits: list[float] = []

                def wait(_ev: Any, seconds: float) -> None:
                    waits.append(seconds)
                    if launch_alive and len(waits) == 2:
                        vm.agent = (dep, "preparing")  # the recorded launch's agent writes its status

                env.on_wait = wait
                launches: list[list[str]] = []
                with mock.patch("manager.agent_launch.procs.is_matching_process", return_value=launch_alive):
                    restarted, _again = self._restart(env, launches=launches)
                if launch_alive:
                    self.assertEqual((launches, [v for v in vm.verbs if v in ("clear", "upload")]), ([], []))
                    self.assertEqual(restarted.get_record(mid).switch.step, "deploying")
                else:
                    self.assertEqual(len(launches), 1)  # launched once, after the recorded one was found gone
                    self.assertIn("upload", vm.verbs)

    def _restart(self, env: _Env, *, launches: list[list[str]] | None = None) -> tuple[DeployManager, switch.SwitchService]:
        def popen(argv: list[str], **_k: Any) -> Any:
            if launches is not None and "exec" in argv:
                launches.append(list(argv))
            return _launch(argv)

        restarted = DeployManager(
            config=env.cfg, store=env.store, catalog_store=env.cat_store, accounts=env.accounts,
            presets=env.presets, ssh=env.ssh, clock_fn=env.clock.now, popen_fn=popen,
            verify_identity_fn=lambda _s, _n, _m: True, spawn_workers=False, wait_fn=env._wait,
        )
        restarted.startup_adopt()
        for rec in restarted.list_records():
            self.assertTrue(restarted.is_bootstrapping(rec.id))  # the monitor leaves it to the switch
        again = switch.SwitchService(deploy=restarted, accounts=env.accounts, catalog_store=env.cat_store,
                                     ssh=env.ssh, clock_fn=env.clock.now)
        again.resume()
        return restarted, again


def _launch(argv: list[str]) -> Any:
    """A launch (`colab exec`) runs for as long as its agent does, as _Env's does."""
    return _FakePopen(rc=0, block_on=threading.Event() if "exec" in argv else None)


if __name__ == "__main__":
    unittest.main()
