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
from tests.fixtures.locks import hold_flock, lock_key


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
        stopped = {**_valid_status_dict(), "phase": "stopped", "error": "端口 8001（x）仍有服务应答"}
        self.assertEqual(vm.parse_status(json.dumps(stopped)).phase, "stopped")  # an agent ended by a stop request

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

    def test_parse_status_resources_accepts_legacy_7_and_cpu_9_keys_rejects_invalid(self) -> None:
        # 1. Legacy 7-key resources (missing cpu_percent/cpu_cores) passes cleanly.
        legacy = _valid_status_dict()
        st_leg = vm.parse_status(json.dumps(legacy))
        self.assertIsNotNone(st_leg.resources)
        assert st_leg.resources is not None
        self.assertNotIn("cpu_percent", st_leg.resources)

        # 2. 9-key resources with explicit None passes cleanly.
        with_none = _valid_status_dict()
        with_none["resources"]["cpu_percent"] = None
        with_none["resources"]["cpu_cores"] = None
        st_none = vm.parse_status(json.dumps(with_none))
        assert st_none.resources is not None
        self.assertIsNone(st_none.resources["cpu_percent"])
        self.assertIsNone(st_none.resources["cpu_cores"])

        # 3. 9-key resources with valid numeric bounds passes.
        with_cpu = _valid_status_dict()
        with_cpu["resources"]["cpu_percent"] = 42.5
        with_cpu["resources"]["cpu_cores"] = 12
        st_cpu = vm.parse_status(json.dumps(with_cpu))
        assert st_cpu.resources is not None
        self.assertEqual(st_cpu.resources["cpu_percent"], 42.5)
        self.assertEqual(st_cpu.resources["cpu_cores"], 12)

        # 4. Out-of-range, bool, non-finite, or unknown extra keys are rejected with VmProtocolError.
        for bad_patch in (
            {"cpu_percent": -0.1},
            {"cpu_percent": 100.1},
            {"cpu_percent": True},
            {"cpu_percent": "50"},
            {"cpu_cores": 0},
            {"cpu_cores": -4},
            {"cpu_cores": True},
            {"cpu_cores": 4.5},
            {"bogus_metric": 1},
        ):
            doc = _valid_status_dict()
            doc["resources"].update(bad_patch)
            with self.assertRaises(vm.VmProtocolError, msg=f"should reject {bad_patch}"):
                vm.parse_status(json.dumps(doc))

        # Non-finite float (NaN / Inf) rejected directly in validator as well.
        for non_finite in (float("nan"), float("inf"), float("-inf")):
            doc_nf = _valid_status_dict()["resources"]
            doc_nf["cpu_percent"] = non_finite
            with self.assertRaises(vm.VmProtocolError):
                vm._validate_resources(doc_nf)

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

    def test_write_idle_minutes_sends_the_guarded_write_and_reads_its_answer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = _target(Path(td))
            runner = FakeRunner()
            ssh = SshLink(runner)
            runner.enqueue(CommandResult(stdout='{"written": true}\n'))
            vm.write_idle_minutes(ssh, target, 60, "dep-1234")
            argv = shlex.split(runner.calls[0].argv[-1])
            self.assertEqual(argv[3:], ["/content/colab-agent/plan.json", "/content/colab-agent/idle-minutes", "60", "dep-1234"])

            runner.enqueue(CommandResult(stdout='{"written": false, "plan_deployment_id": "dep-old"}\n'))
            with self.assertRaisesRegex(vm.AgentNotUploaded, "plan.json 属于 'dep-old'"):
                vm.write_idle_minutes(ssh, target, 60, "dep-1234")
            for out in ("garbage", ""):  # an empty answer (a stand-in that knows nothing of the guard) is no write
                runner.enqueue(CommandResult(stdout=out))
                with self.assertRaises(vm.VmProtocolError):
                    vm.write_idle_minutes(ssh, target, 60, "dep-1234")
            with self.assertRaises(ValueError):
                vm.write_idle_minutes(ssh, target, 25, "dep-1234")

    def test_request_agent_stop_sends_the_guarded_write_of_the_deployment_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = _target(Path(td))
            runner = FakeRunner()
            ssh = SshLink(runner)
            runner.enqueue(CommandResult(stdout='{"written": true}\n'))
            vm.request_agent_stop(ssh, target, "dep-1234")
            argv = shlex.split(runner.calls[0].argv[-1])
            self.assertEqual(argv[2], vm._REMOTE_GUARDED_WRITE_SCRIPT)  # the script the idle write's test runs
            self.assertEqual(argv[3:], ["/content/colab-agent/plan.json", "/content/colab-agent/stop-request",
                                        "dep-1234", "dep-1234"])
            runner.enqueue(CommandResult(stdout='{"written": false, "plan_deployment_id": "dep-new"}\n'))
            with self.assertRaisesRegex(vm.AgentNotUploaded, "plan.json 属于 'dep-new'"):
                vm.request_agent_stop(ssh, target, "dep-1234")

    def test_withdraw_agent_stop_sends_the_guarded_removal_of_the_request(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = _target(Path(td))
            runner = FakeRunner()
            ssh = SshLink(runner)
            runner.enqueue(CommandResult(stdout='{"written": true}\n'))
            vm.withdraw_agent_stop(ssh, target, "dep-1234")
            argv = shlex.split(runner.calls[0].argv[-1])
            self.assertEqual(argv[2], vm._REMOTE_GUARDED_WRITE_SCRIPT)
            self.assertEqual(argv[3:], ["/content/colab-agent/plan.json", "/content/colab-agent/stop-request",
                                        vm._REMOVE, "dep-1234"])
            runner.enqueue(CommandResult(stdout='{"written": false, "plan_deployment_id": "dep-new"}\n'))
            with self.assertRaises(vm.AgentNotUploaded):
                vm.withdraw_agent_stop(ssh, target, "dep-1234")

    def test_clear_other_deployment_sends_its_paths_and_reads_each_answer(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            target = _target(Path(td))
            runner = FakeRunner()
            ssh = SshLink(runner)
            answers = [
                ('{"result": "absent"}', vm.ClearResult("absent")),
                ('{"result": "own"}', vm.ClearResult("own")),
                ('{"result": "foreign_agent", "pid": 812}', vm.ClearResult("foreign_agent", pid=812)),
                ('{"result": "cleared", "removed": ["agent.log", "plan.json"]}',
                 vm.ClearResult("cleared", removed=("agent.log", "plan.json"))),
            ]
            for out, expected in answers:
                runner.enqueue(CommandResult(stdout=out))
                self.assertEqual(vm.clear_other_deployment(ssh, target, "dep-new"), expected)
            argv = shlex.split(runner.calls[0].argv[-1])
            self.assertEqual(argv[3:], ["/content/colab-agent", "/content/colab-agent/plan.json",
                                        "/content/colab-agent/agent.lock", "/proc/locks", "dep-new"])
            for out in ('{"result": "error", "error": "cannot read the lock table: x"}', '{"result": "cleared"}', "x"):
                runner.enqueue(CommandResult(stdout=out))
                with self.assertRaises(vm.VmProtocolError):
                    vm.clear_other_deployment(ssh, target, "dep-new")

    def test_cleanup_smoke_outputs_deletes_only_matching_prefix_and_rejects_traversal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = _target(base)
            out_dir = base / "output"
            out_dir.mkdir()
            (out_dir / "consolesmoke_abcd1234_00001_.png").write_bytes(b"smoke1")
            (out_dir / "consolesmoke_abcd1234_00002_.png").write_bytes(b"smoke2")
            (out_dir / "user_render_00001_.png").write_bytes(b"keep")

            def _exec_cleanup(call):
                tokens = shlex.split(call.argv[-1])
                self.assertEqual(tokens[:2], ["python3", "-c"])
                self.assertEqual(tokens[3], "/content/comfy-io/dep-1/qwen-image-2.1-uc/output")
                compiled = compile(tokens[2], "<vm_cleanup>", "exec")
                buf = io.StringIO()
                with (
                    patch.object(sys, "argv", ["<vm_cleanup>", str(out_dir), tokens[4]]),
                    contextlib.redirect_stdout(buf),
                ):
                    exec(compiled, {})  # noqa: S102
                return CommandResult(stdout=buf.getvalue())

            runner = FakeRunner(handler=_exec_cleanup)
            ssh = SshLink(runner)

            removed = vm.cleanup_smoke_outputs(
                ssh, target, "dep-1", "qwen-image-2.1-uc", "consolesmoke_abcd1234"
            )
            self.assertEqual(removed, 2)
            self.assertEqual([p.name for p in out_dir.iterdir()], ["user_render_00001_.png"])

            calls_before = len(runner.calls)
            for bad_args in (
                ("../escape", "qwen-image-2.1-uc", "consolesmoke_abcd1234"),
                ("dep-1", "../escape", "consolesmoke_abcd1234"),
                ("dep-1", "qwen-image-2.1-uc", "user_render"),
                ("dep-1", "qwen-image-2.1-uc", "consolesmoke_abcd1234;rm -rf /"),
            ):
                with self.assertRaises(ValueError):
                    vm.cleanup_smoke_outputs(ssh, target, *bad_args)
            self.assertEqual(len(runner.calls), calls_before)

    def test_collect_comfy_bundle_files_builds_manifest_and_cross_checks_workflows(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cn_dir = root / "comfy_assets" / "custom_nodes" / "colab_routers"
            cn_dir.mkdir(parents=True)
            (cn_dir / "__init__.py").write_text("NODE_CLASS_MAPPINGS = {}\n", encoding="utf-8")
            (cn_dir / "h3.py").write_text("FPS = 24\n", encoding="utf-8")
            (cn_dir / "__pycache__").mkdir()
            (cn_dir / "__pycache__" / "junk.pyc").write_bytes(b"pyc")

            wf_dir = root / "comfy_assets" / "workflows"
            wf_dir.mkdir(parents=True)
            wf_doc = {
                "lora": {
                    "class_type": "LoraLoaderModelOnly",
                    "inputs": {"lora_name": "turbo.safetensors"},
                },
                "cn": {
                    "class_type": "ModelPatchLoader",
                    "inputs": {"name": "cn_union.safetensors"},
                },
            }
            (wf_dir / "h3_auto_api.json").write_text(json.dumps(wf_doc), encoding="utf-8")

            plan = {
                "deployment_id": "dep-v1",
                "instances": [
                    {
                        "entry_id": "minimax-h3",
                        "engine": "comfyui",
                        "entry": {
                            "id": "minimax-h3",
                            "engine_args": {
                                "files": [
                                    {"target": "loras/turbo.safetensors"},
                                    {"target": "model_patches/cn_union.safetensors"},
                                ],
                                "custom_nodes": [
                                    {"name": "colab_routers", "source": "comfy_assets/custom_nodes/colab_routers"}
                                ],
                                "workflows": [
                                    {"name": "h3_auto_api.json", "source": "comfy_assets/workflows/h3_auto_api.json"}
                                ],
                            },
                        },
                    }
                ],
            }

            extra = vm.collect_comfy_bundle_files(root, plan)
            self.assertIn("comfy_assets/custom_nodes/colab_routers/__init__.py", extra)
            self.assertIn("comfy_assets/custom_nodes/colab_routers/h3.py", extra)
            self.assertIn("comfy_assets/workflows/h3_auto_api.json", extra)
            self.assertIn("comfy_assets/.manifest.json", extra)
            self.assertFalse(any("__pycache__" in k for k in extra))

            manifest = json.loads(extra["comfy_assets/.manifest.json"].decode("utf-8"))
            self.assertEqual(set(manifest["custom_nodes"]["colab_routers"].keys()), {"__init__.py", "h3.py"})
            self.assertIn("h3_auto_api.json", manifest["workflows"])

            # Workflow referencing undeclared weight fails loudly via shared validate_comfy_graph_loaders!
            bad_wf = dict(wf_doc)
            bad_wf["lora"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"lora_name": "missing_lora.safetensors"},
            }
            (wf_dir / "h3_auto_api.json").write_text(json.dumps(bad_wf), encoding="utf-8")
            with self.assertRaises(ValueError) as loader_ctx:
                vm.collect_comfy_bundle_files(root, plan)
            self.assertIn("lora_name='missing_lora.safetensors'", str(loader_ctx.exception))

            # Invalid workflow JSON rejected.
            (wf_dir / "h3_auto_api.json").write_text("{not-json", encoding="utf-8")
            with self.assertRaises(ValueError):
                vm.collect_comfy_bundle_files(root, plan)

            # Symlink escape outside comfy_assets rejected.
            outside = root / "outside_secret"
            outside.mkdir()
            (outside / "__init__.py").write_text("x = 1\n", encoding="utf-8")
            (wf_dir / "h3_auto_api.json").write_text(json.dumps(wf_doc), encoding="utf-8")
            sym_node = root / "comfy_assets" / "custom_nodes" / "escape_link"
            sym_node.symlink_to(outside)
            plan["instances"][0]["entry"]["engine_args"]["custom_nodes"] = [
                {"name": "escape_link", "source": "comfy_assets/custom_nodes/escape_link"}
            ]
            with self.assertRaises(ValueError):
                vm.collect_comfy_bundle_files(root, plan)



class _AgentDir:
    """A VM's /content laid out in a temp dir: the agent's directory with what a deployment leaves there,
    the model caches beside it, and a lock table file in the kernel's format."""

    def __init__(self, root: Path) -> None:
        self.content = root / "content"
        self.agent = self.content / "colab-agent"
        self.locks = root / "proc-locks"
        self.locks.write_text("", encoding="utf-8")
        self.models = self.content / "models" / "vllm" / "qwen3-8b-fp8"

    def fill(self, plan_deployment: str | None) -> None:
        """What a deployment leaves: code, plan, bundled ComfyUI assets, status, logs, idle-minutes, lock."""
        (self.agent / "agent").mkdir(parents=True)
        (self.agent / "agent" / "main.py").write_text("# agent\n", encoding="utf-8")
        if plan_deployment is not None:
            (self.agent / "plan.json").write_text(json.dumps({"deployment_id": plan_deployment}), encoding="utf-8")
        (self.agent / "comfy_assets" / "custom_nodes" / "old_node").mkdir(parents=True)
        (self.agent / "comfy_assets" / "custom_nodes" / "old_node" / "__init__.py").write_text("", encoding="utf-8")
        (self.agent / "status.json").write_text(json.dumps({"deployment_id": plan_deployment or "x"}), encoding="utf-8")
        (self.agent / "agent.log").write_text("[10:00:00] old line\n", encoding="utf-8")
        (self.agent / "qwen3-8b-fp8.log").write_text("engine\n", encoding="utf-8")
        (self.agent / "idle-minutes").write_text("30\n", encoding="utf-8")
        (self.agent / "agent.lock").write_text("4242\n", encoding="utf-8")
        self.models.mkdir(parents=True)
        (self.models / "weights.safetensors").write_bytes(b"w")

    def clear(self, dep: str) -> dict:
        import subprocess

        proc = subprocess.run(
            [sys.executable, "-c", vm._REMOTE_CLEAR_OTHER_SCRIPT, str(self.agent), str(self.agent / "plan.json"),
             str(self.agent / "agent.lock"), str(self.locks), dep],
            capture_output=True, text=True, timeout=60, check=True,
        )
        return json.loads(proc.stdout)

    def write_idle(self, minutes: int, dep: str) -> dict:
        return self.guarded("idle-minutes", str(minutes), dep)

    def guarded(self, name: str, text: str, dep: str) -> dict:
        import subprocess

        proc = subprocess.run(
            [sys.executable, "-c", vm._REMOTE_GUARDED_WRITE_SCRIPT, str(self.agent / "plan.json"),
             str(self.agent / name), text, dep],
            capture_output=True, text=True, timeout=60, check=True,
        )
        return json.loads(proc.stdout)

    def entries(self) -> list[str]:
        return sorted(p.name for p in self.agent.iterdir()) if self.agent.is_dir() else []


class TestAgentDirectoryScripts(unittest.TestCase):
    """The leftover step and the guarded idle write, run as written against a temp tree."""

    ALL = ["agent", "agent.lock", "agent.log", "comfy_assets", "idle-minutes", "plan.json", "qwen3-8b-fp8.log",
           "status.json"]

    def test_a_machine_with_no_agent_directory_finds_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _AgentDir(Path(td))
            d.content.mkdir()
            self.assertEqual(d.clear("dep-new"), {"result": "absent"})
            self.assertFalse(d.agent.exists())

    def test_this_deployments_directory_is_kept_whole(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _AgentDir(Path(td))
            d.fill("dep-new")
            self.assertEqual(d.clear("dep-new"), {"result": "own"})
            self.assertEqual(d.entries(), self.ALL)
            self.assertEqual((d.agent / "idle-minutes").read_text(encoding="utf-8"), "30\n")

    def test_another_deployments_directory_is_emptied_and_the_caches_kept(self) -> None:
        for owner in ("dep-old", None, "garbage"):
            with self.subTest(plan=owner), tempfile.TemporaryDirectory() as td:
                d = _AgentDir(Path(td))
                d.fill(None if owner in (None, "garbage") else owner)
                expected = [n for n in self.ALL if owner is not None or n != "plan.json"]
                if owner == "garbage":
                    (d.agent / "plan.json").write_text("{not json", encoding="utf-8")
                    expected = self.ALL
                self.assertEqual(d.clear("dep-new"), {"result": "cleared", "removed": expected})
                self.assertEqual(d.entries(), [])
                self.assertTrue((d.models / "weights.safetensors").is_file())

    def test_nothing_is_removed_under_an_agent_that_holds_its_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _AgentDir(Path(td))
            d.fill("dep-old")
            d.locks.write_text(f"5: FLOCK  ADVISORY  WRITE 4242 {lock_key(d.agent / 'agent.lock')} 0 EOF\n", encoding="utf-8")
            self.assertEqual(d.clear("dep-new"), {"result": "foreign_agent", "pid": 4242})
            self.assertEqual(d.entries(), self.ALL)

    def test_an_unreadable_lock_table_removes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _AgentDir(Path(td))
            d.fill("dep-old")
            d.locks.unlink()
            out = d.clear("dep-new")
            self.assertEqual(out["result"], "error")
            self.assertEqual(d.entries(), self.ALL)

    def test_idle_minutes_are_written_only_beside_this_deployments_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _AgentDir(Path(td))
            d.fill("dep-old")
            self.assertEqual(d.write_idle(0, "dep-new"), {"written": False, "plan_deployment_id": "dep-old"})
            self.assertEqual((d.agent / "idle-minutes").read_text(encoding="utf-8"), "30\n")
            self.assertEqual(d.write_idle(0, "dep-old"), {"written": True})
            self.assertEqual((d.agent / "idle-minutes").read_text(encoding="utf-8"), "0\n")
            self.assertFalse((d.agent / "idle-minutes.tmp").exists())
            (d.agent / "plan.json").unlink()
            self.assertEqual(d.write_idle(15, "dep-old"), {"written": False, "plan_deployment_id": None})

    def test_a_stop_request_is_withdrawn_only_beside_this_deployments_plan(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _AgentDir(Path(td))
            d.fill("dep-old")
            self.assertEqual(d.guarded("stop-request", "dep-old", "dep-old"), {"written": True})
            self.assertEqual(d.guarded("stop-request", vm._REMOVE, "dep-new"), {"written": False, "plan_deployment_id": "dep-old"})
            self.assertEqual((d.agent / "stop-request").read_text(encoding="utf-8"), "dep-old\n")
            self.assertEqual(d.guarded("stop-request", vm._REMOVE, "dep-old"), {"written": True})
            self.assertFalse((d.agent / "stop-request").exists())
            self.assertEqual(d.guarded("stop-request", vm._REMOVE, "dep-old"), {"written": True})  # already gone

    @unittest.skipUnless(Path("/proc/locks").is_file(), "Linux only: the kernel's lock table")
    def test_a_real_lock_holder_keeps_its_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = _AgentDir(Path(td))
            d.fill("dep-old")
            d.locks = Path("/proc/locks")
            holder = hold_flock(self, d.agent / "agent.lock")
            self.assertEqual(d.clear("dep-new"), {"result": "foreign_agent", "pid": holder.pid})
            self.assertEqual(d.entries(), self.ALL)


if __name__ == "__main__":
    unittest.main()
