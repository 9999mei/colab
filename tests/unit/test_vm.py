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


if __name__ == "__main__":
    unittest.main()
