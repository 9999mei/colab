"""Unit tests for ComfyUI VM engine (Decision #13 fixed paths/reuse, B2, B6, N2, N3, N4)."""

from __future__ import annotations

import hashlib
import json
import signal
import tempfile
import unittest
from pathlib import Path
from typing import Any

from agent.convert import write_sha256_marker
from agent.engines import DeterministicFailure
from agent.engines.comfy import ComfyEngine, argv_has_flag_value, parse_compute_backend
from agent.plan import InstancePlan

_PNG_SAMPLE = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32


class _FakeResp:
    def __init__(self, status: int, body: bytes) -> None:
        self.status = status
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> _FakeResp:
        return self

    def __exit__(self, *args: object) -> None:
        return None


class _FakeProc:
    def __init__(self, pid: int = 4242) -> None:
        self.pid = pid
        self.terminated = False
        self.returncode: int | None = None

    def poll(self) -> int | None:
        return self.returncode

    def terminate(self) -> None:
        self.terminated = True
        self.returncode = 0

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0

    def kill(self) -> None:
        self.returncode = -9


def _make_comfy_inst(
    *,
    gguf_bytes: bytes = b"GGUF_SOURCE_DATA",
    clip_bytes: bytes = b"CLIP_WEIGHT_DATA",
    conv_bytes: bytes = b"CONVERTED_SAFETENSORS_DATA",
    deployment_id: str = "dep-42",
) -> InstancePlan:
    ref = "0b05cd8a3683cbf0c291b1472bb8b64da41de9ae"
    rev = "a" * 40
    return InstancePlan(
        index=0,
        port=8001,
        entry_id="qwen-image-2.1-uc",
        served_name="qwen-image-2.1",
        kind="image",
        engine="comfyui",
        vram_share=0.625,
        deployment_id=deployment_id,
        entry={
            "id": "qwen-image-2.1-uc",
            "name": "Qwen Image",
            "kind": "image",
            "engine": "comfyui",
            "served_name": "qwen-image-2.1",
            "engine_args": {
                "comfyui": {
                    "repo": "https://github.com/Comfy-Org/ComfyUI.git",
                    "ref": ref,
                    "extra_args": [],
                },
                "python": "3.14",
                "torch": {
                    "index": "https://download.pytorch.org/whl/cu130",
                    "packages": ["torch==2.14.1", "torchvision==0.29.1", "torchaudio==2.11.0"],
                },
                "extra_packages": ["gguf==0.19.0", "huggingface_hub[hf_xet]"],
                "max_run_minutes": 60,
                "files": [
                    {
                        "role": "unet_gguf",
                        "repo": "0xSojalSec/Qwen-Image-2.1-Uncensored-HF",
                        "revision": rev,
                        "path": "qwen-image-2.1-UC-BF16.gguf",
                        "sha256": hashlib.sha256(gguf_bytes).hexdigest(),
                        "bytes": len(gguf_bytes),
                        "target": "gguf_src/qwen-image-2.1-UC-BF16.gguf",
                    },
                    {
                        "role": "clip",
                        "repo": "Comfy-Org/Qwen-Image-2.1",
                        "revision": rev,
                        "path": "text_encoders/qwen3vl_8b_bf16.safetensors",
                        "sha256": hashlib.sha256(clip_bytes).hexdigest(),
                        "bytes": len(clip_bytes),
                        "target": "text_encoders/qwen3vl_8b_bf16.safetensors",
                    },
                ],
                "convert": [
                    {
                        "source": "unet_gguf",
                        "target": "diffusion_models/qwen-image-2.1-UC-BF16.safetensors",
                        "bytes": len(conv_bytes),
                        "sha256": hashlib.sha256(conv_bytes).hexdigest(),
                        "remove_source": True,
                    }
                ],
                "smoke": {
                    "timeout_s": 900,
                    "graph": {
                        "save": {
                            "class_type": "SaveImage",
                            "inputs": {"images": ["x", 0], "filename_prefix": ""},
                        }
                    },
                },
            },
        },
    )


class TestAgentComfy(unittest.TestCase):
    def test_steps_derivation_includes_convert_and_smoke(self) -> None:
        inst = _make_comfy_inst()
        keys = [s["key"] for s in ComfyEngine().steps([inst])]
        self.assertEqual(
            keys,
            [
                "install:comfyui",
                "download:qwen-image-2.1-uc",
                "convert:qwen-image-2.1-uc",
                "start:qwen-image-2.1-uc",
                "smoke:qwen-image-2.1-uc",
            ],
        )

    def test_parse_compute_backend_strips_ansi_and_respects_priority(self) -> None:
        log = (
            "\x1b[32mFound comfy_kitchen backend eager: {'available': True, 'disabled': False}\x1b[0m\n"
            "\x1b[33mFound comfy_kitchen backend cuda: {'available': True, 'disabled': True}\x1b[0m\n"
            "Found comfy_kitchen backend \x1b[1;36mtriton\x1b[0m: {'available': \x1b[32mTrue\x1b[0m, 'disabled': False}\n"
        )
        self.assertEqual(parse_compute_backend(log), "triton")

        log_cuda = (
            "Found comfy_kitchen backend eager: {'available': True, 'disabled': False}\n"
            "Found comfy_kitchen backend cuda: {'available': True, 'disabled': False}\n"
        )
        self.assertEqual(parse_compute_backend(log_cuda), "cuda")
        self.assertIsNone(parse_compute_backend("unrelated log lines"))

    def test_install_for_fresh_and_decision13_reuse_skips_reinstall(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inst = _make_comfy_inst()
            ref = inst.entry["engine_args"]["comfyui"]["ref"]
            cmds: list[list[str]] = []

            def _fake_run(cmd: list[str], env_extra: dict | None = None) -> None:
                cmds.append(cmd)
                if cmd[:2] == ["uv", "venv"]:
                    py = Path(cmd[-1]) / "bin" / "python"
                    py.parent.mkdir(parents=True, exist_ok=True)
                    py.write_text("#!/bin/sh\n", encoding="utf-8")
                if cmd[:2] == ["git", "init"]:
                    cdir = Path(cmd[2])
                    (cdir / "main.py").write_text("# comfy\n", encoding="utf-8")
                    (cdir / "requirements.txt").write_text("aiohttp\n", encoding="utf-8")

            eng = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                which_fn=lambda _n: None,
                cuda_check_fn=lambda _py: (True, "cuda_available=True device_count=1"),
                git_head_fn=lambda _d: ref,
            )
            logs: list[str] = []
            eng.install_for([inst], _fake_run, logs.append)
            # Installed uv + uv venv + git init/fetch/checkout + torch + requirements/extra_packages.
            self.assertTrue(any(c[:2] == ["pip", "install"] and "uv" in c for c in cmds))
            self.assertTrue(any(c[:3] == ["uv", "venv", "--python"] and "3.14" in c for c in cmds))
            self.assertTrue(any("fetch" in c and "--depth" in c for c in cmds))
            self.assertTrue(any("gguf==0.19.0" in c for c in cmds))
            self.assertTrue(eng.install_marker.is_file())

            # Decision #13: second call reuses runtime with ZERO subprocess commands.
            cmds.clear()
            logs.clear()
            eng.install_for([inst], _fake_run, logs.append)
            self.assertEqual(cmds, [])
            self.assertTrue(any("跳过重装" in m for m in logs))

    def test_install_for_cuda_failure_and_git_mismatch_raise_deterministic_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inst = _make_comfy_inst()
            ref = inst.entry["engine_args"]["comfyui"]["ref"]

            eng_bad_git = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "rt_git",
                io_root=root / "io",
                which_fn=lambda _n: "/usr/bin/uv",
                cuda_check_fn=lambda _py: (True, "ok"),
                git_head_fn=lambda _d: "f" * 40,
            )
            with self.assertRaises(DeterministicFailure) as ctx_g:
                eng_bad_git.install_for([inst], lambda _c, **kw: None, lambda _m: None)
            self.assertIn("提交核对", str(ctx_g.exception))

            eng_no_cuda = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "rt_cuda",
                io_root=root / "io",
                which_fn=lambda _n: "/usr/bin/uv",
                cuda_check_fn=lambda _py: (False, "cuda_available=False"),
                git_head_fn=lambda _d: ref,
            )
            with self.assertRaises(DeterministicFailure) as ctx_c:
                eng_no_cuda.install_for([inst], lambda _c, **kw: None, lambda _m: None)
            self.assertIn("CUDA", str(ctx_c.exception))

    def test_decision13_download_skips_source_gguf_when_converted_target_verified(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf_data = b"GGUF_SOURCE_DATA"
            clip_data = b"CLIP_WEIGHT_DATA"
            conv_data = b"CONVERTED_SAFETENSORS_DATA"
            inst = _make_comfy_inst(gguf_bytes=gguf_data, clip_bytes=clip_data, conv_bytes=conv_data)

            models_dir = root / "models"
            # Pre-seed verified converted safetensors target (no GGUF source on disk!).
            conv_target = models_dir / "diffusion_models/qwen-image-2.1-UC-BF16.safetensors"
            conv_target.parent.mkdir(parents=True, exist_ok=True)
            conv_target.write_bytes(conv_data)
            write_sha256_marker(
                conv_target, size=len(conv_data), sha256=hashlib.sha256(conv_data).hexdigest()
            )

            downloaded_paths: list[str] = []

            def _fake_hf(cmd: list[str], env_extra: dict | None = None) -> None:
                rel_path = cmd[3]
                downloaded_paths.append(rel_path)
                stage = Path(cmd[cmd.index("--local-dir") + 1]) / rel_path
                stage.parent.mkdir(parents=True, exist_ok=True)
                stage.write_bytes(clip_data)

            eng = ComfyEngine(
                models_root=models_dir,
                runtime_root=root / "runtime",
                io_root=root / "io",
                which_fn=lambda _n: "/usr/bin/hf",
            )
            logs: list[str] = []
            eng.download_for(inst, _fake_hf, logs.append)
            # Only clip downloaded; 14.23 GB source GGUF skipped because converted target is verified!
            self.assertEqual(downloaded_paths, ["text_encoders/qwen3vl_8b_bf16.safetensors"])
            self.assertTrue(any("跳过源权重" in m for m in logs))

            # Repeat download_for -> ZERO downloads (both clip & converted target cached!).
            downloaded_paths.clear()
            eng.download_for(inst, _fake_hf, logs.append)
            self.assertEqual(downloaded_paths, [])

    def test_download_corrupt_file_retries_and_raises_deterministic_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inst = _make_comfy_inst()
            attempts = 0

            def _corrupt_hf(cmd: list[str], env_extra: dict | None = None) -> None:
                nonlocal attempts
                attempts += 1
                rel_path = cmd[3]
                stage = Path(cmd[cmd.index("--local-dir") + 1]) / rel_path
                stage.parent.mkdir(parents=True, exist_ok=True)
                stage.write_bytes(b"CORRUPTED")

            eng = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                which_fn=lambda _n: "/usr/bin/hf",
            )
            with self.assertRaises(DeterministicFailure) as ctx:
                eng.download_for(inst, _corrupt_hf, lambda _m: None)
            self.assertEqual(attempts, 2)
            self.assertIn("校验失败", str(ctx.exception))

    def test_start_precreates_five_dirs_and_can_reuse_checks_models_and_user_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inst = _make_comfy_inst(deployment_id="dep-99")
            captured: dict[str, Any] = {}

            def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
                captured["cmd"] = cmd
                return _FakeProc()

            eng = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
            )
            proc = eng.start(inst, root / "models", root / "agent" / "qwen.log", _fake_popen)
            cmd = captured["cmd"]
            dirs = eng.io_dirs(inst)
            for d in (root / "models", dirs["user"], dirs["input"], dirs["output"], dirs["temp"]):
                self.assertTrue(d.is_dir(), f"must pre-create {d}")
            self.assertTrue(argv_has_flag_value(cmd, "--models-directory", str(root / "models")))
            self.assertTrue(argv_has_flag_value(cmd, "--user-directory", str(dirs["user"])))
            self.assertTrue(argv_has_flag_value(cmd, "--input-directory", str(dirs["input"])))
            self.assertTrue(argv_has_flag_value(cmd, "--output-directory", str(dirs["output"])))
            self.assertTrue(argv_has_flag_value(cmd, "--temp-directory", str(dirs["temp"])))
            self.assertIn("--disable-auto-launch", cmd)
            # No limit in the plan -> no flag: ComfyUI keeps its own default (the manager repeats no number).
            self.assertNotIn("--max-upload-size", cmd)
            limited = _make_comfy_inst(deployment_id="dep-99")
            limited.entry["engine_args"]["max_upload_mb"] = 512
            eng.start(limited, root / "models", root / "agent" / "qwen2.log", _fake_popen)
            self.assertTrue(argv_has_flag_value(captured["cmd"], "--max-upload-size", "512"))

            # Decision #13 can_reuse: matching argv -> True; mismatched user dir -> raises RuntimeError.
            eng_reuse = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                urlopen_fn=lambda _u, timeout=3: _FakeResp(
                    200, json.dumps({"system": {"argv": cmd}}).encode()
                ),
            )
            self.assertTrue(eng_reuse.can_reuse(inst))

            other_inst = _make_comfy_inst(deployment_id="dep-other")
            with self.assertRaises(RuntimeError) as ctx:
                eng_reuse.can_reuse(other_inst)
            self.assertIn("其他 ComfyUI", str(ctx.exception))

            # stop() ends the instance's process group and removes ONLY isolated io_dir, preserving shared models/runtime!
            (root / "models" / "keep.bin").write_bytes(b"keep")
            signals: list[tuple[int, int]] = []
            eng.killpg_fn = lambda pgid, sig: signals.append((pgid, sig))
            eng.getpgid_fn = lambda pid: pid  # started with start_new_session: it leads its own group
            eng.waitid_fn = lambda *_a: object()  # exited at once
            eng.record_group(proc)
            eng.stop(inst, proc)
            self.assertEqual(signals, [(4242, signal.SIGTERM), (4242, signal.SIGKILL)])
            self.assertFalse(dirs["base"].exists())
            self.assertTrue((root / "models" / "keep.bin").is_file())

    def test_smoke_injects_agentsmoke_prefix_parses_backend_and_cleans_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inst = _make_comfy_inst(deployment_id="dep-smk")
            submitted: dict[str, Any] = {}
            poll_count = 0

            eng_dirs_ref: dict[str, Path] = {}

            def _fake_url(req: Any, timeout: float = 5.0) -> _FakeResp:
                nonlocal poll_count
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if url.endswith("/prompt"):
                    body = json.loads(req.data.decode("utf-8"))
                    submitted["prompt"] = body["prompt"]
                    submitted["extra_data"] = body.get("extra_data")
                    prefix = body["prompt"]["save"]["inputs"]["filename_prefix"]
                    # Create simulated output file that smoke() must clean up.
                    out_file = eng_dirs_ref["output"] / f"{prefix}_00001_.png"
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(_PNG_SAMPLE)
                    return _FakeResp(200, json.dumps({"prompt_id": "job-1"}).encode())
                if "/api/jobs/job-1" in url:
                    poll_count += 1
                    if poll_count == 1:
                        return _FakeResp(200, json.dumps({"id": "job-1", "status": "in_progress"}).encode())
                    prefix = submitted["prompt"]["save"]["inputs"]["filename_prefix"]
                    return _FakeResp(
                        200,
                        json.dumps(
                            {
                                "id": "job-1",
                                "status": "completed",
                                "preview_output": {
                                    "filename": f"{prefix}_00001_.png",
                                    "subfolder": "",
                                    "type": "output",
                                },
                            }
                        ).encode(),
                    )
                if "/view?" in url:
                    return _FakeResp(200, _PNG_SAMPLE)
                raise AssertionError(f"unexpected URL {url}")

            eng = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                urlopen_fn=_fake_url,
                sleep_fn=lambda _s: None,
            )
            eng_dirs_ref.update(eng.io_dirs(inst))
            log_path = root / "qwen-image-2.1-uc.log"
            log_path.write_text(
                "\x1b[1;32mFound comfy_kitchen backend cuda: {'available': True, 'disabled': False}\x1b[0m\n",
                encoding="utf-8",
            )
            eng.smoke(inst, root / "models", lambda _m: None, log_path=log_path)

            prefix = submitted["prompt"]["save"]["inputs"]["filename_prefix"]
            self.assertTrue(prefix.startswith("agentsmoke_"))
            # Tagged so the job list reports it as a smoke job in every state (agent.protocol rule).
            self.assertEqual(submitted["extra_data"], {"extra_pnginfo": {"workflow": {"id": prefix}}})
            # Output artifact cleaned up on success.
            self.assertEqual(list(eng_dirs_ref["output"].glob("agentsmoke_*")), [])
            self.assertEqual(eng._compute_backends[inst.entry_id], "cuda")

            # Reused run skips redundant smoke via .smoke_ok.json marker.
            eng_skip = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                urlopen_fn=lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should skip smoke")),
            )
            eng_skip.smoke(inst, root / "models", lambda _m: None, log_path=log_path, reused=True)
            self.assertEqual(eng_skip._compute_backends[inst.entry_id], "cuda")

    def test_measure_counts_images_excluding_smoke_and_detects_stuck_job(self) -> None:
        now = [1000.0]
        jobs_payload = {
            "jobs": [
                {"id": "j1", "status": "completed", "preview_output": {"filename": "ComfyUI_00001_.png"}},
                {"id": "j2", "status": "completed", "preview_output": {"filename": "consolesmoke_abcd1234_00001_.png"}},
                {"id": "j3", "status": "completed", "preview_output": {"filename": "agentsmoke_12345678_00001_.png"}},
                {"id": "j4", "status": "in_progress"},
                {"id": "j5", "status": "pending"},
            ]
        }
        eng = ComfyEngine(
            urlopen_fn=lambda _r, timeout=5: _FakeResp(200, json.dumps(jobs_payload).encode()),
            clock_fn=lambda: now[0],
        )
        inst = _make_comfy_inst()

        m1 = eng.measure(inst)
        self.assertTrue(m1["busy"])
        self.assertFalse(m1.get("failed", False))
        self.assertEqual(m1["view"]["images_done"], 1)  # excludes consolesmoke_ & agentsmoke_
        self.assertEqual(m1["view"]["running"], 1)
        self.assertEqual(m1["view"]["pending"], 1)
        self.assertFalse(m1["view"]["stuck"])

        # Advance past max_run_minutes (60m = 3600s) -> stuck job reported as failed!
        now[0] += 3601.0
        m2 = eng.measure(inst)
        self.assertFalse(m2["busy"])
        self.assertTrue(m2["failed"])
        self.assertTrue(m2["view"]["stuck"])
        self.assertIn("j4", m2["error"])

    def _write_bundle(
        self,
        bundle_root: Path,
        *,
        node_files: dict[str, bytes],
        workflow_bytes: bytes = b'{"router": {"class_type": "H3AutoRouter", "inputs": {}}}',
    ) -> None:
        cn_dir = bundle_root / "comfy_assets" / "custom_nodes" / "colab_routers"
        if cn_dir.exists():
            import shutil

            shutil.rmtree(cn_dir)
        cn_dir.mkdir(parents=True, exist_ok=True)
        cn_hashes: dict[str, str] = {}
        for rel, data in node_files.items():
            p = cn_dir / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            cn_hashes[rel] = hashlib.sha256(data).hexdigest()

        wf_dir = bundle_root / "comfy_assets" / "workflows"
        wf_dir.mkdir(parents=True, exist_ok=True)
        (wf_dir / "h3_auto_api.json").write_bytes(workflow_bytes)
        manifest = {
            "version": 1,
            "custom_nodes": {"colab_routers": cn_hashes},
            "workflows": {"h3_auto_api.json": hashlib.sha256(workflow_bytes).hexdigest()},
        }
        (bundle_root / "comfy_assets" / ".manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )

    def _make_video_inst(self, *, deployment_id: str = "dep-vid") -> InstancePlan:
        inst = _make_comfy_inst(deployment_id=deployment_id)
        entry = json.loads(json.dumps(inst.entry))
        entry["id"] = "minimax-h3"
        entry["kind"] = "video"
        entry["served_name"] = "minimax-h3"
        entry["engine_args"]["custom_nodes"] = [
            {"name": "colab_routers", "source": "comfy_assets/custom_nodes/colab_routers"}
        ]
        entry["engine_args"]["workflows"] = [
            {"name": "h3_auto_api.json", "source": "comfy_assets/workflows/h3_auto_api.json"}
        ]
        entry["engine_args"]["smoke"] = {
            "timeout_s": 900,
            "graph": {
                "save": {
                    "class_type": "SaveVideo",
                    "inputs": {
                        "video": ["v", 0],
                        "filename_prefix": "",
                        "format": "mp4",
                        "format.codec": "h264",
                    },
                }
            },
        }
        return InstancePlan(
            index=0,
            port=8001,
            entry_id="minimax-h3",
            served_name="minimax-h3",
            kind="video",
            engine="comfyui",
            vram_share=0.83,
            deployment_id=deployment_id,
            entry=entry,
        )

    def test_b1_install_mirror_syncs_custom_nodes_and_can_reuse_restarts_stale_pid(self) -> None:
        import signal

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = root / "bundle"
            inst = self._make_video_inst()
            ref = inst.entry["engine_args"]["comfyui"]["ref"]
            self._write_bundle(
                bundle,
                node_files={
                    "__init__.py": b"# v1 init\n",
                    "router.py": b"V = 1\n",
                    "obsolete.py": b"OLD = True\n",
                },
            )

            def _fake_run(cmd: list[str], env_extra: dict | None = None) -> None:
                if cmd[:2] == ["uv", "venv"]:
                    py = Path(cmd[-1]) / "bin" / "python"
                    py.parent.mkdir(parents=True, exist_ok=True)
                    py.write_text("#!/bin/sh\n", encoding="utf-8")
                if cmd[:2] == ["git", "init"]:
                    cdir = Path(cmd[2])
                    (cdir / "main.py").write_text("# comfy\n", encoding="utf-8")

            eng = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                bundle_root=bundle,
                which_fn=lambda _n: "/usr/bin/uv",
                cuda_check_fn=lambda _py: (True, "ok"),
                git_head_fn=lambda _d: ref,
            )
            eng.install_for([inst], _fake_run, lambda _m: None)
            cn_target = eng.comfy_dir / "custom_nodes" / "colab_routers"
            self.assertTrue((cn_target / "obsolete.py").is_file())

            # Start records .started_assets.json with pid=9001 & syncs workflow into user/default/workflows/
            captured_cmd: list[str] = []

            def _fake_popen(cmd: list[str], **kw: Any) -> _FakeProc:
                captured_cmd[:] = cmd
                return _FakeProc(pid=9001)

            eng.start(inst, root / "models", root / "agent.log", _fake_popen)
            dirs = eng.io_dirs(inst)
            wf_dst = dirs["user"] / "default" / "workflows" / "h3_auto_api.json"
            self.assertTrue(wf_dst.is_file())
            self.assertTrue((dirs["base"] / ".started_assets.json").is_file())

            # Matching digest -> can_reuse returns True & refreshes updated workflow
            self._write_bundle(
                bundle,
                node_files={
                    "__init__.py": b"# v1 init\n",
                    "router.py": b"V = 1\n",
                    "obsolete.py": b"OLD = True\n",
                },
                workflow_bytes=b'{"updated": true}',
            )
            eng_same = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                bundle_root=bundle,
                urlopen_fn=lambda _u, timeout=3: _FakeResp(
                    200, json.dumps({"system": {"argv": captured_cmd}}).encode()
                ),
            )
            self.assertTrue(eng_same.can_reuse(inst))
            self.assertEqual(wf_dst.read_bytes(), b'{"updated": true}')

            # Upgrade custom_nodes (removes obsolete.py & edits router.py): reuse install mirrors & deletes obsolete.py!
            self._write_bundle(
                bundle,
                node_files={"__init__.py": b"# v2 init\n", "router.py": b"V = 2\n"},
            )
            eng.install_for([inst], _fake_run, lambda _m: None)
            self.assertFalse((cn_target / "obsolete.py").exists())
            self.assertEqual((cn_target / "router.py").read_bytes(), b"V = 2\n")

            # Seed stale .smoke_ok.json from v1
            (dirs["base"] / ".smoke_ok.json").write_text(
                json.dumps({"entry_id": "minimax-h3", "compute_backend": "cuda", "custom_nodes_digest": "old"}),
                encoding="utf-8",
            )

            # Wrong PID cmdline -> refuses to kill & raises RuntimeError (never silently reuses!)
            killed: list[tuple[int, int]] = []
            eng_bad_pid = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                bundle_root=bundle,
                urlopen_fn=lambda _u, timeout=3: _FakeResp(
                    200, json.dumps({"system": {"argv": captured_cmd}}).encode()
                ),
                read_proc_cmdline_fn=lambda _pid: ["python", "unrelated.py"],
                kill_pid_fn=lambda p, s: killed.append((p, s)),
            )
            with self.assertRaisesRegex(RuntimeError, "拒绝误杀与静默复用"):
                eng_bad_pid.can_reuse(inst)
            self.assertEqual(killed, [])

            # Verified PID cmdline -> SIGTERM -> timeout -> SIGKILL -> deletes stale markers -> returns False!
            now = [0.0]
            alive = [True]

            def _fake_sleep(dt: float) -> None:
                now[0] += dt

            def _fake_kill(pid: int, sig: int) -> None:
                killed.append((pid, sig))
                if sig == signal.SIGKILL:
                    alive[0] = False

            def _fake_url(u: Any, timeout: float = 3.0) -> _FakeResp:
                if not alive[0]:
                    raise OSError("connection refused")
                return _FakeResp(200, json.dumps({"system": {"argv": captured_cmd}}).encode())

            eng_restart = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                bundle_root=bundle,
                urlopen_fn=_fake_url,
                read_proc_cmdline_fn=lambda p: captured_cmd if (p == 9001 and alive[0]) else None,
                kill_pid_fn=_fake_kill,
                clock_fn=lambda: now[0],
                sleep_fn=_fake_sleep,
            )
            self.assertFalse(eng_restart.can_reuse(inst))
            self.assertEqual(killed, [(9001, signal.SIGTERM), (9001, signal.SIGKILL)])
            self.assertFalse((dirs["base"] / ".smoke_ok.json").exists())
            self.assertFalse((dirs["base"] / ".started_assets.json").exists())

    def test_b2_video_smoke_mp4_validation_cleanup_digest_invalidation_and_measure(self) -> None:
        from agent.engines.comfy_assets import is_valid_mp4_bytes

        valid_mp4 = b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isomiso2"
        self.assertTrue(is_valid_mp4_bytes(valid_mp4))
        self.assertFalse(is_valid_mp4_bytes(_PNG_SAMPLE))
        self.assertFalse(is_valid_mp4_bytes(b"\x00\x00\x00\x08ftyp"))
        self.assertFalse(is_valid_mp4_bytes(b"\x00\x00\x00\x40ftypisom\x00\x00\x02\x00"))  # truncated

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bundle = root / "bundle"
            inst = self._make_video_inst(deployment_id="dep-vsmk")
            self._write_bundle(bundle, node_files={"__init__.py": b"# v1\n"})
            submitted: dict[str, Any] = {}
            eng_dirs_ref: dict[str, Path] = {}

            def _fake_url(req: Any, timeout: float = 5.0) -> _FakeResp:
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if url.endswith("/prompt"):
                    body = json.loads(req.data.decode("utf-8"))
                    submitted["prompt"] = body["prompt"]
                    submitted["extra_data"] = body.get("extra_data")
                    prefix = body["prompt"]["save"]["inputs"]["filename_prefix"]
                    out_file = eng_dirs_ref["output"] / f"{prefix}_00001_.mp4"
                    out_file.parent.mkdir(parents=True, exist_ok=True)
                    out_file.write_bytes(valid_mp4)
                    return _FakeResp(200, json.dumps({"prompt_id": "vjob-1"}).encode())
                if "/api/jobs/vjob-1" in url:
                    prefix = submitted["prompt"]["save"]["inputs"]["filename_prefix"]
                    return _FakeResp(
                        200,
                        json.dumps(
                            {
                                "id": "vjob-1",
                                "status": "completed",
                                "outputs": {
                                    "save": {
                                        "images": [
                                            {"filename": f"{prefix}_00001_.mp4", "subfolder": "", "type": "output"}
                                        ],
                                        "animated": [True],
                                    }
                                },
                            }
                        ).encode(),
                    )
                if "/view?" in url:
                    return _FakeResp(200, valid_mp4)
                raise AssertionError(f"unexpected URL {url}")

            eng = ComfyEngine(
                models_root=root / "models",
                runtime_root=root / "runtime",
                io_root=root / "io",
                bundle_root=bundle,
                urlopen_fn=_fake_url,
                sleep_fn=lambda _s: None,
            )
            eng_dirs_ref.update(eng.io_dirs(inst))
            eng.smoke(inst, root / "models", lambda _m: None)
            prefix = submitted["prompt"]["save"]["inputs"]["filename_prefix"]
            self.assertTrue(prefix.startswith("agentsmoke_"))
            self.assertEqual(list(eng_dirs_ref["output"].glob("agentsmoke_*")), [])

            # Updating custom_nodes invalidates .smoke_ok.json even when reused=True!
            self._write_bundle(bundle, node_files={"__init__.py": b"# v2 changed\n"})
            submitted.clear()
            eng.smoke(inst, root / "models", lambda _m: None, reused=True)
            self.assertIn("prompt", submitted)

            # Video smoke graph missing SaveVideo fails deterministically!
            bad_inst = self._make_video_inst(deployment_id="dep-bad")
            bad_inst.entry["engine_args"]["smoke"]["graph"]["save"]["class_type"] = "SaveImage"
            with self.assertRaisesRegex(DeterministicFailure, "SaveVideo"):
                eng.smoke(bad_inst, root / "models", lambda _m: None)

            # Video measure() excludes agentsmoke_*.mp4 & consolesmoke_*.mp4 and uses video wording.
            now = [100.0]
            jobs_payload = {
                "jobs": [
                    {"id": "v1", "status": "completed", "outputs": {"save": {"images": [{"filename": "H3_00001_.mp4"}]}}},
                    {"id": "v2", "status": "completed", "outputs": {"save": {"images": [{"filename": "agentsmoke_abcd1234_00001_.mp4"}]}}},
                    {"id": "v3", "status": "completed", "preview_output": {"filename": "consolesmoke_abcd1234_00001_.mp4"}},
                    {"id": "v4", "status": "in_progress"},
                ]
            }
            eng_m = ComfyEngine(
                urlopen_fn=lambda _r, timeout=5: _FakeResp(200, json.dumps(jobs_payload).encode()),
                clock_fn=lambda: now[0],
            )
            m1 = eng_m.measure(inst)
            self.assertEqual(m1["view"]["images_done"], 1)
            self.assertIn("已出视频 1", m1["activity"])
            now[0] += 3601.0
            m2 = eng_m.measure(inst)
            self.assertTrue(m2["failed"])
            self.assertIn("视频任务 v4", m2["error"])


if __name__ == "__main__":
    unittest.main()
