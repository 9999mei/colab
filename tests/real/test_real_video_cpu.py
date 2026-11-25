"""Zero-cost local CPU ComfyUI MiniMax H3 video real end-to-end verification (0 compute units).

Phase A (zero fake nodes — real local CPU ComfyUI `--cpu` loading only repo `colab_routers` & `h3_auto_api.json`):
  1. Bundle sync (`vm.collect_comfy_bundle_files` -> `comfy_assets.sync_custom_nodes` / `sync_workflows`)
  2. `verify_comfyui_identity` (real dir PASS / forged dep FAIL)
  3. Fail-closed auth on HTTP & WebSocket `/video/minimax-h3/*` & `/video/minimax-h3/ws` (401 without/wrong key)
  4. `/object_info/H3AutoRouter` (`sparse_attn`/`fast_decode`), `/object_info/BlockSparseAttention` (`sol-attn`),
     and `/api/userdata/workflows%2Fh3_auto_api.json` (`%2F` preserved verbatim & JSON == `build()`)
  5. Real multipart `/upload/image` -> real `H3AutoRouter` -> `RepeatImageBatch` -> `CreateVideo` -> `SaveVideo`
     via real WebSocket + `/view` `Range: bytes=0-63` (HTTP 206) & full MP4 (`ftyp` + 64x48 `tkhd`)
  6. Management API `POST /api/gateway/test` -> `VideoTestResult(64x48)` + `consolesmoke_*.mp4` deleted
  7. `ComfyEngine.measure()` (`images_done==1`, `已出视频 1`), `ComfyEngine.smoke()` (MP4 `ftyp`, `.smoke_ok.json`
     with `custom_nodes_digest`, `agentsmoke_*` cleaned), and `ComfyEngine.can_reuse()` (matching digest reuse
     -> mutated manifest digest safely terminates real ComfyUI PID via `/proc/<pid>/cmdline` and returns False!)

Phase B (full unified `h3_auto_api.json` lazy branch routing via real `H3Client` + real ComfyUI):
  - Isolated `--base-directory` with real `colab_routers` + test-only `fake_h3_recorder` (keeps REAL `H3AutoRouter`,
    REAL `ComfySwitchNode`, REAL `KSamplerSelect`, REAL `SolidMask`, REAL `CreateVideo`, REAL `SaveVideo`,
    and bridges missing PR #17412 `MiniMaxH3LatentUpscaleWithModel` on the local CPU ComfyUI when its commit lacks it).
  - Verifies via real `clients/h3_client.py:H3Client` through real `GatewayServer`:
    1. Default `t2v` (`fl2va` + `v1.2` 8-step `euler` + `sol-attn` + `sol_vae`, lazily skips `ref2va`/`cn`/`upscale`)
    2. `turbo=False, sparse_attn=False, fast_decode=False` (20-step `res_multistep`, skips `BlockSparseAttention` & `sol_vae`)
    3. `r2v` (uploads real PNG/MP4/WAV -> `ref2va` + `v1.1` 8-step `euler`, skips `MiniMaxH3ImageToVideo`)
    4. `control_video` + `sparse_attn=True` (proves `MiniMaxH3FunControlNetApply` wraps `BlockSparseAttention`!)
    5. `upscale=2.0` (3D latent upscale 1920x1088 + `SolidMask(0.0)` frozen audio + 3-step `ManualSigmas`)
    Every run downloads a real H.264 MP4 verified by `_parse_mp4_dimensions == (64, 48)`.

All temporary artifacts stay strictly under `.pp/tmp/p3-video-cpu/` and are removed in `finally`.
NEVER modifies the local CPU ComfyUI under `.pp/comfy-cpu/` or `~/桌面/h3_colab`, and NEVER touches 8766/8000.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import time
import unittest
import urllib.parse
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent.engines.comfy import ComfyEngine
from agent.engines.comfy_assets import (
    compute_custom_nodes_digest,
    sync_custom_nodes,
    sync_workflows,
    write_started_assets_marker,
)
from agent.plan import InstancePlan
from clients.h3_client import H3Client
from comfy_assets.custom_nodes.colab_routers.nodes_h3 import OUTPUT_INDEX
from comfy_assets.workflows import build_h3_workflow
from manager import vm
from manager.apitest import _parse_mp4_dimensions
from manager.catalog import load_catalog
from manager.colab_lib import CcuSnapshot
from manager.config import Config
from manager.contract import (
    AuthStatus,
    InstanceState,
    MachinePhase,
    PresetDraft,
    PresetMachineDraft,
    VideoTestResult,
)
from manager.deploy_models import verify_comfyui_identity
from manager.server import ManagerServer
from scripts.gate import comfy_cpu
from tests.real import PROJECT_ROOT, build_real_app
from tests.real.test_real_comfy_cpu import (
    _SimpleWsClient,
    _UnixToTcpBridge,
    _free_tcp_port,
    _http_call,
    _make_solid_rgb_png,
    _multipart_png,
)

REAL_VIDEO_TMP = PROJECT_ROOT / ".pp" / "tmp" / "p3-video-cpu"
FAKE_RECORDER_SRC = PROJECT_ROOT / "tests" / "real" / "fake_h3_recorder"


def _http_call_full(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, str], bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=dict(headers or {}))
        resp = conn.getresponse()
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, resp.read()
    finally:
        conn.close()


def _unpack_bundle_extra(bundle_root: Path, extra_files: dict[str, bytes]) -> None:
    for rel, raw in extra_files.items():
        dst = bundle_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)


def _start_comfy_cpu(
    *,
    base_dir: Path,
    models_dir: Path,
    user_dir: Path,
    input_dir: Path,
    output_dir: Path,
    temp_dir: Path,
    log_path: Path,
    env_extra: dict[str, str] | None = None,
) -> tuple[subprocess.Popen[Any], int]:
    for d in (base_dir, base_dir / "custom_nodes", models_dir, user_dir, input_dir, output_dir, temp_dir):
        d.mkdir(parents=True, exist_ok=True)
    port = _free_tcp_port()
    cmd = [
        str(comfy_cpu.python()),
        str(comfy_cpu.comfy_dir() / "main.py"),
        "--cpu",
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--base-directory",
        str(base_dir),
        "--models-directory",
        str(models_dir),
        "--user-directory",
        str(user_dir),
        "--input-directory",
        str(input_dir),
        "--output-directory",
        str(output_dir),
        "--temp-directory",
        str(temp_dir),
        "--disable-auto-launch",
    ]
    env = dict(os.environ, **(env_extra or {}))
    log_fp = log_path.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(comfy_cpu.comfy_dir()),
            env=env,
            stdout=log_fp,
            stderr=log_fp,
            start_new_session=True,
        )
    finally:
        log_fp.close()

    t0 = time.monotonic()
    while time.monotonic() - t0 < 90.0:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"ComfyUI --cpu exited early (rc={proc.returncode}):\n{tail}")
        try:
            st, _ = _http_call(port, "GET", "/system_stats", timeout=2.0)
            if st == 200:
                return proc, port
        except OSError:
            pass
        time.sleep(0.5)
    raise RuntimeError(f"ComfyUI --cpu did not become ready within 90s (log={log_path})")


def _stop_proc(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=8.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def _boot_isolated_gateway_app(
    work_dir: Path,
    *,
    dep_id: str,
    entry_id: str,
    sock_path: Path,
    output_dir: Path,
):
    base_cfg = Config.from_env(project_root=PROJECT_ROOT)
    cfg = Config(
        project_root=PROJECT_ROOT,
        catalog_path=PROJECT_ROOT / "models.json",
        config_dir=work_dir / "cfg" / "colab-manager",
        cache_dir=work_dir / "cache" / "colab-manager",
        colab_bin=base_cfg.colab_bin,
        ssh_bin=base_cfg.ssh_bin,
        lsof_bin=base_cfg.lsof_bin,
        manager_port=0,
        gateway_port=0,
    )
    app, mgr_srv = build_real_app(cfg, gateway_host="127.0.0.1", spawn_workers=False)
    app.gateway.start()
    app.accounts._store.update(
        lambda d: d.setdefault("accounts", {}).__setitem__(
            "video-cpu@example.test", {"threshold": 0.0, "action": "remind"}
        )
    )
    app.accounts.record_facts(
        "video-cpu@example.test",
        auth=AuthStatus.ok,
        ccu=CcuSnapshot(
            balance=100.0,
            rate_hourly=0.0,
            assignments_count=0,
            eligible_gpus=frozenset({"G4"}),
            ineligible_gpus=frozenset(),
        ),
        assignments=[],
    )
    pid = app.presets.create(
        PresetDraft(
            name="CPU视频本地实测",
            idle_minutes=30,
            machines=[
                PresetMachineDraft(
                    account="video-cpu@example.test", gpu="G4", models=[entry_id]
                )
            ],
        )
    )
    mid = app.deploy.start_preset(pid)[0]
    with app.deploy._lock:
        rec = app.deploy._machines[mid]
        rec.deployment_id = dep_id
        rec.phase = MachinePhase.running
        rec.instances[0].state = InstanceState.ready
        rec.instances[0].forward_ready = True
        rec.instances[0].sock_path = str(sock_path)
        app.deploy._persist_locked()
        app.deploy._republish_routes()

    def _local_cleanup(_mid: str, _sn: str, prefix: str) -> None:
        assert prefix.startswith("consolesmoke_")
        for child in output_dir.iterdir():
            if child.is_file() and child.name.startswith(prefix):
                child.unlink()

    app.deploy.cleanup_smoke_outputs = _local_cleanup  # type: ignore[method-assign]
    mgr_srv.start()
    return app, mgr_srv


def _generate_phase_b_media(media_dir: Path) -> dict[str, Path]:
    """Generate real tiny PNG, AV MP4 (24fps + stereo AAC), and WAV using the local CPU ComfyUI venv."""
    media_dir.mkdir(parents=True, exist_ok=True)
    script = r"""
import math, struct, sys, wave
from pathlib import Path
import av
import numpy as np
from PIL import Image

out = Path(sys.argv[1])
Image.new("RGB", (128, 192), (180, 60, 40)).save(out / "portrait.png")

# 3-second 24fps MP4 with both H.264 video and AAC audio streams
mp4_path = out / "clay.mp4"
with av.open(str(mp4_path), mode="w") as c:
    vstream = c.add_stream("h264", rate=24)
    vstream.width = 160
    vstream.height = 96
    vstream.pix_fmt = "yuv420p"
    astream = c.add_stream("aac", rate=44100)
    astream.layout = "stereo"
    for i in range(72):
        arr = np.full((96, 160, 3), (i * 3) % 255, dtype=np.uint8)
        frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
        for pkt in vstream.encode(frame):
            c.mux(pkt)
    for pkt in vstream.encode():
        c.mux(pkt)
    # 3s of 440Hz stereo audio
    samples = np.zeros((2, 44100 * 3), dtype=np.float32)
    t = np.arange(44100 * 3, dtype=np.float32) / 44100.0
    tone = (0.2 * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
    samples[0] = tone
    samples[1] = tone
    for off in range(0, samples.shape[1], 1024):
        chunk = samples[:, off : off + 1024]
        af = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="stereo")
        af.sample_rate = 44100
        for pkt in astream.encode(af):
            c.mux(pkt)
    for pkt in astream.encode():
        c.mux(pkt)

# 2-second 48kHz stereo WAV
wav_path = out / "voice.wav"
with wave.open(str(wav_path), "wb") as wf:
    wf.setnchannels(2)
    wf.setsampwidth(2)
    wf.setframerate(48000)
    pcm = bytearray()
    for i in range(48000 * 2):
        val = int(4000 * math.sin(2.0 * math.pi * 220.0 * i / 48000.0))
        pcm.extend(struct.pack("<hh", val, val))
    wf.writeframes(bytes(pcm))
"""
    proc = subprocess.run(
        [str(comfy_cpu.python()), "-c", script, str(media_dir)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"failed to generate test media:\n{proc.stdout}\n{proc.stderr}")
    return {
        "portrait": media_dir / "portrait.png",
        "clay": media_dir / "clay.mp4",
        "voice": media_dir / "voice.wav",
    }


def _read_fake_calls(log_path: Path) -> list[dict[str, Any]]:
    if not log_path.is_file():
        return []
    return [
        json.loads(line)
        for line in log_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _calls_by_node(calls: list[dict[str, Any]], node_name: str) -> list[dict[str, Any]]:
    return [c["inputs"] for c in calls if c["node"] == node_name]


class TestRealVideoCpu(unittest.TestCase):
    """Zero-cost local CPU real ComfyUI + Gateway + H3Client end-to-end verification."""

    @classmethod
    def setUpClass(cls) -> None:
        missing = comfy_cpu.missing()
        if missing is not None:
            raise unittest.SkipTest(missing)
        if REAL_VIDEO_TMP.exists():
            shutil.rmtree(REAL_VIDEO_TMP)
        REAL_VIDEO_TMP.mkdir(parents=True, exist_ok=True)
        cls.catalog = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT)
        cls.h3_entry = cls.catalog.models["minimax-h3"].to_plan_entry()

    @classmethod
    def tearDownClass(cls) -> None:
        if REAL_VIDEO_TMP.exists():
            shutil.rmtree(REAL_VIDEO_TMP, ignore_errors=True)

    def test_phase_a_real_comfy_zero_fake_nodes_gateway_and_engine(self) -> None:
        work = REAL_VIDEO_TMP / "phase_a"
        dep_id = "dep-video-a"
        entry_id = "minimax-h3"
        served_name = "minimax-h3"
        base_dir = work / "base_a"
        models_dir = work / "models"
        io_root = work / "io"
        bundle_root = work / "bundle"

        inst = InstancePlan(
            index=0,
            port=0,
            entry_id=entry_id,
            served_name=served_name,
            kind="video",
            engine="comfyui",
            vram_share=0.83,
            deployment_id=dep_id,
            entry=self.h3_entry,
        )

        # 1. Pack & mirror-sync real colab_routers + h3_auto_api.json via production helpers!
        extra_files = vm.collect_comfy_bundle_files(
            PROJECT_ROOT,
            {"instances": [{"entry_id": entry_id, "engine": "comfyui", "entry": self.h3_entry}]},
        )
        _unpack_bundle_extra(bundle_root, extra_files)
        sync_custom_nodes([inst], bundle_root, base_dir, lambda _m: None)

        io_base = io_root / dep_id / entry_id
        user_dir = io_base / "user"
        input_dir = io_base / "input"
        output_dir = io_base / "output"
        temp_dir = io_base / "temp"
        sync_workflows(inst, bundle_root, user_dir, lambda _m: None)

        comfy_proc: subprocess.Popen[Any] | None = None
        bridge: _UnixToTcpBridge | None = None
        mgr_srv: ManagerServer | None = None
        app = None
        try:
            comfy_proc, comfy_port = _start_comfy_cpu(
                base_dir=base_dir,
                models_dir=models_dir,
                user_dir=user_dir,
                input_dir=input_dir,
                output_dir=output_dir,
                temp_dir=temp_dir,
                log_path=work / "comfy_a.log",
            )
            sock_path = work / "comfy_a.sock"
            bridge = _UnixToTcpBridge(sock_path, comfy_port)

            # 2. Identity check
            with patch.object(
                vm, "comfy_user_dir", side_effect=lambda d, e: str(io_root / d / e / "user")
            ):
                self.assertTrue(verify_comfyui_identity(sock_path, dep_id, entry_id))
                self.assertFalse(verify_comfyui_identity(sock_path, "dep-forged", entry_id))

            app, mgr_srv = _boot_isolated_gateway_app(
                work / "mgr",
                dep_id=dep_id,
                entry_id=entry_id,
                sock_path=sock_path,
                output_dir=output_dir,
            )
            gw_port = app.gateway.bound_port
            mgr_port = mgr_srv.bound_port
            api_key = app.key_store.current_key()
            auth_h = {"Authorization": f"Bearer {api_key}"}

            # 3. Fail-closed HTTP + WebSocket auth (Decision #12)
            st_no, _ = _http_call(gw_port, "GET", f"/video/{served_name}/system_stats")
            self.assertEqual(st_no, 401)
            st_bad, _ = _http_call(
                gw_port, "GET", f"/video/{served_name}/system_stats", headers={"x-api-key": "wrong"}
            )
            self.assertEqual(st_bad, 401)
            ws_no = _SimpleWsClient("127.0.0.1", gw_port, f"/video/{served_name}/ws?clientId=c0", {})
            try:
                self.assertEqual(ws_no.status_code, 401)
            finally:
                ws_no.close()

            # 4. Real custom_node registration + BlockSparseAttention + %2F workflow passthrough
            st_r, raw_r = _http_call(
                gw_port, "GET", f"/video/{served_name}/object_info/H3AutoRouter", headers=auth_h
            )
            self.assertEqual(st_r, 200, raw_r[:300])
            r_req = json.loads(raw_r)["H3AutoRouter"]["input"]["required"]
            self.assertIn("sparse_attn", r_req)
            self.assertIn("fast_decode", r_req)

            st_sa, raw_sa = _http_call(
                gw_port, "GET", f"/video/{served_name}/object_info/BlockSparseAttention", headers=auth_h
            )
            self.assertEqual(st_sa, 200, raw_sa[:300])
            self.assertIn("sol-attn", raw_sa.decode("utf-8", errors="replace"))

            st_wf, raw_wf = _http_call(
                gw_port,
                "GET",
                f"/video/{served_name}/api/userdata/workflows%2Fh3_auto_api.json",
                headers=auth_h,
            )
            self.assertEqual(st_wf, 200, raw_wf[:300])
            self.assertEqual(json.loads(raw_wf), build_h3_workflow.build())

            # 5. Real WS + multipart upload + real H3AutoRouter -> RepeatImageBatch -> CreateVideo -> SaveVideo
            client_id = f"vid-cpu-{uuid.uuid4().hex[:8]}"
            ws = _SimpleWsClient(
                "127.0.0.1",
                gw_port,
                f"/video/{served_name}/ws?clientId={client_id}",
                auth_h,
            )
            try:
                self.assertEqual(ws.status_code, 101)
                op0, first_raw = ws.recv_frame(timeout=10.0)
                self.assertEqual(op0, 0x1)
                self.assertEqual(json.loads(first_raw)["type"], "status")

                src_png = _make_solid_rgb_png(64, 48, (20, 120, 220))
                mp_body, mp_ct = _multipart_png("image", "keyframe.png", src_png)
                st_up, raw_up = _http_call(
                    gw_port,
                    "POST",
                    f"/video/{served_name}/upload/image",
                    headers={"x-api-key": api_key, "Content-Type": mp_ct},
                    body=mp_body,
                )
                self.assertEqual(st_up, 200, raw_up[:300])
                up_name = json.loads(raw_up)["name"]

                graph = {
                    "router": {
                        "class_type": "H3AutoRouter",
                        "inputs": {
                            "prompt": "real cpu video e2e",
                            "mode": "i2v",
                            "images": up_name,
                            "ref_videos": "",
                            "ref_audios": "",
                            "control_video": "",
                            "control_type": "depth",
                            "control_strength": 1.0,
                            "seconds": 0.0,
                            "aspect_ratio": "auto",
                            "ref_image_size": "match",
                            "megapixels": 1.04,
                            "upscale": 1.0,
                            "turbo": True,
                            "sparse_attn": True,
                            "fast_decode": True,
                            "steps": 0,
                            "shift": 0.0,
                            "seed": 42,
                        },
                    },
                    "repeat": {
                        "class_type": "RepeatImageBatch",
                        "inputs": {
                            "image": ["router", OUTPUT_INDEX["first_frame"]],
                            "amount": 4,
                        },
                    },
                    "video": {
                        "class_type": "CreateVideo",
                        "inputs": {"images": ["repeat", 0], "fps": 8.0},
                    },
                    "save": {
                        "class_type": "SaveVideo",
                        "inputs": {
                            "video": ["video", 0],
                            "filename_prefix": "realuser_",
                            "format": "mp4",
                            "format.codec": "h264",
                        },
                    },
                }
                st_pr, raw_pr = _http_call(
                    gw_port,
                    "POST",
                    f"/video/{served_name}/prompt",
                    headers={**auth_h, "Content-Type": "application/json"},
                    body=json.dumps({"prompt": graph, "client_id": client_id}).encode("utf-8"),
                )
                self.assertEqual(st_pr, 200, raw_pr[:300])
                prompt_id = json.loads(raw_pr)["prompt_id"]

                route_info: dict[str, Any] | None = None
                saved_ref: dict[str, Any] | None = None
                seen_types: list[str] = []
                deadline = time.monotonic() + 30.0
                while time.monotonic() < deadline and (route_info is None or saved_ref is None):
                    op, frame = ws.recv_frame(timeout=15.0)
                    if op != 0x1:
                        continue
                    ev = json.loads(frame.decode("utf-8"))
                    etype = str(ev.get("type") or "")
                    seen_types.append(etype)
                    if etype == "executed" and ev.get("data", {}).get("prompt_id") == prompt_id:
                        out = ev["data"].get("output") or {}
                        if "h3_route" in out:
                            route_info = out["h3_route"][0]
                        if out.get("images"):
                            saved_ref = out["images"][0]
                self.assertIsNotNone(route_info, f"missing h3_route WS output; seen={seen_types}")
                self.assertIsNotNone(saved_ref, f"missing SaveVideo WS output; seen={seen_types}")
                assert route_info is not None and saved_ref is not None
                self.assertEqual(route_info["mode"], "i2v")
                self.assertEqual((route_info["steps"], route_info["shift"], route_info["sampler"]), (8, 12.0, "euler"))
                self.assertTrue(route_info["sparse_attn"] and route_info["fast_decode"])
                self.assertTrue(saved_ref["filename"].endswith(".mp4"))

                qs = urllib.parse.urlencode(
                    {
                        "filename": saved_ref["filename"],
                        "subfolder": saved_ref.get("subfolder", ""),
                        "type": saved_ref.get("type", "output"),
                    }
                )
                # Verify Range 206 + full MP4 download through gateway
                st_r206, _hdrs, chunk64 = _http_call_full(
                    gw_port,
                    "GET",
                    f"/video/{served_name}/view?{qs}",
                    headers={**auth_h, "Range": "bytes=0-63"},
                )
                self.assertEqual(st_r206, 206)
                self.assertEqual(len(chunk64), 64)
                self.assertEqual(chunk64[4:8], b"ftyp")

                st_vw, mp4_bytes = _http_call(
                    gw_port, "GET", f"/video/{served_name}/view?{qs}", headers=auth_h
                )
                self.assertEqual(st_vw, 200)
                self.assertEqual(_parse_mp4_dimensions(mp4_bytes), (64, 48))
            finally:
                ws.close()

            # 6. Management API POST /api/gateway/test -> VideoTestResult + consolesmoke_ cleanup
            st_gt, raw_gt = _http_call(
                mgr_port,
                "POST",
                "/api/gateway/test",
                headers={
                    "Host": f"127.0.0.1:{mgr_port}",
                    "Origin": f"http://127.0.0.1:{mgr_port}",
                    "Content-Type": "application/json",
                },
                body=json.dumps({"served_name": served_name}).encode("utf-8"),
                timeout=30.0,
            )
            self.assertEqual(st_gt, 200, raw_gt[:400])
            vres = VideoTestResult.model_validate_json(raw_gt)
            self.assertEqual((vres.kind, vres.width, vres.height), ("video", 64, 48))
            self.assertGreater(vres.bytes_size, 0)
            self.assertEqual(list(output_dir.glob("consolesmoke_*")), [])
            self.assertTrue(list(output_dir.glob("realuser_*.mp4")))

            # 7. ComfyEngine.measure(), smoke() (SaveVideo MP4), and B-1 can_reuse() live PID restart
            live_entry = json.loads(json.dumps(self.h3_entry))
            live_entry["engine_args"]["smoke"] = {
                "timeout_s": 60,
                "graph": {
                    "1": {
                        "class_type": "EmptyImage",
                        "inputs": {"width": 64, "height": 48, "batch_size": 4, "color": 3368601},
                    },
                    "2": {"class_type": "CreateVideo", "inputs": {"images": ["1", 0], "fps": 8.0}},
                    "3": {
                        "class_type": "SaveVideo",
                        "inputs": {
                            "video": ["2", 0],
                            "filename_prefix": "",
                            "format": "mp4",
                            "format.codec": "h264",
                        },
                    },
                },
            }
            live_inst = InstancePlan(
                index=0,
                port=comfy_port,
                entry_id=entry_id,
                served_name=served_name,
                kind="video",
                engine="comfyui",
                vram_share=0.83,
                deployment_id=dep_id,
                entry=live_entry,
            )
            eng = ComfyEngine(models_root=models_dir, io_root=io_root, bundle_root=bundle_root)
            metrics = eng.measure(live_inst)
            self.assertFalse(metrics["busy"])
            self.assertEqual(metrics["view"]["images_done"], 1)
            self.assertIn("已出视频 1", metrics["activity"])

            eng.smoke(live_inst, models_dir, lambda _m: None)
            self.assertEqual(list(output_dir.glob("agentsmoke_*")), [])
            expected_digest = compute_custom_nodes_digest(live_entry, bundle_root)
            smoke_doc = json.loads((io_base / ".smoke_ok.json").read_text(encoding="utf-8"))
            self.assertEqual(smoke_doc["custom_nodes_digest"], expected_digest)

            # Seed .started_assets.json with real comfy_proc.pid -> matching digest reuses (True)
            write_started_assets_marker(
                io_base,
                pid=comfy_proc.pid,
                entry_id=entry_id,
                user_dir=user_dir,
                custom_nodes_digest=expected_digest,
            )
            self.assertTrue(eng.can_reuse(live_inst))

            # The VM agent identifies the ComfyUI process it started by /proc/<pid>/cmdline (Linux); on a
            # system without /proc this one step is reported as not run, and the rest of the test runs.
            with self.subTest(step="agent stops a stale ComfyUI it started (needs /proc)"):
                if not Path("/proc").is_dir():
                    self.skipTest(
                        "未运行：本步骤验证 VM 代理按 /proc/<pid>/cmdline 识别并停止它启动的 ComfyUI，本系统没有 /proc"
                    )
                # Mutate colab_routers in bundle + manifest -> B-1 verifies real /proc/<pid>/cmdline,
                # terminates real ComfyUI process, clears .smoke_ok.json, and returns False!
                router_file = bundle_root / "comfy_assets" / "custom_nodes" / "colab_routers" / "h3.py"
                new_bytes = router_file.read_bytes() + b"\n# b1-digest-change\n"
                router_file.write_bytes(new_bytes)
                mpath = bundle_root / "comfy_assets" / ".manifest.json"
                mdoc = json.loads(mpath.read_text(encoding="utf-8"))
                mdoc["custom_nodes"]["colab_routers"]["h3.py"] = hashlib.sha256(new_bytes).hexdigest()
                mpath.write_text(json.dumps(mdoc, indent=2, sort_keys=True), encoding="utf-8")

                self.assertFalse(eng.can_reuse(live_inst))
                # Reap child cleanly: terminate_verified_comfy_process returns as soon as
                # port closes and /proc/<pid>/cmdline clears (exit_mm), a few ms before exit_notify.
                rc = comfy_proc.wait(timeout=5.0)
                self.assertIn(rc, (-signal.SIGTERM, -signal.SIGKILL))
                self.assertFalse((io_base / ".smoke_ok.json").exists())
                self.assertFalse((io_base / ".started_assets.json").exists())
        finally:
            if mgr_srv is not None:
                mgr_srv.stop()
            if app is not None:
                app.gateway.stop()
            if bridge is not None:
                bridge.close()
            _stop_proc(comfy_proc)

    def test_phase_b_full_unified_workflow_lazy_branches_via_real_h3_client(self) -> None:
        work = REAL_VIDEO_TMP / "phase_b"
        dep_id = "dep-video-b"
        entry_id = "minimax-h3"
        served_name = "minimax-h3"
        base_dir = work / "base_b"
        models_dir = work / "models_b"
        io_root = work / "io"
        bundle_root = work / "bundle"
        fake_log = work / "fake_exec.jsonl"
        out_dl = work / "downloads"

        inst = InstancePlan(
            index=0,
            port=0,
            entry_id=entry_id,
            served_name=served_name,
            kind="video",
            engine="comfyui",
            vram_share=0.83,
            deployment_id=dep_id,
            entry=self.h3_entry,
        )

        # Install real colab_routers + test-only fake_h3_recorder into isolated base_b/custom_nodes/
        extra_files = vm.collect_comfy_bundle_files(
            PROJECT_ROOT,
            {"instances": [{"entry_id": entry_id, "engine": "comfyui", "entry": self.h3_entry}]},
        )
        _unpack_bundle_extra(bundle_root, extra_files)
        sync_custom_nodes([inst], bundle_root, base_dir, lambda _m: None)
        shutil.copytree(FAKE_RECORDER_SRC, base_dir / "custom_nodes" / "fake_h3_recorder")

        # Seed 0-byte dummy filenames matching all 11 declared weights so ComfyUI Combo validation passes
        for fitem in self.h3_entry["engine_args"]["files"]:
            dummy = models_dir / fitem["target"]
            dummy.parent.mkdir(parents=True, exist_ok=True)
            dummy.write_bytes(b"")

        io_base = io_root / dep_id / entry_id
        user_dir = io_base / "user"
        input_dir = io_base / "input"
        output_dir = io_base / "output"
        temp_dir = io_base / "temp"
        sync_workflows(inst, bundle_root, user_dir, lambda _m: None)

        media = _generate_phase_b_media(work / "media")

        comfy_proc: subprocess.Popen[Any] | None = None
        bridge: _UnixToTcpBridge | None = None
        mgr_srv: ManagerServer | None = None
        app = None
        try:
            comfy_proc, comfy_port = _start_comfy_cpu(
                base_dir=base_dir,
                models_dir=models_dir,
                user_dir=user_dir,
                input_dir=input_dir,
                output_dir=output_dir,
                temp_dir=temp_dir,
                log_path=work / "comfy_b.log",
                env_extra={"H3_FAKE_LOG": str(fake_log)},
            )
            sock_path = work / "comfy_b.sock"
            bridge = _UnixToTcpBridge(sock_path, comfy_port)
            app, mgr_srv = _boot_isolated_gateway_app(
                work / "mgr",
                dep_id=dep_id,
                entry_id=entry_id,
                sock_path=sock_path,
                output_dir=output_dir,
            )
            gw_port = app.gateway.bound_port
            api_key = app.key_store.current_key()
            base_url = f"http://127.0.0.1:{gw_port}/video/{served_name}"
            client = H3Client(base_url, api_key=api_key)

            def _run_branch(case_name: str, **gen_kw: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
                # Drop ComfyUI cache so every branch's actual lazy-evaluated loaders appear in fake_exec.jsonl
                st_f, _ = _http_call(
                    gw_port,
                    "POST",
                    f"/video/{served_name}/free",
                    headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                    body=b'{"free_memory": true, "unload_models": true}',
                )
                self.assertEqual(st_f, 200)
                fake_log.write_text("", encoding="utf-8")
                case_out = out_dl / case_name
                res = client.generate(out_dir=case_out, verbose=False, **gen_kw)
                self.assertTrue(res["files"], f"{case_name} produced no downloaded files")
                mp4_file = Path(res["files"][0])
                self.assertTrue(mp4_file.is_file() and mp4_file.suffix == ".mp4")
                self.assertEqual(_parse_mp4_dimensions(mp4_file.read_bytes()), (64, 48))
                return res, _read_fake_calls(fake_log)

            # 1. Default t2v: FL2VA + v1.2 LoRA + 8 steps euler + sol-attn + Sol-H3-VAE; skips ref2va/cn/upscale
            r1, c1 = _run_branch("t2v_default", prompt="a cat surfing", seed=101)
            self.assertEqual(r1["route"]["mode"], "t2v")
            self.assertEqual([x["unet_name"] for x in _calls_by_node(c1, "UNETLoader")], ["minimax_h3_fl2va_pruned_int8_convrot.safetensors"])
            self.assertEqual([x["lora_name"] for x in _calls_by_node(c1, "LoraLoaderModelOnly")], ["minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors"])
            self.assertEqual(_calls_by_node(c1, "BasicScheduler")[0]["steps"], 8)
            self.assertEqual(_calls_by_node(c1, "MiniMaxH3SigmaShift")[0]["shift_video"], 12.0)
            self.assertEqual(_calls_by_node(c1, "SamplerCustomAdvanced")[0]["sampler"], "sample_euler")
            self.assertEqual(len(_calls_by_node(c1, "BlockSparseAttention")), 1)
            self.assertEqual(_calls_by_node(c1, "VAEDecode")[0]["vae"], "VAE(minimax_h3_sol_vae_int8_convrot.safetensors)")
            self.assertEqual(_calls_by_node(c1, "MiniMaxH3ImageToVideo")[0]["vae"], "VAE(minimax_h3_video_vae_int8_convrot.safetensors)")
            for skipped in (
                "MiniMaxH3ReferenceToVideo",
                "LoadDA3Model",
                "ModelPatchLoader",
                "MiniMaxH3FunControlNetApply",
                "LatentUpscaleModelLoader",
                "MiniMaxH3LatentUpscaleWithModel",
            ):
                self.assertEqual(_calls_by_node(c1, skipped), [], f"{skipped} should be lazily skipped")

            # 2. All speedups OFF: skips BlockSparseAttention & sol_vae; 20 steps res_multistep
            r2, c2 = _run_branch(
                "t2v_full", prompt="a calm lake", turbo=False, sparse_attn=False, fast_decode=False, seed=102
            )
            self.assertEqual(r2["route"]["sampler"], "res_multistep")
            self.assertEqual(_calls_by_node(c2, "BlockSparseAttention"), [])
            self.assertEqual(_calls_by_node(c2, "BasicScheduler")[0]["steps"], 20)
            self.assertEqual(_calls_by_node(c2, "LoraLoaderModelOnly")[0]["strength_model"], 0.0)
            self.assertEqual(_calls_by_node(c2, "SamplerCustomAdvanced")[0]["sampler"], "sample_res_multistep")
            self.assertEqual(_calls_by_node(c2, "VAEDecode")[0]["vae"], "VAE(minimax_h3_video_vae_int8_convrot.safetensors)")
            self.assertNotIn(
                "minimax_h3_sol_vae_int8_convrot.safetensors",
                [x["vae_name"] for x in _calls_by_node(c2, "VAELoader")],
            )

            # 3. r2v with real uploaded image + AV mp4 + wav -> Ref2VA + v1.1 LoRA 8 steps euler
            r3, c3 = _run_branch(
                "r2v_refs",
                prompt="<Picture 1> sings on stage",
                images=[media["portrait"]],
                ref_videos=[media["clay"]],
                ref_audios=[media["voice"]],
                seed=103,
            )
            self.assertEqual(r3["route"]["branch"], "ref2va")
            self.assertEqual([x["unet_name"] for x in _calls_by_node(c3, "UNETLoader")], ["minimax_h3_ref2va_pruned_int8_convrot.safetensors"])
            self.assertEqual([x["lora_name"] for x in _calls_by_node(c3, "LoraLoaderModelOnly")], ["minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors"])
            self.assertEqual(_calls_by_node(c3, "MiniMaxH3ImageToVideo"), [])
            self.assertEqual(_calls_by_node(c3, "BasicScheduler")[0]["steps"], 8)
            self.assertEqual(_calls_by_node(c3, "SamplerCustomAdvanced")[0]["sampler"], "sample_euler")

            # 4. control_video + sparse_attn=True -> proves MiniMaxH3FunControlNetApply wraps BlockSparseAttention!
            _r4, c4 = _run_branch(
                "ctrl_depth_sparse",
                prompt="clay warrior walking",
                control_video=media["clay"],
                control_type="depth",
                sparse_attn=True,
                seed=104,
            )
            cn_calls = _calls_by_node(c4, "MiniMaxH3FunControlNetApply")
            self.assertEqual(len(cn_calls), 1)
            self.assertTrue(
                str(cn_calls[0]["model"]).startswith("SPARSE(sol-attn,tau=1.3)<-SHIFT("),
                f"ControlNet must wrap BlockSparseAttention, got model={cn_calls[0]['model']!r}",
            )
            self.assertEqual(len(_calls_by_node(c4, "DA3Inference")), 1)

            # 5. upscale=2.0 -> 3D latent upscale 1920x1088 + SolidMask(0.0) frozen pass-1 audio + 3-step ManualSigmas
            r5, c5 = _run_branch("upscale_2x", prompt="sunset ocean", upscale=2.0, seed=105)
            self.assertEqual(r5["route"]["upscale"], {"width": 1920, "height": 1088})
            up_calls = _calls_by_node(c5, "MiniMaxH3LatentUpscaleWithModel")
            self.assertEqual(len(up_calls), 1)
            self.assertEqual((up_calls[0]["width"], up_calls[0]["height"]), (1920, 1088))
            self.assertEqual(_calls_by_node(c5, "ManualSigmas")[0]["sigmas"], "0.9035, 0.6316, 0.3158, 0.0000")
            dec_samples = str(_calls_by_node(c5, "VAEDecode")[0]["samples"])
            self.assertIn("UP(1920x1088)<-", dec_samples)
            self.assertIn("MASKED(AUDIO_OF(UP(1920x1088)<-", dec_samples)
            self.assertIn(",mask=0.0)", dec_samples)
        finally:
            if mgr_srv is not None:
                mgr_srv.stop()
            if app is not None:
                app.gateway.stop()
            if bridge is not None:
                bridge.close()
            _stop_proc(comfy_proc)


if __name__ == "__main__":
    unittest.main()
