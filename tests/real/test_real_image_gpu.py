"""Phase 2 G4 real GPU E2E verification (gated on ALLOW_REAL_P2_GPU=1, budget <=13 units).

Env vars:
  ALLOW_REAL_P2_GPU=1  Required guard against accidental compute-unit billing.
  P2_FAST_FAIL_503=1   Cancel immediately and exit 3 if attempt #1 returns HTTP 503 out-of-stock.
  P2_MAX_UNITS=13.0    Hard safety budget ceiling (default 13.0 units).
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import sys
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

from manager import colab_lib, netinfo, vm
from manager.config import Config
from manager.contract import (
    ImageTestResult,
    MachinePhase,
    PresetDraft,
    PresetMachineDraft,
    StateView,
)
from tests.real import (
    PROJECT_ROOT,
    build_real_app,
    cleanup_all_assignments,
    format_ccu,
    safe_account_label,
    seed_keyring_account,
)
from tests.real.test_real_comfy_cpu import (
    _SimpleWsClient,
    _decode_first_png_pixel,
    _make_solid_rgb_png,
    _multipart_png,
)

P2_GPU_TMP = PROJECT_ROOT / ".pp" / "tmp" / "p2-gpu-real"


class GpuOutOfStockError(RuntimeError):
    """Raised when P2_FAST_FAIL_503=1 and attempt #1 hits Colab HTTP 503."""


def _http_req(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> tuple[int, bytes]:
    hdrs = dict(headers or {})
    raw: bytes | None
    if isinstance(body, dict):
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    else:
        raw = body
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _probe_vm_hardware(app: Any, mid: str) -> dict[str, str]:
    rec = app.deploy.get_record(mid)
    if not rec.endpoint:
        return {}
    tgt = app.deploy.ssh_target_for(rec)
    if not app.ssh.check(tgt):
        return {}
    info: dict[str, str] = {}
    try:
        info["nvidia_smi_csv"] = app.ssh.run(
            tgt,
            "nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader",
            timeout=15.0,
        ).strip()
        info["nvidia_smi_head"] = app.ssh.run(tgt, "nvidia-smi | head -n 4", timeout=15.0).strip()
        info["content_disk_gib"] = app.ssh.run(
            tgt,
            'python3 -c \'import shutil; u=shutil.disk_usage("/content"); print(f"total={u.total/1024**3:.2f}GiB used={u.used/1024**3:.2f}GiB free={u.free/1024**3:.2f}GiB")\'',
            timeout=15.0,
        ).strip()
    except Exception as exc:  # noqa: BLE001
        info["probe_error"] = str(exc)
    return info


def _build_6ref_2k_plus_4k_graph(ref_names: list[str]) -> dict[str, Any]:
    """Build a real multi-reference (6 images) 2K Qwen-Image 2.1 + SeedVR2 4K upscale graph."""
    assert len(ref_names) == 6
    graph: dict[str, Any] = {
        "unet": {
            "class_type": "UNETLoader",
            "inputs": {
                "unet_name": "qwen-image-2.1-UC-BF16.safetensors",
                "weight_dtype": "default",
            },
        },
        "clip": {
            "class_type": "CLIPLoader",
            "inputs": {
                "clip_name": "qwen3vl_8b_bf16.safetensors",
                "type": "qwen_image",
                "device": "default",
            },
        },
        "vae": {
            "class_type": "VAELoader",
            "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"},
        },
    }
    encode_inputs: dict[str, Any] = {
        "clip": ["clip", 0],
        "prompt": "A vibrant geometric mosaic inspired by the six colorful reference panels, clean studio lighting.",
        "negative_prompt": "",
        "vae": ["vae", 0],
        "resolution": 0,
    }
    for idx, fname in enumerate(ref_names, start=1):
        nid = f"ref{idx}"
        graph[nid] = {"class_type": "LoadImage", "inputs": {"image": fname}}
        encode_inputs[f"image{idx}"] = [nid, 0]

    graph.update(
        {
            "encode": {"class_type": "TextEncodeQwenImage21", "inputs": encode_inputs},
            "latent": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": 2048, "height": 1152, "batch_size": 1},
            },
            "sample": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["unet", 0],
                    "positive": ["encode", 0],
                    "negative": ["encode", 1],
                    "latent_image": ["latent", 0],
                    "seed": 42,
                    "steps": 4,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "decode": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["sample", 0], "vae": ["vae", 0]},
            },
            "up_vae": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "seedvr2_ema_vae_fp16.safetensors"},
            },
            "up_unet": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "seedvr2_3b_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
            },
            "up_resize": {
                "class_type": "ResizeImageMaskNode",
                "inputs": {
                    "input": ["decode", 0],
                    "resize_type": "scale longer dimension",
                    "resize_type.longer_size": 3840,
                    "scale_method": "lanczos",
                },
            },
            "up_pre": {
                "class_type": "SeedVR2Preprocess",
                "inputs": {"resized_images": ["up_resize", 0]},
            },
            "up_enc": {
                "class_type": "VAEEncodeTiled",
                "inputs": {
                    "pixels": ["up_pre", 0],
                    "vae": ["up_vae", 0],
                    "tile_size": 512,
                    "overlap": 128,
                    "temporal_size": 4096,
                    "temporal_overlap": 8,
                },
            },
            "up_cond": {
                "class_type": "SeedVR2Conditioning",
                "inputs": {"model": ["up_unet", 0], "vae_conditioning": ["up_enc", 0]},
            },
            "up_sample": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["up_unet", 0],
                    "positive": ["up_cond", 0],
                    "negative": ["up_cond", 1],
                    "latent_image": ["up_enc", 0],
                    "seed": 42,
                    "steps": 1,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "up_dec": {
                "class_type": "VAEDecodeTiled",
                "inputs": {
                    "samples": ["up_sample", 0],
                    "vae": ["up_vae", 0],
                    "tile_size": 512,
                    "overlap": 128,
                    "temporal_size": 4096,
                    "temporal_overlap": 8,
                },
            },
            "up_post": {
                "class_type": "SeedVR2PostProcessing",
                "inputs": {
                    "images": ["up_dec", 0],
                    "original_resized_images": ["up_resize", 0],
                    "color_correction_method": "none",
                },
            },
            "save": {
                "class_type": "SaveImage",
                "inputs": {"images": ["up_post", 0], "filename_prefix": "p2_e2e_4k_"},
            },
        }
    )
    return graph


def main() -> int:
    if os.environ.get("ALLOW_REAL_P2_GPU") != "1":
        print("Refusing to spend compute units: set ALLOW_REAL_P2_GPU=1 to run Phase 2 G4 E2E.", file=sys.stderr)
        return 2

    fast_fail_503 = os.environ.get("P2_FAST_FAIL_503") == "1"
    max_units = float(os.environ.get("P2_MAX_UNITS", "13.0"))
    lan_ip = netinfo.detect_lan_ip() or "127.0.0.1"

    if P2_GPU_TMP.exists():
        shutil.rmtree(P2_GPU_TMP)
    P2_GPU_TMP.mkdir(parents=True, exist_ok=True)

    base = Config.from_env(project_root=PROJECT_ROOT)
    cfg = Config(
        project_root=PROJECT_ROOT,
        catalog_path=PROJECT_ROOT / "models.json",
        config_dir=P2_GPU_TMP / "cfg" / "colab-manager",
        cache_dir=P2_GPU_TMP / "c" / "colab-manager",
        colab_bin=base.colab_bin,
        ssh_bin=base.ssh_bin,
        ss_bin=base.ss_bin,
        notify_bin=None,
        manager_port=0,
        gateway_port=0,
    )

    email, cred_path = seed_keyring_account(cfg)
    pre_ccu = colab_lib.ccu_info(cred_path)
    print(f"[P2-G4] account={safe_account_label(email)} lan_ip={lan_ip} pre={format_ccu(pre_ccu)}", flush=True)
    if pre_ccu.assignments_count > 0:
        raise RuntimeError(f"Expected 0 active assignments before starting P2 G4 E2E, found {pre_ccu.assignments_count}")

    app, mgr_srv = build_real_app(cfg, gateway_host="0.0.0.0", spawn_workers=True, async_stop=False)
    app.startup(start_gateway=True, start_monitor=False)
    app.monitor.tick()
    app.monitor.start()
    mgr_srv.start()

    mport = mgr_srv.bound_port
    gport = app.gateway.bound_port
    api_key = app.key_store.current_key()
    mhdrs = {
        "Host": f"127.0.0.1:{mport}",
        "Origin": f"http://127.0.0.1:{mport}",
        "Content-Type": "application/json",
    }

    hw_probed = False
    try:
        pid = app.presets.create(
            PresetDraft(
                name="P2-G4生图验收",
                idle_minutes=30,
                machines=[PresetMachineDraft(account=email, gpu="G4", models=["qwen-image-2.1-uc"])],
            )
        )
        st_dep, raw_dep = _http_req("127.0.0.1", mport, "POST", f"/api/presets/{pid}/deploy", headers=mhdrs, body={})
        assert st_dep == 202, f"deploy failed HTTP {st_dep}: {raw_dep[:300]!r}"
        mid = json.loads(raw_dep)["machine_ids"][0]
        print(f"[P2-G4] deployed machine_id={mid}", flush=True)

        t0 = time.monotonic()
        deadline = t0 + 3600.0
        log_after = 0
        last_summary = ""
        last_budget_check = t0

        while time.monotonic() < deadline:
            # Budget guard every 60s
            if time.monotonic() - last_budget_check >= 60.0:
                last_budget_check = time.monotonic()
                cur_ccu = colab_lib.ccu_info(cred_path)
                spent = max(0.0, pre_ccu.balance - cur_ccu.balance)
                print(f"[P2-G4 BUDGET] spent={spent:.4f}/{max_units:.2f} {format_ccu(cur_ccu)}", flush=True)
                if spent >= max_units:
                    raise RuntimeError(f"Budget ceiling reached: spent={spent:.4f} >= {max_units}")

            st_l, raw_l = _http_req(
                "127.0.0.1",
                mport,
                "GET",
                f"/api/machines/{mid}/log?after={log_after}",
                headers={"Host": f"127.0.0.1:{mport}"},
            )
            if st_l == 200:
                ldoc = json.loads(raw_l)
                for ln in ldoc.get("lines") or []:
                    print(f"[P2-LOG {ln['time']} {ln['src']}] {ln['text']}", flush=True)
                log_after = int(ldoc.get("next", log_after))

            _, raw_s = _http_req("127.0.0.1", mport, "GET", "/api/state", headers={"Host": f"127.0.0.1:{mport}"})
            state = StateView.model_validate_json(raw_s)
            m = next((x for x in state.machines if x.id == mid), None)
            if m is not None:
                alloc_s = f"attempt={m.allocating.attempt}" if m.allocating else "-"
                steps_s = [(s.key, s.state.value, s.progress) for s in m.steps]
                inst_s = [(i.served_name, i.state.value, i.compute_backend, i.images_done, i.error) for i in m.instances]
                summary = f"phase={m.phase.value} alloc={alloc_s} steps={steps_s} instances={inst_s}"
                if summary != last_summary:
                    print(f"[P2-G4 +{time.monotonic() - t0:5.0f}s] {summary}", flush=True)
                    last_summary = summary

                if (
                    fast_fail_503
                    and m.phase == MachinePhase.allocating
                    and m.allocating
                    and m.allocating.next_retry_at is not None
                ):
                    _http_req("127.0.0.1", mport, "POST", f"/api/machines/{mid}/stop", headers=mhdrs, body={})
                    raise GpuOutOfStockError(f"G4 returned HTTP 503 on attempt #{m.allocating.attempt}")

                if not hw_probed and m.phase in (MachinePhase.deploying, MachinePhase.running):
                    hw = _probe_vm_hardware(app, mid)
                    if hw.get("nvidia_smi_csv"):
                        hw_probed = True
                        print(f"[P2-G4 HW] {json.dumps(hw, ensure_ascii=False)}", flush=True)

                if m.phase == MachinePhase.running:
                    break
                if m.phase in (MachinePhase.failed, MachinePhase.alloc_failed, MachinePhase.ended):
                    raise RuntimeError(f"G4 deployment ended in {m.phase}: failure={m.failure} ended={m.ended}")
            time.sleep(5.0)
        else:
            raise TimeoutError("G4 deployment did not reach running within 3600s")

        # 1. Fail-closed 401 on LAN IP without API key
        st_401, _ = _http_req(lan_ip, gport, "GET", "/image/qwen-image-2.1/system_stats")
        assert st_401 == 401, f"expected 401 without key on LAN IP, got {st_401}"

        # 2. Upload 6 reference PNGs via LAN IP with x-api-key
        colors = [
            (220, 40, 40),
            (40, 200, 60),
            (40, 80, 220),
            (220, 200, 40),
            (200, 40, 200),
            (40, 200, 200),
        ]
        uploaded_names: list[str] = []
        for idx, rgb in enumerate(colors, start=1):
            png = _make_solid_rgb_png(128, 128, rgb)
            mp_body, mp_ct = _multipart_png("image", f"ref_{idx}.png", png)
            st_u, raw_u = _http_req(
                lan_ip,
                gport,
                "POST",
                "/image/qwen-image-2.1/upload/image",
                headers={"x-api-key": api_key, "Content-Type": mp_ct},
                body=mp_body,
            )
            assert st_u == 200, f"upload ref_{idx} failed HTTP {st_u}: {raw_u[:200]!r}"
            uploaded_names.append(json.loads(raw_u)["name"])
        print(f"[P2-G4] uploaded 6 reference PNGs over LAN IP: {uploaded_names}", flush=True)

        # 3. Connect real WS + submit 6-ref 2K + SeedVR2 4K workflow
        cid = f"p2-g4-{uuid.uuid4().hex[:8]}"
        ws = _SimpleWsClient(
            lan_ip,
            gport,
            f"/image/qwen-image-2.1/ws?clientId={cid}",
            {"Authorization": f"Bearer {api_key}"},
        )
        try:
            assert ws.status_code == 101
            op0, raw0 = ws.recv_frame(timeout=15.0)
            assert op0 == 0x1 and json.loads(raw0)["type"] == "status"

            graph_4k = _build_6ref_2k_plus_4k_graph(uploaded_names)
            st_p, raw_p = _http_req(
                lan_ip,
                gport,
                "POST",
                "/image/qwen-image-2.1/prompt",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                body={"prompt": graph_4k, "client_id": cid},
                timeout=60.0,
            )
            assert st_p == 200, f"4K prompt failed HTTP {st_p}: {raw_p[:300]!r}"
            prompt_id = json.loads(raw_p)["prompt_id"]
            print(f"[P2-G4] submitted 6-ref 2K+4K prompt_id={prompt_id}", flush=True)

            out_img: dict[str, Any] | None = None
            ws_deadline = time.monotonic() + 900.0
            while time.monotonic() < ws_deadline:
                op, frame = ws.recv_frame(timeout=60.0)
                if op != 0x1:
                    continue
                ev = json.loads(frame.decode("utf-8"))
                etype = ev.get("type")
                if etype == "execution_error":
                    raise RuntimeError(f"4K workflow execution_error: {ev}")
                if etype == "executed" and ev.get("data", {}).get("prompt_id") == prompt_id:
                    imgs = ev["data"].get("output", {}).get("images") or []
                    if imgs:
                        out_img = imgs[0]
                        break
            assert out_img is not None, "did not receive 4K executed event over WS"

            qs = urllib.parse.urlencode(
                {
                    "filename": out_img["filename"],
                    "subfolder": out_img.get("subfolder", ""),
                    "type": out_img.get("type", "output"),
                }
            )
            st_v, png_4k = _http_req(
                lan_ip,
                gport,
                "GET",
                f"/image/qwen-image-2.1/view?{qs}",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=60.0,
            )
            assert st_v == 200
            w4k, h4k, _ = _decode_first_png_pixel(png_4k)
            print(f"[P2-G4] 6-ref 2K+4K upscale PASS: {w4k}x{h4k} ({len(png_4k)} B)", flush=True)
            assert max(w4k, h4k) >= 3840, f"expected 4K output >=3840px, got {w4k}x{h4k}"
        finally:
            ws.close()

        # 4. Sample post-4K peak VRAM & disk
        hw_after = _probe_vm_hardware(app, mid)
        print(f"[P2-G4 HW_AFTER_4K] {json.dumps(hw_after, ensure_ascii=False)}", flush=True)

        # 5. Management API POST /api/gateway/test -> 64x48 + verify zero consolesmoke_* on VM
        st_gt, raw_gt = _http_req(
            "127.0.0.1",
            mport,
            "POST",
            "/api/gateway/test",
            headers=mhdrs,
            body={"served_name": "qwen-image-2.1"},
            timeout=60.0,
        )
        assert st_gt == 200, f"/api/gateway/test failed HTTP {st_gt}: {raw_gt[:300]!r}"
        tres = ImageTestResult.model_validate_json(raw_gt)
        assert (tres.width, tres.height) == (64, 48)
        rec = app.deploy.get_record(mid)
        out_dir = vm.comfy_output_dir(rec.deployment_id, "qwen-image-2.1-uc")
        leftovers = app.ssh.run(
            app.deploy.ssh_target_for(rec),
            f"ls -1 {out_dir} 2>/dev/null | grep '^consolesmoke_' || true",
            timeout=15.0,
        ).strip()
        assert leftovers == "", f"consolesmoke_ files leaked on VM: {leftovers}"
        print(f"[P2-G4] POST /api/gateway/test PASS ({tres.width}x{tres.height} in {tres.elapsed_s}s, 0 VM leftovers)", flush=True)

        # 6. Offline idle self-release test (write 1 min to VM idle-minutes & shut down local manager)
        app.ssh.run(
            app.deploy.ssh_target_for(rec),
            "printf '1\\n' > /content/colab-agent/idle-minutes.tmp && mv -f /content/colab-agent/idle-minutes.tmp /content/colab-agent/idle-minutes",
            timeout=15.0,
        )
        mgr_srv.stop()
        app.monitor.stop()
        app.gateway.stop()
        app.ssh.stop_master(app.deploy.ssh_target_for(rec))

        rel_deadline = time.monotonic() + 210.0
        while time.monotonic() < rel_deadline:
            live = colab_lib.list_assignments(cred_path)
            if not live:
                print("[P2-G4] Offline VM self-release PASS (0 active assignments)", flush=True)
                break
            time.sleep(10.0)
        else:
            raise TimeoutError("VM did not self-release within 210s after setting idle-minutes=1")

        post_ccu = colab_lib.ccu_info(cred_path)
        delta = max(0.0, pre_ccu.balance - post_ccu.balance)
        print(f"[P2-G4] COMPLETE spent={delta:.4f} post={format_ccu(post_ccu)}", flush=True)
        return 0
    except GpuOutOfStockError as exc:
        print(f"[P2-G4 OUT_OF_STOCK] {exc}", flush=True)
        return 3
    finally:
        try:
            mgr_srv.stop()
        except Exception:
            pass
        try:
            app.monitor.stop()
        except Exception:
            pass
        try:
            app.gateway.stop()
        except Exception:
            pass
        remaining = cleanup_all_assignments(cred_path, label="P2-G4-CLEANUP")
        post_ccu = colab_lib.ccu_info(cred_path)
        delta = max(0.0, pre_ccu.balance - post_ccu.balance)
        print(
            f"[P2-G4 FINALLY] remaining_assignments={len(remaining)} delta={delta:.4f} post={format_ccu(post_ccu)}",
            flush=True,
        )
        if P2_GPU_TMP.exists():
            shutil.rmtree(P2_GPU_TMP, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
