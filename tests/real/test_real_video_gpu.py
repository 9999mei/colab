"""RT-c: MiniMax H3 on a real GPU (G4 by default) with the real weights, through the gateway (paid; acceptance A9; NOT run
by the gate).

Before a paid run, the zero-unit tests for the same paths must pass, and a Colab account must be logged
in with the colab CLI (the run takes the account from the CLI's keyring, `seed_keyring_account`):

    TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v \\
        tests.real.test_real_paid_steps_cpu tests.real.test_real_image_cpu tests.real.test_real_native_ui_cpu \\
        tests.real.test_real_video_cpu

test_real_paid_steps_cpu runs this test's own post-deployment step functions at no cost, against a local
CPU ComfyUI whose heavy model nodes are stand-ins; a mistake in a step function fails there first.

Run (spends compute units; hard ceiling 20, the approved budget):

    ALLOW_REAL_VIDEO_GPU=1 TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" \\
        python3 -m tests.real.test_real_video_gpu

    ALLOW_REAL_VIDEO_GPU=1  required: without it the run refuses (exit 2) and touches nothing
    VIDEO_MAX_UNITS=<n>     optional: a lower ceiling (above 0, at most 20)
    VIDEO_GPU=<id>          optional: the GPU (default G4; one of the catalog's GPUs). When it has less VRAM
                            than the model's catalog figure, the run uses a run-only catalog with that one figure
                            lowered to fit, and says so at its start and in its final line (paid.GpuChoice)

What it does, in order (the manager started as production starts it, its gateway on the LAN address):
  1. Refuses unless the account has no assignment; one deployment on the chosen GPU of minimax-h3 through the page's
     API, followed until running; the manager's own allocation retry runs (every 180 s), and out of stock on
     paid.MAX_ALLOC_ATTEMPTS of its attempts (at no cost; the arithmetic is in paid.Timing) stops the run;
     the test never redeploys.
  2. The gateway answers 401 without a key on the LAN address.
  3. One generation through clients/h3_client.py (gateway, built-in h3_auto_api.json) at the smallest
     settings that still run every real-weight stage: text-to-video, 5 s (124 frames, the model's
     trained minimum; anything shorter is raised to it), 0.25 MP (672x384, the smallest canvas), no
     second-pass upscale, the default 8-step turbo LoRA, fixed seed. It loads and runs the text encoder,
     the diffusion model with its turbo LoRA, the video VAE (fast decode) and the audio VAE, and muxes
     the MP4. The MP4 is checked: a valid ISO BMFF file, a 672x384 video track 124 frames long at 24 fps
     (within half a frame), and an audio track.
  4. Stopped through the manager (the page's stop): the machine ends and the account has no assignment.
Steps 2-4 are after_deploy, which the zero-unit run (test_real_paid_steps_cpu) executes whole at no cost:
the local CPU ComfyUI with stand-ins as the instance, scripted SSH answers for the VM, and a stand-in
account. Only this run shows what those cannot: the video track's own size and length (check_video: the
real model and video VAE), the real account emptied, the machine's real figures and rate.
On every exit (tests/real/paid.py, PaidSession): the run's machine is stopped through the manager, its
`colab new` must have ended, and the account is emptied and must stay empty for a settle window (300 s,
long enough for an assignment the server completes late) before the proof line. Outputs stay in .pp/tmp/real-video-gpu/.

The one path that cannot release: an abrupt kill of the run (SIGKILL, power loss) while the machine is
allocating or being uploaded to, before its agent runs. That VM has no idle release and stays billed
until Colab reclaims it: run ./qwen.sh and release it under 账号 -> 未受管理机器, or end it in Colab's
session list. If the run ends saying "A VM MAY STILL BE ASSIGNED", do the same.

Exit codes: 0 passed; 1 a check failed (what failed first is printed); 2 refused; 3 the GPU out of stock
(on every one of the manager's attempts the run allows, paid.MAX_ALLOC_ATTEMPTS); 4 stopped at the budget ceiling; 5 the account already had an assignment;
130 / 143 / 129 interrupted (Ctrl-C, SIGTERM, SIGHUP).
"""

from __future__ import annotations

import json
import os
import struct
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from clients.h3_client import H3Client
from manager import netinfo
from manager.apitest import _iter_mp4_boxes, _parse_mp4_dimensions
from manager.contract import MachinePhase, PresetDraft, PresetMachineDraft, StateView
from tests.real import say, seed_keyring_account
from tests.real.paid import (
    IDLE_MINUTES,
    PaidSession,
    RunStopped,
    approved_ceiling,
    choose_gpu,
    deploy_and_wait,
    fresh_run_dir,
    http_req,
    mask_account,
    no_assignment_left,
    page_headers,
    report_machine,
    run_config,
    start_manager,
    stop_manager,
)

APPROVED_UNITS = 20.0
MODEL, SERVED = "minimax-h3", "minimax-h3"
STEPS_MINUTES = 20  # what steps 2-4 should take (first generation loads every weight); checked first
JOB_TIMEOUT_S = 30 * 60
SMALLEST = {"mode": "t2v", "seconds": 5.0, "megapixels": 0.25, "upscale": 1.0, "aspect_ratio": "16:9", "seed": 42}
EXPECTED_SIZE, EXPECTED_FRAMES, FPS = (672, 384), 124, 24
STOP_DEADLINE_S = 300.0  # from the stop to the machine ended and the account empty


def _duration(data: bytes, start: int) -> float:
    """Seconds from an mvhd / mdhd payload (version 0 or 1: timescale then duration)."""
    if data[start] == 1:
        timescale, duration = struct.unpack(">IQ", data[start + 20 : start + 32])
    else:
        timescale, duration = struct.unpack(">II", data[start + 12 : start + 20])
    return duration / timescale


def _mp4_facts(data: bytes) -> dict[str, Any]:
    """Video size (manager.apitest's parser) and each track's handler type with its own length (mdhd):
    the movie's length is its longest track, which may be the audio."""
    size = _parse_mp4_dimensions(data)
    tracks: dict[str, float] = {}
    for kind, start, end in _iter_mp4_boxes(data, 0, len(data)):
        if kind != b"moov":
            continue
        for trak, t_start, t_end in _iter_mp4_boxes(data, start, end):
            if trak != b"trak":
                continue
            for mdia, m_start, m_end in _iter_mp4_boxes(data, t_start, t_end):
                if mdia != b"mdia":
                    continue
                boxes = {box: b_start for box, b_start, _b_end in _iter_mp4_boxes(data, m_start, m_end)}
                handler = data[boxes[b"hdlr"] + 8 : boxes[b"hdlr"] + 12].decode("ascii", "replace")
                tracks[handler] = _duration(data, boxes[b"mdhd"])
    return {"size": size, "tracks": tracks}


def _gateway_refuses_without_key(session: PaidSession, lan_ip: str, gport: int) -> None:
    st, _ = http_req(lan_ip, gport, "GET", f"/video/{SERVED}/system_stats")
    assert st == 401, f"the gateway answered {st} without a key on {lan_ip}"
    session.log(f"gateway: 401 without a key on {lan_ip}")


VideoCheck = Callable[[dict[str, Any]], None]


def check_video(facts: dict[str, Any]) -> None:
    """The video track's own size and length, which only the real diffusion model and video VAE produce
    (the stand-ins decode 4 frames of 64x48): 672x384, 124 frames at 24 fps within half a frame."""
    assert facts["size"] == EXPECTED_SIZE, f"video track {facts['size']}, expected {EXPECTED_SIZE}"
    assert abs(facts["tracks"]["vide"] - EXPECTED_FRAMES / FPS) <= 0.5 / FPS, (
        f"video track {facts['tracks']['vide']:.3f} s, expected {EXPECTED_FRAMES} frames at {FPS} fps"
    )


def _generate_smallest(session: PaidSession, lan_ip: str, gport: int, key: str, out: Path, check: VideoCheck | None) -> None:
    client = H3Client(f"http://{lan_ip}:{gport}/video/{SERVED}", api_key=key, timeout=120.0)
    t0 = time.monotonic()
    res = client.generate("一只橘猫在窗台上伸懒腰，午后阳光", out_dir=out, timeout=JOB_TIMEOUT_S, verbose=False, **SMALLEST)
    assert len(res["files"]) == 1 and res["files"][0].endswith(".mp4"), f"outputs: {res['files']}"
    route = res["route"] or {}
    assert (route.get("mode"), route.get("width"), route.get("height"), route.get("length"), route.get("upscale")) == (
        "t2v", *EXPECTED_SIZE, EXPECTED_FRAMES, None
    ), f"the router planned {route}"
    facts = _mp4_facts(Path(res["files"][0]).read_bytes())
    assert sorted(facts["tracks"]) == ["soun", "vide"], f"tracks {facts['tracks']}, expected one video and one audio track"
    if check is not None:
        check(facts)
    session.log(
        f"video: {facts['size'][0]}x{facts['size'][1]}, tracks {facts['tracks']}, "
        f"{Path(res['files'][0]).stat().st_size} B in {time.monotonic() - t0:.0f}s; route {json.dumps(route, ensure_ascii=False)}"
    )


def video_steps(session: PaidSession, gport: int, key: str, lan_ip: str, run_dir: Path, *, check: VideoCheck | None) -> None:
    """Every video check after the deployment, in order; the paid video and combined runs call it on the
    real machine, test_real_paid_steps_cpu at zero cost against the local CPU ComfyUI with the stand-ins.
    `check` is the video track's own size and length (check_video), which only the real weights produce:
    the zero-unit run passes None."""
    _gateway_refuses_without_key(session, lan_ip, gport)
    _generate_smallest(session, lan_ip, gport, key, run_dir / "video-client", check)


def _stop_through_manager(session: PaidSession, mport: int, mid: str, deadline: float, *, poll_s: float = 5.0) -> None:
    """The page's stop, until the manager reports the machine ended, by `deadline` (time.monotonic)."""
    st, raw = http_req("127.0.0.1", mport, "POST", f"/api/machines/{mid}/stop", headers=page_headers(mport), body={})
    assert st in (200, 202), f"stop: HTTP {st} {raw[:300]!r}"
    while True:
        _, raw_s = http_req("127.0.0.1", mport, "GET", "/api/state", headers=page_headers(mport))
        m = next(x for x in StateView.model_validate_json(raw_s).machines if x.id == mid)
        if m.phase == MachinePhase.ended:
            session.log(f"stopped through the manager: ended ({m.ended.reason if m.ended else '-'})")
            return
        assert m.phase != MachinePhase.release_failed, f"release failed: {m.release_error}"
        assert time.monotonic() < deadline, f"not released by the stop's deadline: {m.phase.value}"
        time.sleep(poll_s)  # polling the manager until the release completes


def after_deploy(session: PaidSession, app: Any, srv: Any, mid: str, run_dir: Path, *, check: VideoCheck | None) -> None:
    """Everything this run does once its machine is running (steps 2-4); test_real_paid_steps_cpu calls it at
    no cost with scripted SSH and account answers and check=None (the stand-ins cannot give the video's size)."""
    report_machine(session, app, mid)
    session.require_room(STEPS_MINUTES, "the generation and stop steps")
    lan_ip = netinfo.detect_lan_ip() or "127.0.0.1"
    video_steps(session, app.gateway.bound_port, app.key_store.current_key(), lan_ip, run_dir, check=check)
    deadline = time.monotonic() + STOP_DEADLINE_S  # one deadline from the stop: ended, and nothing left on the account
    _stop_through_manager(session, srv.bound_port, mid, deadline)
    no_assignment_left(session, deadline)


def _run(session: PaidSession, cfg: Any, email: str, run_dir: Path, gpu: str) -> None:
    app, srv = start_manager(cfg)
    session.attach(app)  # on any exit its machines are stopped through the manager's own stop path
    try:
        draft = PresetDraft(name="RT-c 视频", idle_minutes=IDLE_MINUTES, machines=[PresetMachineDraft(account=email, gpu=gpu, models=[MODEL])])
        mid = deploy_and_wait(session, app, srv.bound_port, draft)
        after_deploy(session, app, srv, mid, run_dir, check=check_video)
    finally:
        stop_manager(app, srv)


def main() -> int:
    if os.environ.get("ALLOW_REAL_VIDEO_GPU") != "1":
        print("Refusing to spend compute units: set ALLOW_REAL_VIDEO_GPU=1 (see the module docstring).", file=sys.stderr)
        return 2
    try:  # an unknown GPU or a ceiling above the approved one is refused here, before anything starts
        ceiling = approved_ceiling("VIDEO_MAX_UNITS", APPROVED_UNITS)
        run_dir = fresh_run_dir("real-video-gpu")
        gpu = choose_gpu("VIDEO_GPU", [MODEL], run_dir)
    except ValueError as exc:
        print(f"Refusing: {exc}", file=sys.stderr)
        return 2
    cfg = run_config(run_dir, gpu)
    say(f"[RT-c] {gpu.notice()}")
    email, cred_path = seed_keyring_account(cfg)
    try:
        with PaidSession("RT-c", cred_path, ceiling, account=email) as session:
            _run(session, cfg, email, run_dir, gpu.gpu)
    except RunStopped as stop:
        say(mask_account(f"[RT-c] STOPPED: {stop.reason} || {gpu.notice()}", email))
        return stop.code
    except KeyboardInterrupt:
        say(f"[RT-c] STOPPED: interrupted (Ctrl-C) || {gpu.notice()}")
        return 130
    except Exception as exc:  # noqa: BLE001 - reported as the first failure, after the release above
        say(mask_account("".join(traceback.format_exception(exc)), email))
        say(mask_account(f"[RT-c] FAILED FIRST: {gpu.failure(exc)} || {gpu.notice()}", email))
        return 1
    say(f"[RT-c] PASSED; outputs in {run_dir} || {gpu.notice()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
