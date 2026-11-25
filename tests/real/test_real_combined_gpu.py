"""One combined paid run: both models on one high-memory G4, every image check and then every video check on
the same machine, released only at the end (paid; acceptance A6, A8, A9; NOT run by the gate). It replaces
running test_real_image_gpu.py and test_real_video_gpu.py one after the other, and calls their checks.

Before a paid run, the zero-unit tests for the same paths must pass, and a Colab account must be logged
in with the colab CLI (the run takes the account from the CLI's keyring, `seed_keyring_account`):

    TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v \\
        tests.real.test_real_image_cpu tests.real.test_real_native_ui_cpu tests.real.test_real_video_cpu

Run (spends compute units; hard ceiling 100, approved for this combined run):

    ALLOW_REAL_COMBINED_GPU=1 TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" \\
        python3 -m tests.real.test_real_combined_gpu

    ALLOW_REAL_COMBINED_GPU=1  required: without it the run refuses (exit 2) and touches nothing
    COMBINED_MAX_UNITS=<n>     optional: a lower ceiling (above 0, at most 100)
    COMBINED_GPU=<id>          optional: the GPU (default G4, which the manager requests in its high-memory
                               shape because the catalog marks it so)

What it does, in order (the manager started as production starts it, its gateway on the LAN address):
  1. Refuses unless the account has no assignment. One deployment of qwen-image-2.1-uc and minimax-h3 on
     one machine through the page's API, with a run-only catalog (paid.GpuChoice; every difference from the
     product's configuration is said at the start and in the final line):
       - VRAM: the catalog figures (60 + 80 GB) exceed the G4's 96 GB, so both are lowered in proportion;
       - deploy deadline: the plan takes the largest of its models' deadlines (90 min) and the VM agent
         applies it to the whole sequential deployment (two downloads of 55 and 74 GB, a 14 GB conversion,
         the runtime install, two starts and smokes), so both are set to the sum, 150 min;
       - launch argument --disable-smart-memory for both instances (see below).
     The run waits through the manager's own allocation retry for its whole two-hour window (no cost), each
     attempt logged with its outcome and time.
  2. Once assigned: running within the plan's deploy deadline (150 min) plus 15 min for bootstrap.
  3. The machine's own figures: hourly rate, VRAM, RAM, disk.
  4. Image phase: every image check of test_real_image_gpu: the gateway's 401, three images through the
     client, three through the 生成 endpoints, the page in a browser, the native interface from 127.0.0.1
     and localhost, and the gateway self-test.
  5. Video phase: every video check of test_real_video_gpu: the gateway's 401 and one smallest-settings
     video through the client with its MP4 checked.
  6. Last, the offline idle release: the VM's idle limit set to 1 minute, the manager stopped, the VM must
     release itself within 210 s. The machine is released only here, or on any earlier exit.
The two ComfyUI instances share the GPU's memory, and neither can make the other release it: by default
ComfyUI keeps the models it used loaded, frees only its own, and sees the other process's use only as less
free memory, and the agent runs the two smoke tests one after the other. With --disable-smart-memory
(ComfyUI's comfy/cli_args.py:194 at the pinned commit) each instance unloads all its models after every
prompt, the smoke test included (execution.py:868-869; the same unload_all_models() that POST /free with
unload_models triggers, main.py:422-423), unloads fully rather than just enough when it needs room
(comfy/model_management.py:908), and keeps text encoders in RAM (:1117). So neither instance holds the GPU
while the other works; nothing else is asked of them between phases. Running out of memory is reported as
such, with the instance's text.

On every exit (tests/real/paid.py, PaidSession): the machine is stopped through the manager, its
`colab new` must have ended, and the account is emptied and must stay empty for a settle window (300 s,
long enough for an assignment the server completes late) before the proof line. Outputs stay in
.pp/tmp/real-combined-gpu/. Cost: the watchdog stops the run when its spend estimate plus the rate x 230 s
reaches the ceiling, so at a confirmed rate the spend stays within 100 units; a rate never confirmed adds
at most 680 s of billing (paid.Timing).

The one path that cannot release: an abrupt kill of the run (SIGKILL, power loss) while the machine is
allocating or being uploaded to, before its agent runs. That VM has no idle release and stays billed
until Colab reclaims it: run ./qwen.sh and release it under 账号 -> 未受管理机器, or end it in Colab's
session list. If the run ends saying "A VM MAY STILL BE ASSIGNED", do the same.

Exit codes: 0 passed; 1 a check failed (what failed first is printed); 2 refused; 3 the GPU out of stock
through the manager's whole allocation window; 4 stopped at the budget ceiling; 5 the account already
had an assignment; 130 / 143 / 129 interrupted (Ctrl-C, SIGTERM, SIGHUP).
"""

from __future__ import annotations

import os
import sys
import traceback
from pathlib import Path
from typing import Any

from manager import netinfo
from manager.contract import PresetDraft, PresetMachineDraft
from scripts.gate.ui_shots import _HeadlessChrome
from tests.real import say, seed_keyring_account
from tests.real import test_real_image_gpu as image_checks
from tests.real import test_real_video_gpu as video_checks
from tests.real.paid import (
    IDLE_MINUTES,
    PaidSession,
    RunStopped,
    approved_ceiling,
    choose_gpu,
    deploy_and_wait,
    fresh_run_dir,
    launch_argument,
    mask_account,
    report_machine,
    run_config,
    start_manager,
    stop_manager,
    summed_deploy_deadline,
)

APPROVED_UNITS = 100.0
MODELS = (image_checks.MODEL, video_checks.MODEL)
# What this run changes in its own copy of the catalog besides the VRAM figures (see the docstring).
RUN_ONLY = (
    summed_deploy_deadline(MODELS),
    launch_argument(MODELS, "--disable-smart-memory",
                    "ComfyUI unloads its models after every prompt, so neither instance holds the GPU while the other works"),
)


def _image_phase(session: PaidSession, app: Any, mport: int, gport: int, key: str, lan_ip: str, mid: str, run_dir: Path) -> None:
    image_checks._gateway_refuses_without_key(session, lan_ip, gport)
    image_checks._through_client(session, lan_ip, gport, key, run_dir / "image-client")
    image_checks._through_generate_endpoints(session, mport, mid, run_dir / "image-page")
    chrome = _HeadlessChrome(run_dir / "chrome")
    with chrome as cdp:
        image_checks._page_shows_a_real_result(session, cdp, mport, mid, run_dir / "page-result.png")
        image_checks._native_interface(session, app, cdp, chrome, mport, gport, key)
    image_checks._gateway_self_test(session, app, mport, mid)


def _video_phase(session: PaidSession, gport: int, key: str, lan_ip: str, run_dir: Path) -> None:
    video_checks._gateway_refuses_without_key(session, lan_ip, gport)
    video_checks._generate_smallest(session, lan_ip, gport, key, run_dir / "video-client")


def _run(session: PaidSession, cfg: Any, email: str, run_dir: Path, gpu: str) -> None:
    app, srv = start_manager(cfg)
    session.attach(app)  # on any exit its machine is stopped through the manager's own stop path
    try:
        mport, gport, key = srv.bound_port, app.gateway.bound_port, app.key_store.current_key()
        lan_ip = netinfo.detect_lan_ip() or "127.0.0.1"
        draft = PresetDraft(name="合并验收", idle_minutes=IDLE_MINUTES, machines=[PresetMachineDraft(account=email, gpu=gpu, models=list(MODELS))])
        mid = deploy_and_wait(session, app, mport, draft, max_alloc_attempts=None)  # the manager's whole window
        report_machine(session, app, mid)
        session.require_room(image_checks.STEPS_MINUTES + video_checks.STEPS_MINUTES, "the image and video checks and the release")
        _image_phase(session, app, mport, gport, key, lan_ip, mid, run_dir)
        session.require_room(video_checks.STEPS_MINUTES, "the video checks and the release")
        _video_phase(session, gport, key, lan_ip, run_dir)
        target = image_checks._set_idle_limit_one_minute(app, mid)
    finally:
        stop_manager(app, srv)
    app.ssh.stop_master(target)
    image_checks._wait_for_self_release(session)


def main() -> int:
    if os.environ.get("ALLOW_REAL_COMBINED_GPU") != "1":
        print("Refusing to spend compute units: set ALLOW_REAL_COMBINED_GPU=1 (see the module docstring).", file=sys.stderr)
        return 2
    try:  # an unknown GPU or a ceiling above the approved one is refused here, before anything starts
        ceiling = approved_ceiling("COMBINED_MAX_UNITS", APPROVED_UNITS)
        run_dir = fresh_run_dir("real-combined-gpu")
        gpu = choose_gpu("COMBINED_GPU", MODELS, run_dir, RUN_ONLY)
    except ValueError as exc:
        print(f"Refusing: {exc}", file=sys.stderr)
        return 2
    cfg = run_config(run_dir, gpu)
    say(f"[COMBINED] {gpu.notice()}")
    email, cred_path = seed_keyring_account(cfg)
    try:
        with PaidSession("COMBINED", cred_path, ceiling, account=email) as session:
            _run(session, cfg, email, run_dir, gpu.gpu)
    except RunStopped as stop:
        say(mask_account(f"[COMBINED] STOPPED: {stop.reason} || {gpu.notice()}", email))
        return stop.code
    except KeyboardInterrupt:
        say(f"[COMBINED] STOPPED: interrupted (Ctrl-C) || {gpu.notice()}")
        return 130
    except Exception as exc:  # noqa: BLE001 - reported as the first failure, after the release above
        say(mask_account("".join(traceback.format_exception(exc)), email))
        say(mask_account(f"[COMBINED] FAILED FIRST: {gpu.failure(exc)} || {gpu.notice()}", email))
        return 1
    say(f"[COMBINED] PASSED; outputs in {run_dir} || {gpu.notice()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
