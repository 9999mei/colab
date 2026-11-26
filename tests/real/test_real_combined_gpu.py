"""One combined paid run: both models on one G4, every image check and then every video check on
the same machine, released only at the end (paid; acceptance A6, A8, A9; NOT run by the gate). It replaces
running test_real_image_gpu.py and test_real_video_gpu.py one after the other, and calls their checks.

Before a paid run, the zero-unit tests for the same paths must pass, and a Colab account must be logged
in with the colab CLI (the run takes the account from the CLI's keyring, `seed_keyring_account`):

    TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v \\
        tests.real.test_real_paid_steps_cpu tests.real.test_real_image_cpu tests.real.test_real_native_ui_cpu \\
        tests.real.test_real_video_cpu

test_real_paid_steps_cpu runs this test's own post-deployment step functions at no cost, against a local
CPU ComfyUI whose heavy model nodes are stand-ins; a mistake in a step function fails there first.

Run (spends compute units; hard ceiling 100, approved for this combined run):

    ALLOW_REAL_COMBINED_GPU=1 TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" \\
        python3 -m tests.real.test_real_combined_gpu

    ALLOW_REAL_COMBINED_GPU=1  required: without it the run refuses (exit 2) and touches nothing
    COMBINED_MAX_UNITS=<n>     optional: a lower ceiling (above 0, at most 100)
    COMBINED_GPU=<id>          optional: the GPU (default G4, requested in its standard shape as the
                               product requests it)

What it does, in order (the manager started as production starts it, its gateway on the LAN address):
  1. Refuses unless the account has no assignment. One deployment of qwen-image-2.1-uc and minimax-h3 on
     one machine through the page's API, with a run-only catalog (paid.GpuChoice; every difference from the
     product's configuration is said at the start and in the final line):
       - VRAM: the catalog figures (20 + 80 GB) exceed the G4's 96 GB, so both are lowered in proportion
         (to 17.6 and 70.6 GB, within the 88.3 GB the agent's preflight accepts for a G4);
       - deploy deadline: the plan takes the largest of its models' deadlines (90 min) and the VM agent
         applies it to the whole sequential deployment (two downloads of 55 and 74 GB, a 14 GB conversion,
         the runtime install, two starts and smokes), so both are set to the sum, 150 min;
       - launch argument --disable-smart-memory for both instances (see below).
     The run waits through the manager's own allocation retry for its whole two-hour window (no cost), each
     attempt logged with its outcome and time.
  2. Once assigned: running within the plan's deploy deadline (150 min) plus 15 min for bootstrap.
  3. The machine's own figures: hourly rate, VRAM, RAM, disk.
  4. Image phase: every image check of test_real_image_gpu (its image_steps with each image's size, then
     the self-test file gone from the VM): the gateway's 401, three images through the client, three through
     the 生成 endpoints, the page in a browser, the native interface from 127.0.0.1 and localhost, and the
     gateway self-test.
  5. Video phase: every video check of test_real_video_gpu (its video_steps with the video's size and
     length): the gateway's 401 and one smallest-settings video through the client with its MP4 checked.
  Then the run ends: the session stops the machine through the manager and proves the release (below); the
  offline idle self-release is shown by the language-model run (test_real_llm_gpu).
Steps 3-5 are after_deploy, which the zero-unit run (test_real_paid_steps_cpu) executes whole at no cost, on
one machine holding both models, with scripted SSH answers and a stand-in account; only this run shows the
real images' and video's sizes, the files really left on the VM, and the machine's real figures and rate.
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


def after_deploy(session: PaidSession, app: Any, srv: Any, mid: str, run_dir: Path, *, image_check: Any, video_check: Any) -> None:
    """Everything this run does once its machine is running (steps 3-5); test_real_paid_steps_cpu calls it at
    no cost with scripted SSH and account answers and no size checks (the stand-ins cannot give the sizes)."""
    report_machine(session, app, mid)
    session.require_room(image_checks.STEPS_MINUTES + video_checks.STEPS_MINUTES, "the image and video checks")
    lan_ip = netinfo.detect_lan_ip() or "127.0.0.1"
    gport, key = app.gateway.bound_port, app.key_store.current_key()
    image_checks.image_steps(session, app, srv.bound_port, gport, key, lan_ip, mid, run_dir, check=image_check)
    image_checks.no_self_test_files_on_vm(session, app, mid)
    session.require_room(video_checks.STEPS_MINUTES, "the video checks")
    video_checks.video_steps(session, gport, key, lan_ip, run_dir, check=video_check)


def _run(session: PaidSession, cfg: Any, email: str, run_dir: Path, gpu: str) -> None:
    app, srv = start_manager(cfg)
    session.attach(app)  # on any exit its machine is stopped through the manager's own stop path
    try:
        draft = PresetDraft(name="合并验收", idle_minutes=IDLE_MINUTES, machines=[PresetMachineDraft(account=email, gpu=gpu, models=list(MODELS))])
        mid = deploy_and_wait(session, app, srv.bound_port, draft, max_alloc_attempts=None)  # the manager's whole window
        after_deploy(session, app, srv, mid, run_dir, image_check=image_checks.check_size, video_check=video_checks.check_video)
    finally:
        stop_manager(app, srv)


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
