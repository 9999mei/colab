"""RT-b: Qwen-Image 2.1 on a real GPU (G4 by default) with the real weights (paid; acceptance A6, A8; NOT run by the gate).

Before a paid run, the zero-unit tests for the same paths must pass, and a Colab account must be logged
in with the colab CLI (the run takes the account from the CLI's keyring, `seed_keyring_account`):

    TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v \\
        tests.real.test_real_paid_steps_cpu tests.real.test_real_image_cpu tests.real.test_real_native_ui_cpu \\
        tests.real.test_real_video_cpu

test_real_paid_steps_cpu runs this test's own post-deployment step functions at no cost, against a local
CPU ComfyUI whose heavy model nodes are stand-ins; a mistake in a step function fails there first.

Run (spends compute units; hard ceiling 13, the approved budget):

    ALLOW_REAL_P2_GPU=1 TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" \\
        python3 -m tests.real.test_real_image_gpu

    ALLOW_REAL_P2_GPU=1  required: without it the run refuses (exit 2) and touches nothing
    P2_MAX_UNITS=<n>     optional: a lower ceiling (above 0, at most 13)
    P2_GPU=<id>          optional: the GPU (default G4; one of the catalog's GPUs). When it has less VRAM
                         than the model's catalog figure, the run uses a run-only catalog with that one figure
                         lowered to fit, and says so at its start and in its final line (paid.GpuChoice)

What it does, in order (the manager started as production starts it, its gateway on the LAN address):
  1. Refuses unless the account has no assignment; one deployment on the chosen GPU of qwen-image-2.1-uc through the
     page's API, followed until running; the manager's own allocation retry runs (every 180 s), and out of stock on
     paid.MAX_ALLOC_ATTEMPTS of its attempts (at no cost; the arithmetic is in paid.Timing) stops the run;
     the test never redeploys.
  2. The gateway answers 401 without a key on the LAN address.
  3. Through clients/qwen_image_client.py (gateway, built-in qwen_image_auto_api.json): text-to-image
     16:9 with the prompt enhancer (planned 2720x1536), reference edit with three uploaded images
     (enhancer off; image 1's 2368x1760 canvas), and 4K upscale 1:1 (enhancer off; at least 3840 px).
  4. Through the manager's 生成 endpoints (the page's path: schema, upload, event stream, jobs, media):
     text-to-image, reference edit with the enhancer on, and 4K upscale; each PNG is checked. A job list
     the instance did not answer in time is waited through and logged with its silence, as the page does;
     a submit it did not answer in time is looked for in the job list, never sent twice (generate_jobs).
  5. The manager page in headless Chrome shows a real result from the instance (screenshot saved).
  6. 打开 ComfyUI from the page at 127.0.0.1 and at localhost: the native interface loads through the
     listener, a job queued there runs, and requests from the manager page's origin are refused.
  7. The manager's gateway self-test (64x48) leaves no consolesmoke_ file on the VM.
Then the run ends: the session stops the machine through the manager and proves the release (below). The
offline idle self-release is shown by the language-model run (test_real_llm_gpu), the same agent watchdog.
Steps 2-7 are after_deploy, which the zero-unit run (test_real_paid_steps_cpu) executes whole at no cost:
the local CPU ComfyUI with stand-ins as the instance, scripted SSH answers for the VM, and a stand-in
account. Only this run shows what those cannot: each image's own size (check_size: the real VAE and
SeedVR2), the files really left on the VM, the machine's real figures and rate.
On every exit (tests/real/paid.py, PaidSession): the run's machine is stopped through the manager, its
`colab new` must have ended, and the account is emptied and must stay empty for a settle window (300 s,
long enough for an assignment the server completes late) before the proof line. Outputs stay in .pp/tmp/real-image-gpu/.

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
import math
import os
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from clients.qwen_image_client import QwenImageClient
from comfy_assets.custom_nodes.colab_routers.qwen_image import EDIT_RESOLUTION
from manager import netinfo, vm
from manager.contract import ImageTestResult, PresetDraft, PresetMachineDraft
from scripts.gate.ui_shots import DESKTOP_WIDTH, _CdpClient, _HeadlessChrome
from tests.real import say, seed_keyring_account
from tests.real.generate_jobs import submit_job, wait_job
from tests.real.native_ui import check_native_interface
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
    page_headers,
    report_machine,
    run_config,
    start_manager,
    stop_manager,
)
from tests.real.test_real_comfy_cpu import _decode_first_png_pixel, _make_solid_rgb_png, _multipart_png, _SimpleWsClient

APPROVED_UNITS = 13.0
MODEL, SERVED = "qwen-image-2.1-uc", "qwen-image-2.1"
STEPS_MINUTES = 25  # what steps 3-7 should take; checked against the ceiling before step 3
JOB_TIMEOUT_S = 15 * 60
STEPS = 8  # enough for a real image; the auto value is 25


def _png_size(raw: bytes) -> tuple[int, int]:
    width, height, _pixel = _decode_first_png_pixel(raw)
    return width, height


T2I_16_9 = (2720, 1536)  # the router's native 2K canvas for 16:9 (qwen_image.size_for_pixels)
IMAGE_1 = (1024, 768)  # the first reference image of both edit cases


def _edit_canvas(width: int, height: int) -> tuple[int, int]:
    """TextEncodeQwenImage21 at the workflow's EDIT_RESOLUTION: image 1 resized to about that many pixels
    squared, keeping its aspect, at multiples of 32 (comfy_extras/nodes_qwen.py); the result has that size."""
    ratio = width / height
    return round(math.sqrt(EDIT_RESOLUTION**2 * ratio) / 32) * 32, round(math.sqrt(EDIT_RESOLUTION**2 / ratio) / 32) * 32


SizeCheck = Callable[[str, tuple[int, int]], None]


def _check_route(case: str, route: dict[str, Any]) -> None:
    """t2i: the router (real everywhere, the stand-ins' run included) plans the native 16:9 canvas."""
    if case == "t2i":
        planned = (route.get("width"), route.get("height"))
        assert planned == T2I_16_9, f"t2i: the router planned {planned}, expected {T2I_16_9}"


def check_size(case: str, size: tuple[int, int]) -> None:
    """The image's own size as the real VAE and SeedVR2 produce it: t2i the native 16:9 canvas; edit image 1's
    canvas; 4k >= 3840 px, 1:1."""
    w, h = size
    if case == "t2i":
        assert size == T2I_16_9, f"t2i: {w}x{h}, expected {T2I_16_9}"
    elif case == "edit":
        assert size == _edit_canvas(*IMAGE_1), f"edit: {w}x{h}, expected image 1's canvas {_edit_canvas(*IMAGE_1)}"
    else:
        assert w == h and w >= 3840, f"4k: {w}x{h}"


def _gateway_refuses_without_key(session: PaidSession, lan_ip: str, gport: int) -> None:
    st, _ = http_req(lan_ip, gport, "GET", f"/image/{SERVED}/system_stats")
    assert st == 401, f"the gateway answered {st} without a key on {lan_ip}"
    session.log(f"gateway: 401 without a key on {lan_ip}")


def _through_client(session: PaidSession, lan_ip: str, gport: int, key: str, out: Path, check: SizeCheck | None) -> None:
    client = QwenImageClient(f"http://{lan_ip}:{gport}/image/{SERVED}", api_key=key, timeout=120.0)
    refs = []
    for i, (w, h, rgb) in enumerate(((*IMAGE_1, (210, 60, 50)), (768, 768, (40, 170, 90)), (768, 1024, (50, 80, 210))), 1):
        path = out / "refs" / f"ref_{i}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_make_solid_rgb_png(w, h, rgb))
        refs.append(str(path))
    cases = (
        ("t2i", "雨后江南古镇，石桥与灯笼，电影感", {"aspect_ratio": "16:9", "enhance": True, "seed": 7}),  # the enhancer is off unless asked for
        ("edit", "把三张参考图的颜色融合成一幅抽象画", {"images": refs, "enhance": False, "seed": 8}),
        ("4k", "雪山下的小木屋，清晨薄雾", {"aspect_ratio": "1:1", "upscale_4k": True, "enhance": False, "seed": 9}),
    )
    for case, prompt, params in cases:
        t0 = time.monotonic()
        res = client.generate(prompt, out_dir=out / case, timeout=JOB_TIMEOUT_S, verbose=False, steps=STEPS, **params)
        assert len(res["files"]) == 1 and res["files"][0].endswith(".png"), f"client {case}: {res['files']}"
        size = _png_size(Path(res["files"][0]).read_bytes())
        _check_route(case, res["route"])
        if check is not None:
            check(case, size)
        session.log(f"client {case}: {size[0]}x{size[1]} PNG in {time.monotonic() - t0:.0f}s; route {json.dumps(res['route'], ensure_ascii=False)}")


def _through_generate_endpoints(session: PaidSession, mport: int, mid: str, out: Path, check: SizeCheck | None) -> None:
    base = f"/api/generate/{mid}/{MODEL}"
    page = page_headers(mport)
    out.mkdir(parents=True, exist_ok=True)  # this step writes each result here; nothing else creates it

    def call(method: str, path: str, body: Any = None) -> tuple[int, Any]:
        st, raw = http_req("127.0.0.1", mport, method, path, headers=page, body=body, timeout=120.0)
        return st, json.loads(raw) if raw.startswith((b"{", b"[")) else raw

    st, state = call("GET", "/api/state")
    inst = next(i for i in next(m for m in state["machines"] if m["id"] == mid)["instances"] if i["entry_id"] == MODEL)
    assert inst["generate"] == {"allowed": True, "reason": None}, f"生成 not offered: {inst['generate']}"
    st, schema = call("GET", base + "/schema")
    assert st == 200 and schema["entry_class"] == "QwenImageRouter", schema
    defaults = {p["name"]: ([] if p["type"] == "media" else p["default"]) for p in schema["params"]}
    body, ctype = _multipart_png("image", "page_ref.png", _make_solid_rgb_png(*IMAGE_1, (230, 150, 40)))
    st, raw = http_req("127.0.0.1", mport, "POST", base + "/upload", headers={**page, "Content-Type": ctype}, body=body)
    assert st == 200, f"upload: HTTP {st} {raw[:300]!r}"
    uploaded = json.loads(raw)["name"]
    ws = _SimpleWsClient("127.0.0.1", mport, f"{base}/ws?clientId=rt-b-page", {"Origin": page["Origin"]})
    try:
        assert ws.status_code == 101, f"event stream: HTTP {ws.status_code}"
        cases = (
            ("t2i", {"prompt": "海边灯塔，黄昏，油画质感", "aspect_ratio": "16:9", "enhance": True, "seed": 11}),
            ("edit", {"prompt": "同一个场景，换成夜景并点亮灯光", "images": [uploaded], "enhance": True, "seed": 12}),
            ("4k", {"prompt": "樱花树下的石阶", "aspect_ratio": "1:1", "upscale_4k": True, "enhance": False, "seed": 13}),
        )
        for case, params in cases:
            t0 = time.monotonic()
            body = {"client_id": "rt-b-page", "params": {**defaults, "steps": STEPS, **params}}
            prompt_id = submit_job(call, base, body, case, timeout_s=JOB_TIMEOUT_S, poll_s=2.0, log=session.log)
            job = wait_job(call, base, prompt_id, case, timeout_s=JOB_TIMEOUT_S, poll_s=2.0, log=session.log)
            assert job["status"] == "completed" and job["media"], f"生成 {case}: {job['status']}: {job['error']}"
            st, png = call("GET", job["media"]["url"])
            assert st == 200 and job["media"]["kind"] == "image", f"生成 {case} media: HTTP {st}"
            (out / f"{case}.png").write_bytes(png)
            size = _png_size(png)
            if check is not None:
                check(case, size)
            session.log(f"生成 {case}: {size[0]}x{size[1]} PNG in {time.monotonic() - t0:.0f}s")
    finally:
        ws.close()


def _page_shows_a_real_result(session: PaidSession, cdp: _CdpClient, mport: int, mid: str, shot: Path) -> None:
    cdp.navigate_and_wait_ready(f"http://127.0.0.1:{mport}/?visit=page-result#tab=generate", DESKTOP_WIDTH)  # a URL of its own
    cdp.eval_js(  # this model's row (one of several when the machine holds more than one image/video model)
        f"[...document.querySelectorAll('#generate [data-slot=\"gen-models\"] .model-pick')].find((r) => r.querySelector('code').textContent === {json.dumps(SERVED)}).click()"
    )
    cdp.wait_until(
        '(() => { const i = document.querySelector(\'#generate [data-slot="gen-recent"] .recent-item img\'); return Boolean(i && i.complete && i.naturalWidth > 0); })()',
        timeout=180.0, desc="a recent result loaded from the instance",
    )
    cdp.eval_js('document.querySelector(\'#generate [data-slot="gen-recent"] .recent-item\').click()')
    shown = cdp.wait_until(
        """(() => {
          const r = document.querySelector('#generate [data-slot="gen-result"]');
          const tag = r.querySelector(".job-head .tag"), img = r.querySelector(".result-frame img");
          return tag && img && img.complete && img.naturalWidth > 0
            ? { tag: tag.textContent.trim(), src: img.getAttribute("src"), size: [img.naturalWidth, img.naturalHeight] } : null;
        })()""",
        timeout=180.0, desc="the selected result shown",
    )
    assert shown["tag"] == "完成" and shown["src"].startswith(f"/api/generate/{mid}/{MODEL}/media?"), shown
    shot.parent.mkdir(parents=True, exist_ok=True)
    cdp.screenshot(shot, DESKTOP_WIDTH)
    session.log(f"page: 完成 with a {shown['size'][0]}x{shown['size'][1]} image from the instance; screenshot {shot}")


def _native_interface(session: PaidSession, app: Any, cdp: _CdpClient, chrome: _HeadlessChrome, mport: int, gport: int, key: str) -> None:
    comfy_ui = next(i for i in app.state().machines[0].instances if i.entry_id == MODEL).comfy_ui
    assert comfy_ui.allowed, comfy_ui

    def prompt_ids() -> set[str]:
        auth = {"Authorization": f"Bearer {key}"}
        st_q, raw_q = http_req("127.0.0.1", gport, "GET", f"/image/{SERVED}/queue", headers=auth)
        st_h, raw_h = http_req("127.0.0.1", gport, "GET", f"/image/{SERVED}/history", headers=auth)
        assert st_q == 200 and st_h == 200, (st_q, st_h)
        queue = json.loads(raw_q)
        return {item[1] for item in queue["queue_running"] + queue["queue_pending"]} | set(json.loads(raw_h))

    for host in ("127.0.0.1", "localhost"):
        check_native_interface(cdp, chrome, host=host, page_port=mport, listener_port=comfy_ui.port, prompt_ids=prompt_ids, job_timeout=300.0)
        session.log(f"native interface from {host}: loads, runs a job, refuses the manager page's origin")


def _gateway_self_test(session: PaidSession, mport: int) -> None:
    st, raw = http_req("127.0.0.1", mport, "POST", "/api/gateway/test", headers=page_headers(mport), body={"served_name": SERVED})
    assert st == 200, f"/api/gateway/test: HTTP {st} {raw[:300]!r}"
    res = ImageTestResult.model_validate_json(raw)
    assert (res.width, res.height) == (64, 48), res
    session.log(f"gateway self-test: 64x48 in {res.elapsed_s}s")


def no_self_test_files_on_vm(session: PaidSession, app: Any, mid: str) -> None:
    """The self-test's file is gone from the VM's output folder (read over SSH: a real machine only)."""
    rec = app.deploy.get_record(mid)
    out_dir = vm.comfy_output_dir(rec.deployment_id, MODEL)
    leftovers = app.ssh.run(app.deploy.ssh_target_for(rec), f"ls -1 {out_dir} 2>/dev/null | grep '^consolesmoke_' || true", timeout=15.0).strip()
    assert leftovers == "", f"consolesmoke_ files left on the VM: {leftovers}"
    session.log("gateway self-test: nothing left on the VM")


def image_steps(
    session: PaidSession, app: Any, mport: int, gport: int, key: str, lan_ip: str, mid: str, run_dir: Path,
    *, check: SizeCheck | None,
) -> None:
    """Every image check after the deployment, in order; the paid image and combined runs call it on the
    real machine, test_real_paid_steps_cpu calls it at zero cost against the local CPU ComfyUI with the
    stand-ins. `check` is each image's own size (check_size), which only the real weights produce: the
    zero-unit run passes None. What needs the VM itself is not here (no_self_test_files_on_vm, the idle
    release), nor what needs the account (report_machine's figures)."""
    _gateway_refuses_without_key(session, lan_ip, gport)
    _through_client(session, lan_ip, gport, key, run_dir / "image-client", check)
    _through_generate_endpoints(session, mport, mid, run_dir / "image-page", check)
    chrome = _HeadlessChrome(run_dir / "chrome")
    with chrome as cdp:
        _page_shows_a_real_result(session, cdp, mport, mid, run_dir / "page-result.png")
        _native_interface(session, app, cdp, chrome, mport, gport, key)
    _gateway_self_test(session, mport)


def after_deploy(session: PaidSession, app: Any, srv: Any, mid: str, run_dir: Path, *, check: SizeCheck | None) -> None:
    """Everything this run does once its machine is running (steps 2-7); test_real_paid_steps_cpu calls it at
    no cost with scripted SSH and account answers and check=None (the stand-ins cannot give the sizes)."""
    report_machine(session, app, mid)
    session.require_room(STEPS_MINUTES, "the generation and page steps")
    lan_ip = netinfo.detect_lan_ip() or "127.0.0.1"
    image_steps(session, app, srv.bound_port, app.gateway.bound_port, app.key_store.current_key(), lan_ip, mid, run_dir, check=check)
    no_self_test_files_on_vm(session, app, mid)


def _run(session: PaidSession, cfg: Any, email: str, run_dir: Path, gpu: str) -> None:
    app, srv = start_manager(cfg)
    session.attach(app)  # on any exit its machines are stopped through the manager's own stop path
    try:
        draft = PresetDraft(name="RT-b 生图", idle_minutes=IDLE_MINUTES, machines=[PresetMachineDraft(account=email, gpu=gpu, models=[MODEL])])
        mid = deploy_and_wait(session, app, srv.bound_port, draft)
        after_deploy(session, app, srv, mid, run_dir, check=check_size)
    finally:
        stop_manager(app, srv)


def main() -> int:
    if os.environ.get("ALLOW_REAL_P2_GPU") != "1":
        print("Refusing to spend compute units: set ALLOW_REAL_P2_GPU=1 (see the module docstring).", file=sys.stderr)
        return 2
    try:  # an unknown GPU or a ceiling above the approved one is refused here, before anything starts
        ceiling = approved_ceiling("P2_MAX_UNITS", APPROVED_UNITS)
        run_dir = fresh_run_dir("real-image-gpu")
        gpu = choose_gpu("P2_GPU", [MODEL], run_dir)
    except ValueError as exc:
        print(f"Refusing: {exc}", file=sys.stderr)
        return 2
    cfg = run_config(run_dir, gpu)
    say(f"[RT-b] {gpu.notice()}")
    email, cred_path = seed_keyring_account(cfg)
    try:
        with PaidSession("RT-b", cred_path, ceiling, account=email) as session:
            _run(session, cfg, email, run_dir, gpu.gpu)
    except RunStopped as stop:
        say(mask_account(f"[RT-b] STOPPED: {stop.reason} || {gpu.notice()}", email))
        return stop.code
    except KeyboardInterrupt:
        say(f"[RT-b] STOPPED: interrupted (Ctrl-C) || {gpu.notice()}")
        return 130
    except Exception as exc:  # noqa: BLE001 - reported as the first failure, after the release above
        say(mask_account("".join(traceback.format_exception(exc)), email))
        say(mask_account(f"[RT-b] FAILED FIRST: {gpu.failure(exc)} || {gpu.notice()}", email))
        return 1
    say(f"[RT-b] PASSED; outputs in {run_dir} || {gpu.notice()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
