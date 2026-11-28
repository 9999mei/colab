"""Main entry point for the Colab VM agent (stdlib only, single-instance flock)."""

from __future__ import annotations

import fcntl
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable, IO

from agent.engines import DeterministicFailure, Engine, get_engine
from agent.health import InstanceHealth
from agent.plan import InstancePlan, MachinePlan, PlanError, load_plan
from agent.proc_exit import describe_exit
from agent.protocol import (
    AGENT_DIR,
    AGENT_LOG_FILENAME,
    HEARTBEAT_INTERVAL_S,
    IDLE_MINUTES_FILENAME,
    LOCK_FILENAME,
    PLAN_FILENAME,
    RELEASE_AFTER_READY,
    STATUS_FILENAME,
    STOP_REQUEST_FILENAME,
)
from agent.resources import (
    NVIDIA_SMI_TIMEOUT_S,
    CpuSampler,
    query_nvidia_smi,
    run_preflight,
    sample_disk,
    sample_resources,
)
from agent.status import StatusStore
from agent.watchdog import (
    Watchdog,
    init_idle_minutes_file,
    read_idle_minutes,
    release_loop,
    write_idle_minutes_file,
)

# After a stop request: how long the instance ports and the GPU get to fall silent once the instances were
# ended (the kernel closes a dead process's sockets at once; the driver frees its memory shortly after), and
# the GPU memory still in use that counts as free (as for a take-over, manager/takeover.py).
STOP_SETTLE_S = 10.0
STOPPED_MAX_VRAM_USED_GIB = 1.0
# At the end the heartbeat thread is waited for this long: one inside nvidia-smi returns within its timeout and
# writes its last heartbeat then, which must come before "stopped" and before the lock is released.
HEARTBEAT_JOIN_S = NVIDIA_SMI_TIMEOUT_S + 5.0


def acquire_lock(lock_path: Path) -> IO[str] | None:
    """Acquire non-blocking exclusive flock on agent.lock. Return open handle or None if held."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fp = open(lock_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close()
        return None
    fp.seek(0)
    fp.truncate()
    fp.write(f"{os.getpid()}\n")
    fp.flush()
    return fp


def _append_log(log_path: Path, message: str, clock_fn: Callable[[], float] = time.time) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%H:%M:%S", time.localtime(clock_fn()))
    line = f"[{ts}] {message}\n"
    with open(log_path, "a", encoding="utf-8") as fp:
        fp.write(line)


def _default_run(cmd: list[str], *, env_extra: dict[str, str] | None = None, log_path: Path) -> None:
    env = dict(os.environ, **(env_extra or {}))
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env
    )
    assert proc.stdout is not None
    with open(log_path, "a", encoding="utf-8") as fp:
        for line in proc.stdout:
            fp.write("    " + line)
            fp.flush()
    if proc.wait() != 0:
        raise RuntimeError(f"command failed (exit {proc.returncode}): {' '.join(cmd)}")


def _port_answers(port: int) -> bool:
    """True when something accepts a connection on 127.0.0.1:port."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


def read_stop_request(path: Path) -> str | None:
    """The deployment id a stop request names, or None when there is none."""
    try:
        return path.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def _planned_deployment(plan_p: Path) -> str | None:
    """The deployment the plan names, or None when there is no valid plan."""
    try:
        return load_plan(plan_p).deployment_id
    except PlanError:
        return None


def _file_identity(path: Path) -> tuple[int, int, int] | None:
    """What tells this version of a file from any later one written over it (inode, mtime, size)."""
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def arm_idle_release(
    idle_file: Path, minutes: int, written: tuple[int, int, int] | None, log_fn: Callable[[str], None]
) -> None:
    """release_policy after_ready, once every instance is ready: put the plan's idle minutes in force, unless the
    idle-minutes file is no longer the one this agent wrote at its start (`written`): then the manager wrote the
    user's own choice there meanwhile, and it stays."""
    if written is None or _file_identity(idle_file) != written:
        log_fn(f"全部实例已就绪：空闲释放已在部署期间改为 {read_idle_minutes(idle_file, minutes)} 分钟，保留该设置")
        return
    write_idle_minutes_file(idle_file, minutes)
    log_fn(f"全部实例已就绪：空闲释放 {minutes} 分钟开始生效（此前不自动释放）")


def stopped_error(
    plan: MachinePlan,
    *,
    port_answers_fn: Callable[[int], bool],
    vram_fn: Callable[[], tuple[float, float]],
    clock_fn: Callable[[], float],
    sleep_fn: Callable[[float], None],
) -> str | None:
    """After the instances were ended: what still answers on an instance port or holds GPU memory once
    STOP_SETTLE_S have passed, or None when everything fell silent (the machine can take another deployment)."""
    give_up_at = clock_fn() + STOP_SETTLE_S
    while True:
        held = [f"端口 {i.port}（{i.entry_id}）仍有服务应答" for i in plan.instances if port_answers_fn(i.port)]
        if not plan.is_cpu:
            try:
                used_gib, _total = vram_fn()
            except Exception as exc:  # noqa: BLE001 - reported: nothing says the GPU is free
                held.append(f"无法读取显存占用：{exc}")
            else:
                if used_gib > STOPPED_MAX_VRAM_USED_GIB:
                    held.append(f"显存仍占用 {used_gib:.1f} GiB（>{STOPPED_MAX_VRAM_USED_GIB:g} GiB）")
        if not held or clock_fn() >= give_up_at:
            return "；".join(held) or None
        sleep_fn(1.0)


def _default_unassign() -> None:
    from google.colab import runtime  # type: ignore[import-not-found]

    runtime.unassign()


def _set_step(doc: dict[str, Any], key: str, step_state: str, progress: str | None = None) -> None:
    for item in doc["steps"]:
        if item["key"] == key:
            item["state"] = step_state
            item["progress"] = progress
            return


def _set_instance(doc: dict[str, Any], entry_id: str, **fields: Any) -> None:
    for item in doc["instances"]:
        if item["entry_id"] == entry_id:
            item.update(fields)
            return


def _build_initial_steps(
    plan: MachinePlan,
    engine_factory: Callable[[str], Engine],
    engines: dict[str, Engine] | None = None,
) -> list[dict[str, Any]]:
    by_engine: dict[str, list[InstancePlan]] = {}
    engine_order: list[str] = []
    for inst in plan.instances:
        if inst.engine not in by_engine:
            by_engine[inst.engine] = []
            engine_order.append(inst.engine)
        by_engine[inst.engine].append(inst)
    steps: list[dict[str, Any]] = []
    for eng_name in engine_order:
        eng = engines[eng_name] if (engines is not None and eng_name in engines) else engine_factory(eng_name)
        steps.extend(eng.steps(by_engine[eng_name]))
    return steps


def deploy_instances(
    plan: MachinePlan,
    *,
    agent_dir: Path,
    status: StatusStore,
    deploy_started_at: float | None = None,
    engine_factory: Callable[[str], Engine] = get_engine,
    engines: dict[str, Engine] | None = None,
    run_fn: Callable[..., None] | None = None,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.time,
    log_fn: Callable[[str], None] = lambda _m: None,
) -> dict[str, Any]:
    """Install engines once, download/convert weights, then start & smoke instances sequentially."""
    started_at = clock_fn() if deploy_started_at is None else float(deploy_started_at)
    deadline = started_at + plan.deploy_deadline_s
    log_path = agent_dir / AGENT_LOG_FILENAME
    exec_run = run_fn or (lambda cmd, env_extra=None: _default_run(cmd, env_extra=env_extra, log_path=log_path))

    eng_map: dict[str, Engine] = {} if engines is None else engines
    by_engine: dict[str, list[InstancePlan]] = {}
    engine_order: list[str] = []
    for inst in plan.instances:
        if inst.engine not in eng_map:
            eng_map[inst.engine] = engine_factory(inst.engine)
        if inst.engine not in by_engine:
            by_engine[inst.engine] = []
            engine_order.append(inst.engine)
        by_engine[inst.engine].append(inst)

    step_keys = {s["key"] for s in status.snapshot()["steps"]}

    def _progress_cb(step_key: str) -> Callable[[str | None], None]:
        def _cb(text: str | None) -> None:
            status.update(lambda st, k=step_key, t=text: _set_step(st, k, "current", progress=t))

        return _cb

    # 1. Install each unique engine once (Decision #13 reuse handled inside engine).
    for eng_name in engine_order:
        eng = eng_map[eng_name]
        step_key = f"install:{eng_name}"
        status.update(lambda st, k=step_key: _set_step(st, k, "current"))
        try:
            eng.install_for(by_engine[eng_name], exec_run, log_fn, _progress_cb(step_key))
        except Exception:
            status.update(lambda st, k=step_key: _set_step(st, k, "failed"))
            raise
        status.update(lambda st, k=step_key: _set_step(st, k, "done"))

    # 2. Download each instance sequentially.
    model_dirs: dict[str, Path] = {}
    for inst in plan.instances:
        eng = eng_map[inst.engine]
        step_key = f"download:{inst.entry_id}"
        status.update(
            lambda st, k=step_key, eid=inst.entry_id: (
                _set_step(st, k, "current"),
                _set_instance(st, eid, state="downloading"),
            )
        )
        try:
            model_dirs[inst.entry_id] = eng.download_for(
                inst, exec_run, log_fn, _progress_cb(step_key)
            )
        except Exception as exc:
            status.update(
                lambda st, k=step_key, eid=inst.entry_id, err=str(exc): (
                    _set_step(st, k, "failed"),
                    _set_instance(st, eid, state="failed", error=err),
                )
            )
            raise
        status.update(lambda st, k=step_key: _set_step(st, k, "done"))

    # 3. Optional weight conversion step (only for instances declaring convert:<entry_id>).
    for inst in plan.instances:
        convert_key = f"convert:{inst.entry_id}"
        if convert_key not in step_keys:
            continue
        eng = eng_map[inst.engine]
        status.update(lambda st, k=convert_key: _set_step(st, k, "current"))
        try:
            eng.convert(
                inst, model_dirs[inst.entry_id], exec_run, log_fn, _progress_cb(convert_key)
            )
        except Exception as exc:
            status.update(
                lambda st, k=convert_key, eid=inst.entry_id, err=str(exc): (
                    _set_step(st, k, "failed"),
                    _set_instance(st, eid, state="failed", error=err),
                )
            )
            raise
        status.update(lambda st, k=convert_key: _set_step(st, k, "done"))

    # 4. Start (or reuse healthy) each instance sequentially, then run optional smoke BEFORE ready.
    procs: dict[str, Any] = {}
    for inst in plan.instances:
        eng = eng_map[inst.engine]
        start_key = f"start:{inst.entry_id}"
        smoke_key = f"smoke:{inst.entry_id}"
        eng_log = agent_dir / f"{inst.entry_id}.log"
        reused = False
        status.update(
            lambda st, k=start_key, eid=inst.entry_id: (
                _set_step(st, k, "current"),
                _set_instance(st, eid, state="starting"),
            )
        )
        try:
            reused = eng.can_reuse(inst, log_fn)
            if not reused:
                if clock_fn() > deadline:
                    raise TimeoutError(f"实例 {inst.entry_id} 在部署截止时间内未就绪")
                proc = eng.start(inst, model_dirs[inst.entry_id], eng_log, popen_fn)
                eng.record_group(proc)
                procs[inst.entry_id] = proc
                while eng.probe_health(inst) is not None:
                    if proc.poll() is not None:
                        raise RuntimeError(
                            f"实例 {inst.entry_id} 进程提前退出（{describe_exit(proc.returncode)}）"
                        )
                    if clock_fn() > deadline:
                        raise TimeoutError(f"实例 {inst.entry_id} 在部署截止时间内未就绪")
                    sleep_fn(5.0)
        except Exception as exc:
            eng.stop(inst, procs.pop(inst.entry_id, None), log_fn)
            status.update(
                lambda st, k=start_key, eid=inst.entry_id, err=str(exc): (
                    _set_step(st, k, "failed"),
                    _set_instance(st, eid, state="failed", error=err),
                )
            )
            raise
        status.update(lambda st, k=start_key: _set_step(st, k, "done"))

        if smoke_key in step_keys:
            status.update(lambda st, k=smoke_key: _set_step(st, k, "current"))
            remaining = max(1.0, deadline - clock_fn())
            cfg_timeout = (
                inst.entry.get("engine_args", {}).get("smoke", {}).get("timeout_s")
            )
            eff_timeout = (
                min(float(cfg_timeout), remaining)
                if isinstance(cfg_timeout, (int, float)) and not isinstance(cfg_timeout, bool)
                else remaining
            )
            try:
                eng.smoke(
                    inst,
                    model_dirs[inst.entry_id],
                    log_fn,
                    _progress_cb(smoke_key),
                    timeout_s=eff_timeout,
                    log_path=eng_log,
                    reused=reused,
                )
            except Exception as exc:
                # N2: release broken process immediately so it does not hold GPU VRAM during grace.
                eng.stop(inst, procs.pop(inst.entry_id, None), log_fn)
                status.update(
                    lambda st, k=smoke_key, eid=inst.entry_id, err=str(exc): (
                        _set_step(st, k, "failed"),
                        _set_instance(st, eid, state="failed", error=err),
                    )
                )
                raise
            status.update(lambda st, k=smoke_key: _set_step(st, k, "done"))

        status.update(lambda st, eid=inst.entry_id: _set_instance(st, eid, state="ready"))

    status.update(lambda st: st.__setitem__("phase", "ready"))
    log_fn("READY")
    return procs


def run_agent(
    plan_path: str | Path,
    *,
    agent_dir: Path | None = None,
    engine_factory: Callable[[str], Engine] = get_engine,
    vram_fn: Callable[[], tuple[float, float]] = query_nvidia_smi,
    disk_fn: Callable[[], tuple[float, float, float]] = lambda: sample_disk("/content"),
    resources_fn: Callable[[], dict[str, Any]] | None = None,
    unassign_fn: Callable[[], None] = _default_unassign,
    run_fn: Callable[..., None] | None = None,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    clock_fn: Callable[[], float] = time.time,
    sleep_fn: Callable[[float], None] = time.sleep,
    stop_event: threading.Event | None = None,
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S,
    port_answers_fn: Callable[[int], bool] = _port_answers,
) -> int:
    """Full VM agent lifecycle: lock -> preflight -> deploy -> heartbeat/watchdog -> unassign.

    A stop request naming this deployment (STOP_REQUEST_FILENAME), seen by the heartbeat while the deployment is
    ready or failed and no self-release has begun, ends the agent without releasing the machine: every
    instance is ended, the lock is released, and only then phase "stopped" is written, so a manager that
    sees it finds no agent holding the lock. A launch that finds a stop request naming its plan's deployment
    returns at once, taking no lock and writing no state (only a log line): it is a launch the kernel queued
    behind the agent that request stopped.

    release_policy after_ready (更换模型): the idle-minutes file starts at 0, so nothing releases the machine of
    any kind while the deployment is not ready (it failed, or is still deploying); once every instance is
    ready the agent writes the plan's idle minutes there (arm_idle_release)."""
    plan_p = Path(plan_path)
    base_dir = agent_dir or plan_p.parent
    log_path = base_dir / AGENT_LOG_FILENAME
    stop_file = base_dir / STOP_REQUEST_FILENAME
    requested = read_stop_request(stop_file)
    if requested is not None and requested == _planned_deployment(plan_p):
        _append_log(log_path, f"停止请求指向本次部署 {requested}：这次启动不运行（未取锁，未写状态）", clock_fn)
        return 0
    lock_fp = acquire_lock(base_dir / LOCK_FILENAME)
    if lock_fp is None:
        _append_log(log_path, "另一个 agent 实例正在运行（agent.lock 已被占用），本次立即退出", clock_fn)
        return 0

    stop = stop_event or threading.Event()
    stop_requested = threading.Event()
    log = lambda msg: _append_log(log_path, msg, clock_fn)
    hb_thread: threading.Thread | None = None
    unassign_thread: threading.Thread | None = None
    engines: dict[str, Engine] = {}
    procs: dict[str, Any] = {}
    plan: MachinePlan | None = None
    status: StatusStore | None = None
    try:
        try:
            plan = load_plan(plan_p)
        except PlanError as exc:
            log(f"确定性失败（plan.json 无效）：{exc}")
            err_status = StatusStore(
                base_dir / STATUS_FILENAME,
                deployment_id="invalid-plan",
                steps=[],
                instances=[],
                idle_minutes=0,
                clock_fn=clock_fn,
            )
            err_status.update(
                lambda st: st.update(
                    {"phase": "failed", "error": str(exc), "deterministic": True}
                )
            )
            return 1

        for inst in plan.instances:
            if inst.engine not in engines:
                engines[inst.engine] = engine_factory(inst.engine)

        idle_file = base_dir / IDLE_MINUTES_FILENAME
        after_ready = plan.release_policy == RELEASE_AFTER_READY
        # What the watchdog reads when the file cannot be read: 0 until an after_ready deployment is ready.
        idle_default = [0 if after_ready else plan.idle_minutes]
        start_minutes = init_idle_minutes_file(idle_file, idle_default[0])
        # an after_ready file that already holds minutes (an earlier agent of this deployment armed it) stays
        unarmed = _file_identity(idle_file) if after_ready and start_minutes == 0 else None
        steps = _build_initial_steps(plan, engine_factory, engines=engines)
        init_instances = [
            {
                "entry_id": inst.entry_id,
                "port": inst.port,
                "state": "pending",
                "error": None,
                "busy": False,
                "activity": None,
                "view": None,
            }
            for inst in plan.instances
        ]
        status = StatusStore(
            base_dir / STATUS_FILENAME,
            deployment_id=plan.deployment_id,
            steps=steps,
            instances=init_instances,
            idle_minutes=read_idle_minutes(idle_file, idle_default[0]),
            clock_fn=clock_fn,
        )
        deploy_started_at = clock_fn()
        watchdog = Watchdog(deploy_started_at=deploy_started_at)
        release_started = threading.Event()
        effective_vram_fn = (lambda: (0.0, 0.0)) if plan.is_cpu else vram_fn
        cpu_sampler = CpuSampler(sleep_fn=sleep_fn)
        sample_res = resources_fn or (
            lambda: sample_resources(
                vram_fn=effective_vram_fn,
                cpu_sampler=cpu_sampler,
                clock_fn=clock_fn,
            )
        )

        def _trigger_release(reason: str) -> None:
            if release_started.is_set():
                return
            release_started.set()
            log(f"触发自我释放：{reason}")
            status.update(
                lambda st: st.update({"phase": "releasing", "release_reason": reason})
            )

            def _worker() -> None:
                def _on_err(exc: Exception) -> None:
                    log(f"unassign 失败（60 秒后重试）：{exc}")
                    status.update(lambda st: st.__setitem__("release_error", str(exc)))

                release_loop(
                    unassign_fn,
                    on_error=_on_err,
                    sleep_fn=sleep_fn,
                    stop_event=stop,
                )

            nonlocal unassign_thread
            unassign_thread = threading.Thread(target=_worker, daemon=True, name="agent-unassign")
            unassign_thread.start()

        def _heartbeat_loop() -> None:
            while not stop.is_set():
                res = None
                try:
                    res = sample_res()
                except Exception as exc:  # noqa: BLE001
                    log(f"采样资源失败：{exc}")
                snap = status.snapshot()
                cur_idle_min = read_idle_minutes(idle_file, idle_default[0])
                inst_states = snap["instances"]
                all_ready = all(i["state"] == "ready" for i in inst_states)
                any_busy = any(bool(i["busy"]) for i in inst_states)
                any_failed = any(i["state"] == "failed" for i in inst_states)
                decision = watchdog.decide(
                    now=clock_fn(),
                    idle_minutes=cur_idle_min,
                    deploy_deadline_s=plan.deploy_deadline_s,
                    phase=snap["phase"],
                    all_ready=all_ready,
                    any_busy=any_busy,
                    any_failed=any_failed,
                    deterministic_failure=bool(snap["deterministic"]),
                )
                status.heartbeat(resources=res, idle=decision.idle_view)
                if decision.should_release and decision.reason:
                    _trigger_release(decision.reason)
                if (
                    snap["phase"] in ("ready", "failed")
                    and not release_started.is_set()
                    and read_stop_request(stop_file) == plan.deployment_id
                ):
                    log("收到停止请求：结束本次部署的实例后退出（不释放机器）")
                    stop_requested.set()
                    stop.set()
                stop.wait(heartbeat_interval_s)

        hb_thread = threading.Thread(target=_heartbeat_loop, daemon=True, name="agent-heartbeat")
        hb_thread.start()

        # Preflight disk first, then GPU VRAM (wrapped as deterministic failure; CPU plans skip VRAM).
        preflight_err = run_preflight(plan, disk_fn=disk_fn, vram_fn=vram_fn)
        if preflight_err is not None:
            log(f"确定性失败：{preflight_err}")
            status.update(
                lambda st: st.update(
                    {"phase": "failed", "error": preflight_err, "deterministic": True}
                )
            )
            # Stay alive so watchdog waits 30s grace (if N>0) and triggers unassign.
            while not stop.is_set():
                sleep_fn(heartbeat_interval_s)
            return 1

        try:
            procs = deploy_instances(
                plan,
                agent_dir=base_dir,
                status=status,
                deploy_started_at=deploy_started_at,
                engine_factory=engine_factory,
                engines=engines,
                run_fn=run_fn,
                popen_fn=popen_fn,
                sleep_fn=sleep_fn,
                clock_fn=clock_fn,
                log_fn=log,
            )
        except DeterministicFailure as exc:
            log(f"确定性失败：{exc}")
            status.update(
                lambda st: st.update(
                    {"phase": "failed", "error": str(exc), "deterministic": True}
                )
            )
            while not stop.is_set():
                sleep_fn(heartbeat_interval_s)
            return 1
        except Exception as exc:  # noqa: BLE001
            log(f"部署失败：{exc}")
            status.update(
                lambda st: st.update(
                    {"phase": "failed", "error": str(exc), "deterministic": False}
                )
            )
            while not stop.is_set():
                sleep_fn(heartbeat_interval_s)
            return 1

        if after_ready and unarmed is not None:
            arm_idle_release(idle_file, plan.idle_minutes, unarmed, log)
        idle_default[0] = plan.idle_minutes
        failed_logged: set[str] = set()
        ready_at = clock_fn()
        health = {inst.entry_id: InstanceHealth(inst.entry_id, answered_at=ready_at) for inst in plan.instances}
        while not stop.is_set():
            for inst in plan.instances:
                eng = engines[inst.engine]
                proc = procs.get(inst.entry_id)  # None for an instance reused from an earlier start
                verdict = health[inst.entry_id].observe(
                    now=clock_fn(),
                    exit_code=None if proc is None else proc.poll(),
                    probe=lambda eng=eng, inst=inst: eng.probe_health(inst),
                )
                if verdict.note is not None:
                    log(verdict.note)
                if verdict.failed is not None:
                    err = verdict.failed
                    if inst.entry_id not in failed_logged:
                        log(err)
                        failed_logged.add(inst.entry_id)
                    status.update(
                        lambda st, eid=inst.entry_id, e=err: (
                            _set_instance(st, eid, state="failed", error=e, busy=False),
                            st.update({"phase": "failed", "error": e}),
                        )
                    )
                elif verdict.answered:
                    try:
                        m = eng.measure(inst)
                        if m.get("failed"):
                            err = str(m.get("error") or f"实例 {inst.entry_id} 运行异常")
                            if inst.entry_id not in failed_logged:
                                log(err)
                                failed_logged.add(inst.entry_id)
                            status.update(
                                lambda st, eid=inst.entry_id, m=m, e=err: (
                                    _set_instance(
                                        st,
                                        eid,
                                        state="failed",
                                        error=e,
                                        busy=False,
                                        activity=m.get("activity"),
                                        view=m.get("view"),
                                    ),
                                    st.update({"phase": "failed", "error": e}),
                                )
                            )
                        else:
                            failed_logged.discard(inst.entry_id)
                            status.update(
                                lambda st, eid=inst.entry_id, m=m: _set_instance(
                                    st,
                                    eid,
                                    busy=bool(m.get("busy", False)),
                                    activity=m.get("activity"),
                                    view=m.get("view"),
                                )
                            )
                    except Exception as exc:  # noqa: BLE001
                        log(f"采集 {inst.entry_id} 指标失败：{exc}")
            sleep_fn(heartbeat_interval_s)
        return 0
    finally:
        error = None
        try:
            stop.set()
            if hb_thread is not None:
                hb_thread.join(timeout=HEARTBEAT_JOIN_S)
                if hb_thread.is_alive():
                    log(f"心跳线程 {HEARTBEAT_JOIN_S:.0f} 秒内未结束")
            if unassign_thread is not None:
                unassign_thread.join(timeout=2.0)
            if plan is not None:
                for inst in plan.instances:
                    proc = procs.pop(inst.entry_id, None)
                    if proc is not None and inst.engine in engines:
                        engines[inst.engine].stop(inst, proc, log)
            if stop_requested.is_set() and plan is not None:
                error = stopped_error(
                    plan, port_answers_fn=port_answers_fn, vram_fn=vram_fn, clock_fn=clock_fn, sleep_fn=sleep_fn
                )
        except Exception as exc:  # noqa: BLE001 - on a stop request it is "stopped"'s error: nothing says the instances ended
            if not stop_requested.is_set():
                raise
            error = f"结束实例时出错：{exc}"
        finally:
            lock_fp.close()  # whatever happened above: the kernel outlives this function and would hold it
        if stop_requested.is_set() and status is not None:
            log(f"已按停止请求结束：{error}" if error else "已按停止请求结束，实例端口与显存均已空闲")
            status.update(lambda st: (
                st.update({"phase": "stopped", "error": error}),
                [i.update({"state": "stopped", "busy": False}) for i in st["instances"]],
            ))


def main(plan_path: str = f"{AGENT_DIR}/{PLAN_FILENAME}") -> int:
    return run_agent(plan_path)
