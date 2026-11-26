"""Main entry point for the Colab VM agent (stdlib only, single-instance flock)."""

from __future__ import annotations

import fcntl
import os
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
    STATUS_FILENAME,
)
from agent.resources import CpuSampler, query_nvidia_smi, run_preflight, sample_disk, sample_resources
from agent.status import StatusStore
from agent.watchdog import Watchdog, init_idle_minutes_file, read_idle_minutes, release_loop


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
) -> int:
    """Full VM agent lifecycle: lock -> preflight -> deploy -> heartbeat/watchdog -> unassign."""
    plan_p = Path(plan_path)
    base_dir = agent_dir or plan_p.parent
    log_path = base_dir / AGENT_LOG_FILENAME
    lock_fp = acquire_lock(base_dir / LOCK_FILENAME)
    if lock_fp is None:
        _append_log(log_path, "另一个 agent 实例正在运行（agent.lock 已被占用），本次立即退出", clock_fn)
        return 0

    stop = stop_event or threading.Event()
    log = lambda msg: _append_log(log_path, msg, clock_fn)
    hb_thread: threading.Thread | None = None
    unassign_thread: threading.Thread | None = None
    engines: dict[str, Engine] = {}
    procs: dict[str, Any] = {}
    plan: MachinePlan | None = None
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
        init_idle_minutes_file(idle_file, plan.idle_minutes)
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
            idle_minutes=read_idle_minutes(idle_file, plan.idle_minutes),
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
                cur_idle_min = read_idle_minutes(idle_file, plan.idle_minutes)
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
        stop.set()
        if hb_thread is not None:
            hb_thread.join(timeout=2.0)
        if unassign_thread is not None:
            unassign_thread.join(timeout=2.0)
        if plan is not None:
            for inst in plan.instances:
                proc = procs.pop(inst.entry_id, None)
                if proc is not None and inst.engine in engines:
                    engines[inst.engine].stop(inst, proc, log)
        lock_fp.close()


def main(plan_path: str = f"{AGENT_DIR}/{PLAN_FILENAME}") -> int:
    return run_agent(plan_path)
