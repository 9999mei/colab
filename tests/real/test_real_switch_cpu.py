"""RT-s: 更换模型's VM side on a real Colab CPU runtime (paid; NOT run by the gate).

What only a real kernel shows (risks R1 and R2 of the switch's plan): the agent runs inside the notebook kernel
(`colab exec` of agent/launch.py), so a switch depends on the agent's return ending that cell, on the next launch
running in the same kernel instead of queueing behind it, and on that launch importing the newly uploaded agent
code instead of the kernel's cached modules. The manager's own steps around them (the page's API, the record,
the routes, the bootstrap on the open connection) run at no cost in tests.real.test_real_takeover_steps_cpu, which
must pass first:

    python3 -m unittest -v tests.real.test_real_takeover_steps_cpu

Run (spends compute units; hard ceiling 0.3, approved for this run):

    ALLOW_REAL_SWITCH_CPU=1 python3 -m tests.real.test_real_switch_cpu

    ALLOW_REAL_SWITCH_CPU=1  required: without it the run refuses (exit 2) and touches nothing
    SWITCH_MAX_UNITS=<n>     optional: a lower ceiling (above 0, at most 0.3)

What it does, in order, with the manager's own VM functions (manager/vm.py, manager/colab_cmd.py), idle release 0
and no downloads:
  1. Refuses unless the account has no assignment (paid.PaidSession, told of this run's own allocation first, so
     its exit waits for that `colab new` and keeps the account empty for the long window); allocates one CPU
     runtime and opens its SSH connection.
  2. Deployment A: an agent package that also knows the tree-probe stand-in engine (tests/real/tree_probe_engine.py)
     and a plan with one such instance: the real agent starts a real instance process tree (a main process in a
     group of its own and a worker it started) and becomes ready; the run counts both on the VM.
  3. B2's precondition: a second `colab exec` of the launch script while A's agent runs. Measured and logged: the
     kernel queues it behind the agent's cell (it runs only once that cell ends), or runs it beside it (it exits at
     once on the agent's lock).
  4. Asks A's agent to stop (vm.request_agent_stop); waits for phase "stopped" with no port or memory held; the
     process tree is gone (the process-group stop); R1: the `colab exec` of A ends by itself within 60 s.
  5. A queued second launch then runs and, finding the stop request naming its plan's deployment, starts nothing:
     its line is in the agent log and the status file is still A's "stopped", unchanged.
  6. The leftover step finds no agent holding the lock and clears A's directory (vm.clear_other_deployment).
  7. Deployment B, whose bundled agent differs from A's in one log line and whose plan fails its disk preflight
     deterministically (its agent stays in its failed loop): uploaded and launched in the same kernel; R1: its
     status appears (the launch did not queue behind A's cell); R2: its agent log carries B's line (the kernel's
     cached modules of A were not used).
  8. Asks B's agent to stop and waits for "stopped"; then the session releases the runtime and proves the account
     empty (paid.PaidSession).

Expected cost: about 15 minutes of one CPU runtime including the 300 s settle window (Colab bills a CPU runtime at
well under 0.1 units an hour; the run logs the rate it is billed), so about 0.03 units, under the 0.3 ceiling.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from manager import allocation, colab_cmd, colab_lib, vm
from manager.ssh_link import MachineSshTarget, PrecheckProof, SshLink
from tests.real import PROJECT_ROOT, make_isolated_config, say, seed_keyring_account
from tests.real import tree_probe_engine
from tests.real.paid import PaidSession, RunStopped, approved_ceiling, fresh_run_dir, mask_account
from tests.real.test_real_cpu import _cpu_test_plan

APPROVED_UNITS = 0.3
SHOW_S = 120.0  # an agent's first status, as the manager waits for it (manager/agent_launch.py AGENT_SHOW_S)
STOPPED_S = 120.0  # the manager's bound on an agent's stop (manager/switch.py SWITCH_STOP_WAIT_S)
CELL_END_S = 60.0
DUPLICATE_WATCH_S = 30.0  # a second launch run beside the agent exits on its lock within this
POLL_S = 5.0
B_LINE = "确定性失败[B 包]："  # deployment B's agent logs its preflight failure with this
LOCK_LINE = "另一个 agent 实例正在运行（agent.lock 已被占用）"  # agent/main.py: a launch beside a running agent
STOP_LINE = "停止请求指向本次部署 dep-rts-a：这次启动不运行"  # agent/main.py: a launch after A's stop


def _wait_status(session: PaidSession, ssh: SshLink, target: MachineSshTarget, dep: str, phase: str, within_s: float) -> Any:
    """The agent's status once it names `dep` in `phase`, within `within_s`."""
    t0, last = time.monotonic(), ""
    while True:
        try:
            st = vm.probe(ssh, target)
            last = f"{st.deployment_id} {st.phase} error={st.error}"
            if st.deployment_id == dep and st.phase == phase:
                session.log(f"{dep} {phase} after {time.monotonic() - t0:.0f}s (error={st.error})")
                return st
        except Exception as exc:  # noqa: BLE001 - no status file yet; reported if it lasts
            last = f"{type(exc).__name__}: {exc}"
        if time.monotonic() - t0 > within_s:
            raise AssertionError(f"{dep} not {phase} within {within_s:.0f}s; last: {last}")
        time.sleep(POLL_S)  # polling the VM's status file until the agent moves


def _launch(cfg: Any, cred: Path, sessions: Path, session_name: str, log: Path) -> subprocess.Popen[Any]:
    return colab_cmd.start_exec(cfg.colab_bin, cred, sessions, session_name=session_name,
                                script_path=PROJECT_ROOT / "agent" / "launch.py", log_path=log)


def _patched_copy(run_dir: Path, name: str, rel: str, original: str, replacement: str) -> Path:
    """A copy of the agent package with `original` in its file `rel` replaced once."""
    pkg = run_dir / name
    shutil.copytree(PROJECT_ROOT / "agent", pkg, ignore=shutil.ignore_patterns("__pycache__"))
    path = pkg / rel
    text = path.read_text(encoding="utf-8")
    assert text.count(original) == 1, f"agent/{rel} changed: update the patch of {name}"
    path.write_text(text.replace(original, replacement), encoding="utf-8")
    return pkg


def agent_a(run_dir: Path) -> Path:
    """The agent package with the tree-probe engine (tests/real/tree_probe_engine.py) known to get_engine."""
    original = "        from agent.engines import comfy as _comfy  # noqa: F401\n"
    pkg = _patched_copy(run_dir, "agent-a", "engines/__init__.py", original, original + (
        "        from agent.engines import tree_probe as _tree_probe\n"
        "        register_engine(_tree_probe.TreeProbeEngine)\n"
    ))
    shutil.copyfile(Path(tree_probe_engine.__file__), pkg / "engines" / "tree_probe.py")
    return pkg


def agent_b(run_dir: Path) -> Path:
    """A copy of the agent package whose preflight failure is logged with B_LINE: the code a switch uploads."""
    return _patched_copy(run_dir, "agent-b", "main.py", 'log(f"确定性失败：{preflight_err}")',
                         f'log(f"{B_LINE}{{preflight_err}}")')


def _tree(ssh: SshLink, target: MachineSshTarget, dep: str) -> int:
    """How many processes of `dep`'s tree-probe instance run on the VM."""
    mark = tree_probe_engine.process_mark(dep)
    return sum(1 for line in ssh.run(target, "ps -eo args=", timeout=15.0).splitlines() if mark in line)


def _stop_and_end(session: PaidSession, ssh: SshLink, target: MachineSshTarget, dep: str, launch: subprocess.Popen[Any]) -> Any:
    vm.request_agent_stop(ssh, target, dep)
    st = _wait_status(session, ssh, target, dep, "stopped", STOPPED_S)
    if st.error:
        raise AssertionError(f"{dep} stopped with something still held: {st.error}")
    _ended(session, launch, f"R1: the colab exec of {dep}")
    return st


def _ended(session: PaidSession, launch: subprocess.Popen[Any], what: str) -> None:
    try:
        code = launch.wait(timeout=CELL_END_S)
    except subprocess.TimeoutExpired as exc:
        raise AssertionError(f"{what} did not end within {CELL_END_S:.0f}s") from exc
    session.log(f"{what} ended by itself (exit {code})")


def _duplicate_launch(session: PaidSession, ssh: SshLink, target: MachineSshTarget, dup: subprocess.Popen[Any]) -> bool:
    """B2's precondition, measured: True when the kernel queued the second launch behind the running agent's cell;
    False when it ran beside it and exited on the agent's lock."""
    t0 = time.monotonic()
    while dup.poll() is None and time.monotonic() - t0 < DUPLICATE_WATCH_S:
        time.sleep(POLL_S)  # polling the launch until it ends or the watch window passes
    log_text, _ = vm.read_log(ssh, target, "agent.log", offset=0)
    if dup.poll() is None:
        if LOCK_LINE in log_text:
            raise AssertionError("the second launch logged the lock line but its colab exec did not end")
        session.log(f"B2 precondition: a second colab exec while the agent runs is QUEUED behind its cell (still waiting after {DUPLICATE_WATCH_S:.0f}s)")
        return True
    if LOCK_LINE not in log_text:
        raise AssertionError(f"the second launch ended (exit {dup.returncode}) without reaching the agent; agent.log: {log_text[-800:]!r}")
    session.log(f"B2 precondition: a second colab exec while the agent runs RAN BESIDE it and exited on its lock (exit {dup.returncode})")
    return False


def _run(session: PaidSession, cfg: Any, run_dir: Path, email: str, cred: Path) -> None:
    sessions = cfg.account_sessions_path(email)
    name = "cm-rts-cpu-01"
    session.started_allocation(name)
    res = allocation.run_allocation(
        colab_bin=cfg.colab_bin, cred_path=cred, sessions_path=sessions, session_name=name, gpu=None, high_mem=False,
        cancel_event=threading.Event(), retry_interval_s=5.0, max_window_s=300.0,
    )
    if not res.ok or res.assignment is None:
        raise RunStopped(f"no CPU runtime assigned: {res.error}", 3)
    session.log(f"assigned {res.assignment.endpoint} ({res.assignment.accelerator})")
    ssh = SshLink()
    target = MachineSshTarget(machine_id="rts1", session_name=name, ssh_bin=cfg.ssh_bin, colab_bin=cfg.colab_bin,
                              cred_path=cred, sessions_path=sessions, master_socket=cfg.master_socket("rts1"))
    proof = PrecheckProof(local_record_exists=colab_lib.get_local_session(sessions, name) is not None,
                          server_has_endpoint=True, endpoint=res.assignment.endpoint, fresh_list=True)
    launches: list[subprocess.Popen[Any]] = []
    try:
        ssh.open_master(target, proof, timeout=60.0)
        vm.upload_bundle(ssh, target, agent_a(run_dir), tree_probe_engine.probe_plan("dep-rts-a", "rts1"))
        launches.append(_launch(cfg, cred, sessions, name, run_dir / "exec-a.log"))
        _wait_status(session, ssh, target, "dep-rts-a", "ready", SHOW_S + 60.0)
        if (n := _tree(ssh, target, "dep-rts-a")) != 2:
            raise AssertionError(f"A's instance runs {n} process(es) of its tree, expected its main process and its worker")
        session.log("A runs a real instance process tree (main process and worker)")

        launches.append(_launch(cfg, cred, sessions, name, run_dir / "exec-a2.log"))
        queued = _duplicate_launch(session, ssh, target, launches[-1])

        stopped = _stop_and_end(session, ssh, target, "dep-rts-a", launches[0])
        if (n := _tree(ssh, target, "dep-rts-a")) != 0:
            raise AssertionError(f"{n} process(es) of A's tree outlived the agent's stop")
        session.log("the agent's stop ended A's whole process tree")
        if queued:
            _ended(session, launches[1], "the queued second launch of A")
            log_text, _ = vm.read_log(ssh, target, "agent.log", offset=0)
            after = vm.probe(ssh, target)
            if STOP_LINE not in log_text or (after.deployment_id, after.phase, after.updated_at) != (
                "dep-rts-a", "stopped", stopped.updated_at
            ):
                raise AssertionError(
                    f"B2: the queued launch after A's stop: status {after.deployment_id} {after.phase} "
                    f"{after.updated_at} (stopped at {stopped.updated_at}); agent.log: {log_text[-800:]!r}"
                )
            session.log("B2: the queued launch found A's stop request and started nothing")

        cleared = vm.clear_other_deployment(ssh, target, "dep-rts-b")
        if cleared.result != "cleared":
            raise AssertionError(f"the leftover step after the stop: {cleared}")
        session.log(f"cleared A's directory: {list(cleared.removed)}")

        plan_b = _cpu_test_plan("dep-rts-b", "rts1", idle_minutes=0, disk_need_gib=999999.0)
        vm.upload_bundle(ssh, target, agent_b(run_dir), plan_b)
        launches.append(_launch(cfg, cred, sessions, name, run_dir / "exec-b.log"))
        _wait_status(session, ssh, target, "dep-rts-b", "failed", SHOW_S)  # R1: not queued behind A's cell
        log_text, _ = vm.read_log(ssh, target, "agent.log", offset=0)
        if B_LINE not in log_text:
            raise AssertionError(f"R2: B's agent did not run B's code; agent.log: {log_text[-800:]!r}")
        session.log("R2: B's agent ran the newly uploaded code in the same kernel")
        _stop_and_end(session, ssh, target, "dep-rts-b", launches[-1])
    finally:
        for proc in launches:
            if proc.poll() is None:
                proc.terminate()
        try:
            ssh.exit_master(target)
        except Exception as exc:  # noqa: BLE001 - the session releases the runtime regardless
            session.log(f"closing the SSH connection: {exc}")
        target.master_socket.unlink(missing_ok=True)


def main() -> int:
    if os.environ.get("ALLOW_REAL_SWITCH_CPU") != "1":
        print("Refusing to spend compute units: set ALLOW_REAL_SWITCH_CPU=1 (see the module docstring).", file=sys.stderr)
        return 2
    try:
        ceiling = approved_ceiling("SWITCH_MAX_UNITS", APPROVED_UNITS)
    except ValueError as exc:
        print(f"Refusing: {exc}", file=sys.stderr)
        return 2
    run_dir = fresh_run_dir("real-switch-cpu")
    cfg = make_isolated_config(run_dir)
    email, cred = seed_keyring_account(cfg)
    try:
        with PaidSession("RT-s", cred, ceiling, account=email) as session:
            _run(session, cfg, run_dir, email, cred)
    except RunStopped as stop:
        say(mask_account(f"[RT-s] STOPPED: {stop.reason}", email))
        return stop.code
    except KeyboardInterrupt:
        say("[RT-s] STOPPED: interrupted (Ctrl-C)")
        return 130
    except Exception as exc:  # noqa: BLE001 - reported as the first failure, after the release above
        say(mask_account("".join(traceback.format_exception(exc)), email))
        say(mask_account(f"[RT-s] FAILED FIRST: {exc}", email))
        return 1
    say(f"[RT-s] PASSED; outputs in {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
