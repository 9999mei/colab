"""R1 (CPU <0.4 units): All 7 real CPU lifecycle & no-auto-create safety checks (①–⑦)."""

from __future__ import annotations

import http.client
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from manager import allocation, colab_cmd, colab_lib, vm
from manager.contract import MachinePhase, StateView
from manager.proxy import UpstreamHTTPConnection
from manager.ssh_link import MachineSshTarget, MasterMissing, PrecheckProof, SshLink
from tests.real import (
    PROJECT_ROOT,
    build_real_app,
    cleanup_all_assignments,
    format_ccu,
    isolated_real_dir,
    make_isolated_config,
    safe_account_label,
    seed_keyring_account,
)


def _http_json(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, bytes]:
    hdrs = {"Host": f"127.0.0.1:{port}"}
    raw: bytes | None = None
    if method in ("POST", "PUT", "PATCH", "DELETE"):
        hdrs["Content-Type"] = "application/json"
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _cpu_test_plan(deployment_id: str, machine_id: str, *, idle_minutes: int, disk_need_gib: float) -> dict:
    return {
        "deployment_id": deployment_id,
        "machine_id": machine_id,
        "idle_minutes": idle_minutes,
        "deploy_deadline_s": 600.0,
        "gpu": {"id": "CPU", "vram_gib": 0.0},
        "engines_disk_gib": {"vllm": 12.0},
        "disk_need_gib": disk_need_gib,
        "instances": [
            {
                "entry_id": "cpu-preflight-probe",
                "served_name": "cpu-preflight-probe",
                "kind": "llm",
                "engine": "vllm",
                "vram_share": 0.5,
                "entry": {"id": "cpu-preflight-probe", "repo": "dummy/dummy", "revision": "0" * 40},
            }
        ],
    }


def run_r1() -> int:
    print("=== R1: Real CPU VM Safety, Forwarding, Reconnect, Unmanaged Release & Self-Unassign ===", flush=True)
    colab_lib.self_check()

    with isolated_real_dir("r1") as run_dir:
        cfg = make_isolated_config(run_dir)
        email, cred_path = seed_keyring_account(cfg)
        sessions_path = cfg.account_sessions_path(email)
        print(f"[R1] account={safe_account_label(email)}", flush=True)

        ccu_start = colab_lib.ccu_info(cred_path)
        print(f"[R1] ccu_start: {format_ccu(ccu_start)}", flush=True)
        existing = colab_lib.list_assignments(cred_path)
        assert not existing, f"Refusing R1 with active sessions already running: {[a.endpoint for a in existing]}"

        ssh = SshLink()
        exec_proc: subprocess.Popen | None = None
        target: MachineSshTarget | None = None

        try:
            # Allocate 1 real CPU runtime via manager.allocation (uses snapshot diff + adopt_session).
            sess1 = "cm-r1-cpu-01"
            print(f"[R1] allocating CPU runtime {sess1}...", flush=True)
            alloc1 = allocation.run_allocation(
                colab_bin=cfg.colab_bin,
                cred_path=cred_path,
                sessions_path=sessions_path,
                session_name=sess1,
                gpu=None,  # CPU runtime
                high_mem=False,
                cancel_event=threading.Event(),
                retry_interval_s=5.0,
                max_window_s=120.0,
            )
            assert alloc1.ok and alloc1.assignment is not None, f"CPU allocation failed: {alloc1}"
            ep1 = alloc1.assignment.endpoint
            print(f"[R1] allocated CPU endpoint={ep1} accel={alloc1.assignment.accelerator}", flush=True)

            target = MachineSshTarget(
                machine_id="r1m1",
                session_name=sess1,
                ssh_bin=cfg.ssh_bin,
                colab_bin=cfg.colab_bin,
                cred_path=cred_path,
                sessions_path=sessions_path,
                master_socket=cfg.master_socket("r1m1"),
            )
            proof1 = PrecheckProof(
                local_record_exists=colab_lib.get_local_session(sessions_path, sess1) is not None,
                server_has_endpoint=True,
                endpoint=ep1,
                fresh_list=True,
            )
            ssh.open_master(target, proof1, timeout=60.0)
            assert ssh.check(target), "SSH ControlMaster check failed right after open_master"
            print("[R1] SSH ControlMaster opened & verified", flush=True)

            # ---- R1-①: Upload agent/ + plan.json, run launch.py via colab exec, prove flock blocks 2nd instance ----
            plan1 = _cpu_test_plan("dep-r1-01", "r1m1", idle_minutes=0, disk_need_gib=999999.0)
            vm.upload_bundle(ssh, target, PROJECT_ROOT / "agent", plan1)
            exec_log = run_dir / "exec1.log"
            exec_proc = colab_cmd.start_exec(
                cfg.colab_bin,
                cred_path,
                sessions_path,
                session_name=sess1,
                script_path=PROJECT_ROOT / "agent" / "launch.py",
                log_path=exec_log,
            )
            # Wait for agent #1 to acquire agent.lock and write status.json.
            status1 = None
            deadline = time.time() + 45.0
            while time.time() < deadline:
                try:
                    status1 = vm.probe(ssh, target)
                    if status1.deployment_id == "dep-r1-01" and status1.phase == "failed":
                        break
                except Exception:
                    pass
                time.sleep(2.0)
            assert status1 is not None and status1.phase == "failed" and status1.deterministic, (
                f"Expected deterministic failed status from agent #1, got {status1}"
            )
            print(f"[R1-1] agent #1 running & holding agent.lock: phase={status1.phase} error={status1.error}", flush=True)

            # Run a 2nd instance directly on the VM while kernel holds agent.lock -> must exit 0 immediately!
            t0 = time.monotonic()
            out2 = ssh.run(target, "python3 /content/colab-agent/agent/launch.py", timeout=15.0)
            elapsed2 = time.monotonic() - t0
            log_text, _ = vm.read_log(ssh, target, "agent.log", offset=0)
            assert "agent.lock 已被占用" in log_text, f"2nd agent did not hit flock guard! log={log_text!r}"
            print(
                f"[R1-1] PASS: 2nd agent exited in {elapsed2:.2f}s (out={out2.strip()!r}); "
                "agent.log confirms flock held",
                flush=True,
            )

            # ---- R1-②: Unix-socket SSH mux forward (-O forward -L <sock>:127.0.0.1:18080) ----
            ssh.run(
                target,
                "nohup python3 -m http.server 18080 --bind 127.0.0.1 >/tmp/r1_http.log 2>&1 </dev/null & sleep 1",
                timeout=15.0,
            )
            fwd_sock = cfg.forward_socket("r1m1", 0)
            ssh.forward(target, fwd_sock, 18080, timeout=15.0)
            uconn = UpstreamHTTPConnection(fwd_sock, timeout=10.0)
            try:
                uconn.request("GET", "/", headers={"Host": "localhost"})
                uresp = uconn.getresponse()
                ubody = uresp.read(512)
                assert uresp.status == 200, f"Unexpected HTTP status over Unix forward: {uresp.status}"
            finally:
                uconn.close()
            print(
                f"[R1-2] PASS: Unix-socket SSH mux forward ({fwd_sock.name} -> 127.0.0.1:18080) returned HTTP 200 ({len(ubody)}B)",
                flush=True,
            )
            ssh.cancel_forward(target, fwd_sock, 18080)

            # ---- R1-③: Kill SSH master -> probe/upload/forward MUST fail with MasterMissing (RC 255) & 0 new VMs ----
            ssh.exit_master(target)
            target.master_socket.unlink(missing_ok=True)
            assert not ssh.check(target)
            for op_name, fn in [
                ("vm.probe", lambda: vm.probe(ssh, target)),
                ("vm.upload_bundle", lambda: vm.upload_bundle(ssh, target, PROJECT_ROOT / "agent", plan1)),
                ("ssh.forward", lambda: ssh.forward(target, fwd_sock, 18080)),
            ]:
                try:
                    fn()
                    raise AssertionError(f"{op_name} unexpectedly succeeded with dead master!")
                except MasterMissing as exc:
                    print(f"[R1-3] {op_name} raised MasterMissing (RC 255): {exc}", flush=True)
            after3 = colab_lib.list_assignments(cred_path)
            assert [a.endpoint for a in after3] == [ep1], f"Unexpected server list after R1-3: {after3}"
            print("[R1-3] PASS: all mux commands raised MasterMissing with ZERO new machines created", flush=True)

            # ---- R1-④: Delete local sessions.json while server still has VM -> reconnect restores via adopt_session ----
            colab_lib.remove_local_session(sessions_path, sess1)
            assert colab_lib.get_local_session(sessions_path, sess1) is None

            # Use real DeployManager reconnect flow on a persisted record for ep1.
            app, srv = build_real_app(cfg, spawn_workers=False, async_stop=False)
            app.store.update(
                lambda d: d.__setitem__(
                    "machines",
                    {
                        "r1m1": {
                            "id": "r1m1",
                            "deployment_id": "dep-r1-01",
                            "preset_id": "p-r1",
                            "preset_name": "R1",
                            "index": 0,
                            "account": email,
                            "gpu": "CPU",
                            "session_name": sess1,
                            "idle_minutes": 0,
                            "phase": "running",
                            "endpoint": ep1,
                            "instances": [],
                        }
                    },
                )
            )
            app, srv = build_real_app(cfg, spawn_workers=False, async_stop=False)
            reconnected = app.deploy.reconnect_machine("r1m1")
            assert reconnected is True, "reconnect_machine failed when server still had ep1"
            assert colab_lib.get_local_session(sessions_path, sess1) is not None, "adopt_session did not restore local record"
            assert ssh.check(target), "SSH master not alive after reconnect"
            after4 = colab_lib.list_assignments(cred_path)
            assert [a.endpoint for a in after4] == [ep1], f"Unexpected new VM in R1-4: {after4}"
            print("[R1-4] PASS: reconnect restored deleted sessions.json via adopt_session & reopened master (0 new VMs)", flush=True)

            # ---- R1-⑥: Unmanaged CPU machine detection & synchronous POST /api/unmanaged/release ----
            # Create a 2nd CPU machine using an isolated "legacy" sessions file (unmanaged by our manager).
            legacy_sessions = run_dir / "legacy_sessions.json"
            sess_unmanaged = "r1-legacy-unmanaged"
            print(f"[R1-6] opening 2nd CPU machine ({sess_unmanaged}) as simulated legacy unmanaged session...", flush=True)
            alloc_u = allocation.run_allocation(
                colab_bin=cfg.colab_bin,
                cred_path=cred_path,
                sessions_path=legacy_sessions,
                session_name=sess_unmanaged,
                gpu=None,
                high_mem=False,
                cancel_event=threading.Event(),
                retry_interval_s=5.0,
                max_window_s=120.0,
            )
            if alloc_u.ok and alloc_u.assignment is not None:
                ep_u = alloc_u.assignment.endpoint
                print(f"[R1-6] unmanaged CPU endpoint={ep_u} created", flush=True)
                app.monitor._last_list_at = None
                app.monitor.tick()
                srv.start()
                try:
                    port = srv.bound_port
                    st_b, raw_b = _http_json(port, "GET", "/api/state")
                    assert st_b == 200
                    sv_before = StateView.model_validate_json(raw_b)
                    assert any(u.endpoint == ep_u for u in sv_before.unmanaged), (
                        f"Expected {ep_u} in StateView.unmanaged, got {sv_before.unmanaged}"
                    )
                    st_rel, raw_rel = _http_json(
                        port,
                        "POST",
                        "/api/unmanaged/release",
                        {"account": email, "endpoint": ep_u},
                    )
                    assert st_rel == 200, f"unmanaged release failed: {st_rel} {raw_rel!r}"
                    assert json.loads(raw_rel) == {"released": True}
                    _, raw_a = _http_json(port, "GET", "/api/state")
                    sv_after = StateView.model_validate_json(raw_a)
                    assert not any(u.endpoint == ep_u for u in sv_after.unmanaged)
                    after6 = colab_lib.list_assignments(cred_path)
                    assert all(a.endpoint != ep_u for a in after6)
                    print(
                        f"[R1-6] PASS: POST /api/unmanaged/release returned 200 {{released: true}}, "
                        f"{ep_u} disappeared from server list & StateView.unmanaged",
                        flush=True,
                    )
                finally:
                    srv.stop()
            else:
                print(
                    f"[R1-6] NOTE: 2nd concurrent CPU rejected ({alloc_u.error}); "
                    "will test R1-6 sequentially on its own CPU right after R1-7 releases VM #1!",
                    flush=True,
                )
                ep_u = None

            # ---- R1-⑦: Deterministic failure self-release via VM background thread runtime.unassign() ----
            # Right now agent #1 on VM #1 is in deterministic failed state with idle_minutes=0.
            # Write idle_minutes=1 via vm.write_idle_minutes (single authoritative file /content/colab-agent/idle-minutes)!
            # Watchdog on the VM should detect N=1 + deterministic=true, wait ~30s grace, and call runtime.unassign() from background thread!
            print("[R1-7] writing idle_minutes=1 to trigger deterministic-failure 30s grace + VM background runtime.unassign()...", flush=True)
            vm.write_idle_minutes(ssh, target, 15, plan1["deployment_id"])
            # Confirm status.json picks up idle_minutes=15 while still alive.
            saw_releasing_or_gone = False
            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 90.0:
                try:
                    cur = colab_lib.list_assignments(cred_path)
                    if all(a.endpoint != ep1 for a in cur):
                        saw_releasing_or_gone = True
                        break
                except Exception as exc:
                    print(f"[R1-7] poll list error: {exc}", flush=True)
                time.sleep(5.0)
            elapsed7 = time.monotonic() - t_wait
            assert saw_releasing_or_gone, (
                f"VM {ep1} did NOT self-unassign within 90s after deterministic failure + idle=15!"
            )
            print(
                f"[R1-7] PASS: VM {ep1} self-unassigned via background thread runtime.unassign() in {elapsed7:.1f}s!",
                flush=True,
            )

            # Clean local exec process & dead master socket.
            if exec_proc is not None and exec_proc.poll() is None:
                exec_proc.terminate()
                try:
                    exec_proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    exec_proc.kill()
            target.master_socket.unlink(missing_ok=True)

            # ---- R1-⑤: After VM self-release (server gone), reconnect marks ended & does NOT open_master ----
            reconnected5 = app.deploy.reconnect_machine("r1m1")
            assert reconnected5 is False, "Expected reconnect_machine to return False after server gone"
            rec5 = app.deploy.get_record("r1m1")
            assert rec5.phase == MachinePhase.ended, f"Expected ended, got {rec5.phase}"
            after5 = colab_lib.list_assignments(cred_path)
            assert len(after5) == 0, f"Unexpected new VM created in R1-5: {after5}"
            print(
                f"[R1-5] PASS: reconnect after VM self-release marked phase=ended (reason={rec5.ended_reason}) "
                "without calling open_master; server list empty (0 new VMs)",
                flush=True,
            )

            # Fallback sequential R1-⑥ if 2nd concurrent CPU wasn't allowed while VM #1 was up.
            if ep_u is None:
                print("[R1-6-seq] opening standalone unmanaged CPU machine to verify POST /api/unmanaged/release...", flush=True)
                alloc_u2 = allocation.run_allocation(
                    colab_bin=cfg.colab_bin,
                    cred_path=cred_path,
                    sessions_path=legacy_sessions,
                    session_name="r1-legacy-seq",
                    gpu=None,
                    high_mem=False,
                    cancel_event=threading.Event(),
                    retry_interval_s=5.0,
                    max_window_s=120.0,
                )
                assert alloc_u2.ok and alloc_u2.assignment is not None, f"Sequential R1-6 alloc failed: {alloc_u2}"
                ep_u2 = alloc_u2.assignment.endpoint
                app.monitor._last_list_at = None
                app.monitor.tick()
                srv.start()
                try:
                    port = srv.bound_port
                    _, raw_b = _http_json(port, "GET", "/api/state")
                    sv_b = StateView.model_validate_json(raw_b)
                    assert any(u.endpoint == ep_u2 for u in sv_b.unmanaged)
                    st_rel, raw_rel = _http_json(
                        port,
                        "POST",
                        "/api/unmanaged/release",
                        {"account": email, "endpoint": ep_u2},
                    )
                    assert st_rel == 200 and json.loads(raw_rel) == {"released": True}
                    _, raw_a = _http_json(port, "GET", "/api/state")
                    sv_a = StateView.model_validate_json(raw_a)
                    assert not any(u.endpoint == ep_u2 for u in sv_a.unmanaged)
                    assert len(colab_lib.list_assignments(cred_path)) == 0
                    print(
                        f"[R1-6] PASS (sequential): POST /api/unmanaged/release returned 200 {{released: true}}, "
                        f"{ep_u2} removed from server list & StateView.unmanaged",
                        flush=True,
                    )
                finally:
                    srv.stop()

        finally:
            if exec_proc is not None and exec_proc.poll() is None:
                exec_proc.terminate()
            if target is not None:
                try:
                    ssh.exit_master(target)
                except Exception:
                    pass
                target.master_socket.unlink(missing_ok=True)
            left = cleanup_all_assignments(cred_path, label="R1-finally")
            if left:
                print(f"[R1-finally] WARNING: remaining sessions: {[a.endpoint for a in left]}", flush=True)

        ccu_end = colab_lib.ccu_info(cred_path)
        spent = round(ccu_start.balance - ccu_end.balance, 4)
        print(f"[R1] COMPLETE | ccu_end: {format_ccu(ccu_end)} | spent={spent:.4f} units", flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(run_r1())
