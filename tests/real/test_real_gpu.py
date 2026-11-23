"""R3 (gated on ALLOW_REAL_R3_GPU=1): Real GPU E2E Session A (deploy, LAN gateway, claude, adopt, idle self-release) + Session B (manual stop).

Env vars:
  ALLOW_REAL_R3_GPU=1   Required guard against accidental compute-unit billing.
  R3_GPU=G4|A100|L4|T4  Target GPU (default G4; G4 runs dual 27B+8B, A100/L4 runs qwen3-8b-fp8,
                        T4 runs a test-only ephemeral Qwen/Qwen3-0.6B FP16 entry in temp catalog).
  R3_FAST_FAIL_503=1    Cancel immediately and exit 3 if attempt #1 returns HTTP 503 out-of-stock.
"""

from __future__ import annotations

import copy
import http.client
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from manager import colab_lib, netinfo, vm
from manager.config import Config
from manager.contract import LlmTestResult, MachinePhase, RouteState, StateView
from tests.real import (
    PROJECT_ROOT,
    build_real_app,
    cleanup_all_assignments,
    format_ccu,
    safe_account_label,
    seed_keyring_account,
)

R3_TMP_DIR = PROJECT_ROOT / ".pp" / "tmp" / "real-test-r3"

# Test-only ephemeral FP16 entry for T4 (sm_75, no bfloat16/FP8); NEVER added to production models.json.
_T4_EPHEMERAL_MODEL = {
    "id": "qwen3-0.6b-test",
    "name": "Qwen3-0.6B FP16 (T4 临时冒烟)",
    "kind": "llm",
    "engine": "vllm",
    "served_name": "qwen3-0.6b-test",
    "vram_gib": 4,
    "disk_gib": 2,
    "note": "仅用于 R3 T4 冒烟验证",
    "repo": "Qwen/Qwen3-0.6B",
    "revision": "c1899de289a04d12100db370d81485cdf75e47ca",
    "engine_args": {
        "max_model_len": 8192,
        "env": {},
        "extra_args": [
            "--dtype",
            "half",
            "--enable-prefix-caching",
            "--max-num-seqs",
            "4",
            "--reasoning-parser",
            "qwen3",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "hermes",
        ],
    },
}


class GpuOutOfStockError(RuntimeError):
    """Raised when R3_FAST_FAIL_503=1 and attempt #1 hits Colab HTTP 503."""


def _make_r3_config(sub: Path, *, gpu: str) -> Config:
    base = Config.from_env(project_root=PROJECT_ROOT)
    cat_path = PROJECT_ROOT / "models.json"
    if gpu == "T4":
        sub.mkdir(parents=True, exist_ok=True)
        cat_path = sub / "models.t4-test.json"
        doc = copy.deepcopy(json.loads((PROJECT_ROOT / "models.json").read_text(encoding="utf-8")))
        doc["models"].append(copy.deepcopy(_T4_EPHEMERAL_MODEL))
        cat_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return Config(
        project_root=PROJECT_ROOT,
        catalog_path=cat_path,
        config_dir=sub / "cfg" / "colab-manager",
        cache_dir=sub / "c" / "colab-manager",
        colab_bin=base.colab_bin,
        ssh_bin=base.ssh_bin,
        ss_bin=base.ss_bin,
        notify_bin=None,
        manager_port=0,
        gateway_port=0,
    )


def _http_req(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: dict | None = None,
    timeout: float = 120.0,
) -> tuple[int, bytes]:
    hdrs = dict(headers or {})
    raw: bytes | None = None
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _stream_openai(host: str, port: int, key: str, model: str) -> str:
    hdrs = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    body = {
        "model": model,
        "stream": True,
        "max_tokens": 48,
        "messages": [{"role": "user", "content": "只回复四个字：接口正常"}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    st, raw = _http_req(host, port, "POST", "/v1/chat/completions", headers=hdrs, body=body, timeout=120.0)
    assert st == 200, f"OpenAI stream failed for {model}: HTTP {st} {raw[:300]!r}"
    parts: list[str] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        ev = json.loads(line[6:])
        choices = ev.get("choices") or []
        if choices:
            parts.append((choices[0].get("delta") or {}).get("content") or "")
    text = "".join(parts).strip()
    assert text, f"Empty SSE reply for {model}: raw={raw[:300]!r}"
    return text


def _stream_anthropic(host: str, port: int, key: str, model: str) -> str:
    hdrs = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    body = {
        "model": model,
        "stream": True,
        "max_tokens": 48,
        "messages": [{"role": "user", "content": "只回复两个字：正常"}],
    }
    st, raw = _http_req(host, port, "POST", "/v1/messages", headers=hdrs, body=body, timeout=120.0)
    assert st == 200, f"Anthropic stream failed for {model}: HTTP {st} {raw[:300]!r}"
    decoded = raw.decode("utf-8", errors="replace")
    assert "content_block_delta" in decoded or "message_stop" in decoded or "text" in decoded, (
        f"Unexpected Anthropic SSE payload: {decoded[:300]!r}"
    )
    return decoded[:240].replace("\n", " | ")


def _wait_for_running(
    mport: int, mid: str, app, *, timeout_s: float = 1800.0, fast_fail_503: bool = False
) -> StateView:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    last_summary = ""
    log_after = 0
    mhdrs = {"Host": f"127.0.0.1:{mport}", "Content-Type": "application/json"}
    while time.monotonic() < deadline:
        try:
            st_l, raw_l = _http_req(
                "127.0.0.1", mport, "GET", f"/api/machines/{mid}/log?after={log_after}",
                headers={"Host": f"127.0.0.1:{mport}"},
            )
            if st_l == 200:
                ldoc = json.loads(raw_l)
                for ln in ldoc.get("lines") or []:
                    print(f"[R3-LOG {ln['time']} {ln['src']}] {ln['text']}", flush=True)
                log_after = int(ldoc.get("next", log_after))
        except Exception:
            pass

        _, raw_s = _http_req("127.0.0.1", mport, "GET", "/api/state", headers={"Host": f"127.0.0.1:{mport}"})
        state = StateView.model_validate_json(raw_s)
        m = next((x for x in state.machines if x.id == mid), None)
        if m is not None:
            alloc_s = f"attempt={m.allocating.attempt}" if m.allocating else "-"
            steps_s = [(s.key, s.state.value) for s in m.steps]
            inst_s = [(i.served_name, i.state.value, i.error) for i in m.instances]
            summary = f"phase={m.phase.value} alloc={alloc_s} steps={steps_s} instances={inst_s}"
            if summary != last_summary:
                print(f"[R3 +{time.monotonic() - t0:5.0f}s] {summary}", flush=True)
                last_summary = summary
            if fast_fail_503 and m.phase == MachinePhase.allocating and m.allocating and m.allocating.next_retry_at is not None:
                _http_req("127.0.0.1", mport, "POST", f"/api/machines/{mid}/stop", headers=mhdrs, body={})
                raise GpuOutOfStockError(f"GPU returned 503 on attempt #{m.allocating.attempt}")
            if m.phase == MachinePhase.running:
                return state
            if m.phase in (MachinePhase.failed, MachinePhase.alloc_failed, MachinePhase.ended):
                try:
                    rec = app.deploy.get_record(mid)
                    if rec.endpoint:
                        tgt = app.deploy.ssh_target_for(rec)
                        if app.ssh.check(tgt):
                            for fname in ("agent.log", *[f"{i.entry_id}.log" for i in rec.instances]):
                                try:
                                    txt, _ = vm.read_log(app.ssh, tgt, fname, offset=0)
                                    tail = "\n".join(txt.splitlines()[-40:])
                                    print(f"--- VM {fname} tail ---\n{tail}", flush=True)
                                except Exception:
                                    pass
                except Exception:
                    pass
                raise RuntimeError(f"Machine {mid} entered {m.phase}: failure={m.failure} ended={m.ended}")
        time.sleep(5.0)
    raise TimeoutError(f"Machine {mid} did not reach running within {timeout_s}s")


def _models_for_gpu(gpu: str) -> tuple[list[str], list[str], str, str]:
    if gpu == "G4":
        return (
            ["qwen3.8-27b-uc-1m", "qwen3-8b-fp8"],
            ["qwen3-8b", "qwen3.8-27b"],
            "qwen3.8-27b-official",
            "qwen3.8-27b",
        )
    if gpu == "T4":
        return (
            ["qwen3-0.6b-test"],
            ["qwen3-0.6b-test"],
            "qwen3.8-27b",
            "qwen3-0.6b-test",
        )
    return (
        ["qwen3-8b-fp8"],
        ["qwen3-8b"],
        "qwen3.8-27b",
        "qwen3-8b",
    )


def _run_session_a(base_dir: Path, lan_ip: str, gpu: str, *, fast_fail_503: bool) -> tuple[float, float]:
    models, expected_served, undeployed_model, primary_served = _models_for_gpu(gpu)

    print(
        f"\n=== R3 Session A ({gpu} · models={models}): Deploy, LAN Gateway, Claude, Adopt & Offline Idle Self-Release ===",
        flush=True,
    )
    sub = base_dir / "a"
    cfg = _make_r3_config(sub, gpu=gpu)
    email, cred_path = seed_keyring_account(cfg)
    print(f"[R3-A] account={safe_account_label(email)} gpu={gpu} lan_ip={lan_ip}", flush=True)

    ccu_start = colab_lib.ccu_info(cred_path)
    print(f"[R3-A] ccu_start: {format_ccu(ccu_start)}", flush=True)
    assert not colab_lib.list_assignments(cred_path), "Expected 0 active sessions before R3-A"

    app1, srv1 = build_real_app(cfg, gateway_host="0.0.0.0", spawn_workers=True, async_stop=False)
    app2 = srv2 = app3 = srv3 = None
    try:
        app1.startup(start_gateway=True, start_monitor=False)
        app1.monitor.tick()
        app1.monitor.start()
        srv1.start()
        mport = srv1.bound_port
        gport = app1.gateway.bound_port
        key = app1.key_store.current_key()
        mhdrs = {"Host": f"127.0.0.1:{mport}", "Content-Type": "application/json"}

        # 1. Create & deploy preset.
        t_dep0 = time.monotonic()
        draft = {
            "name": f"R3-{gpu}",
            "idle_minutes": 15,
            "machines": [{"account": email, "gpu": gpu, "models": models}],
        }
        st_c, b_c = _http_req("127.0.0.1", mport, "POST", "/api/presets", headers=mhdrs, body=draft)
        assert st_c == 201, f"create preset failed: {st_c} {b_c!r}"
        pid = json.loads(b_c)["id"]

        st_d, b_d = _http_req("127.0.0.1", mport, "POST", f"/api/presets/{pid}/deploy", headers=mhdrs, body={})
        assert st_d == 202, f"deploy failed: {st_d} {b_d!r}"
        mid = json.loads(b_d)["machine_ids"][0]
        print(f"[R3-A] deployed preset={pid} machine={mid}", flush=True)

        _wait_for_running(mport, mid, app1, timeout_s=1800.0, fast_fail_503=fast_fail_503)
        deploy_elapsed = time.monotonic() - t_dep0
        print(f"[R3-A] instances running in {deploy_elapsed:.1f}s!", flush=True)

        # 2. Record verbatim hardware measurements (driver, CUDA, VRAM per process, /content disk, timings).
        rec = app1.deploy.get_record(mid)
        tgt = app1.deploy.ssh_target_for(rec)
        hw_cmd = (
            "nvidia-smi && echo '===GPU_QUERY===' && "
            "nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,memory.free --format=csv && "
            "echo '===PROC_VRAM===' && "
            "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv && "
            "echo '===DISK===' && "
            "python3 -c \"import shutil; u=shutil.disk_usage('/content'); "
            "print(f'total={u.total/1024**3:.2f}GiB used={u.used/1024**3:.2f}GiB free={u.free/1024**3:.2f}GiB')\" && "
            "du -sBG /content/models/* && "
            "echo '===AGENT_LOG_TIMINGS===' && grep -E '安装|下载|READY' /content/colab-agent/agent.log || true"
        )
        hw_out = app1.ssh.run(tgt, hw_cmd, timeout=30.0)
        print(f"[R3-A] HARDWARE_MEASUREMENTS:\n{hw_out}", flush=True)
        lock_pid_before = app1.ssh.run(tgt, "cat /content/colab-agent/agent.lock", timeout=15.0).strip()

        # 3. LAN IP gateway checks (real LAN IP!).
        print(f"[R3-A] testing LAN gateway at http://{lan_ip}:{gport}...", flush=True)
        st401_a, b401_a = _http_req(lan_ip, gport, "GET", "/v1/models")
        assert st401_a == 401 and json.loads(b401_a)["error"]["code"] == "invalid_api_key"
        st401_b, b401_b = _http_req(lan_ip, gport, "GET", "/v1/models", headers={"Authorization": "Bearer wrong"})
        assert st401_b == 401 and json.loads(b401_b)["error"]["code"] == "invalid_api_key"
        print("[R3-A] LAN 401 missing/wrong key: PASS", flush=True)

        ghdrs = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        st_m, b_m = _http_req(lan_ip, gport, "GET", "/v1/models", headers=ghdrs)
        assert st_m == 200
        mids = sorted(x["id"] for x in json.loads(b_m)["data"])
        assert mids == expected_served, f"Expected {expected_served}, got {mids}"
        print(f"[R3-A] LAN GET /v1/models: PASS ({mids})", flush=True)

        st503, b503 = _http_req(
            lan_ip, gport, "POST", "/v1/chat/completions", headers=ghdrs,
            body={"model": undeployed_model, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st503 == 503 and json.loads(b503)["error"]["code"] == "not_deployed"
        st404, b404 = _http_req(
            lan_ip, gport, "POST", "/v1/chat/completions", headers=ghdrs,
            body={"model": "nonexistent-model", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert st404 == 404 and json.loads(b404)["error"]["code"] == "model_not_found"
        print(f"[R3-A] LAN 503 not_deployed ({undeployed_model}) & 404 model_not_found: PASS", flush=True)

        for srv_name in expected_served:
            rep = _stream_openai(lan_ip, gport, key, srv_name)
            print(f"[R3-A] LAN Bearer OpenAI stream ({srv_name}) PASS: {rep!r}", flush=True)

        anth_model = expected_served[0]
        anth_preview = _stream_anthropic(lan_ip, gport, key, anth_model)
        print(f"[R3-A] LAN x-api-key Anthropic /v1/messages stream ({anth_model}) PASS: {anth_preview!r}", flush=True)

        # 4. POST /api/gateway/test
        st_t, b_t = _http_req(
            "127.0.0.1", mport, "POST", "/api/gateway/test", headers=mhdrs,
            body={"served_name": primary_served}, timeout=120.0,
        )
        assert st_t == 200, f"POST /api/gateway/test failed: {st_t} {b_t!r}"
        tres = LlmTestResult.model_validate_json(b_t)
        print(
            f"[R3-A] POST /api/gateway/test ({primary_served}) PASS: reply={tres.reply!r} "
            f"ttft_s={tres.ttft_s} tok_per_s={tres.tok_per_s}",
            flush=True,
        )

        # 5. Real `./qwen.sh claude -p` against live gateway!
        qenv = dict(os.environ)
        qenv["XDG_CONFIG_HOME"] = str(sub / "cfg")
        qenv["XDG_CACHE_HOME"] = str(sub / "c")
        qenv["COLAB_GATEWAY_URL"] = f"http://127.0.0.1:{gport}"
        qenv["COLAB_MANAGER_PYTHON"] = sys.executable
        claude_argv = ["bash", str(PROJECT_ROOT / "qwen.sh"), "claude"]
        if len(expected_served) > 1:
            claude_argv.extend(["--model", anth_model])
        claude_argv.extend(["-p", "只回复四个字：接口正常"])
        res_claude = subprocess.run(claude_argv, env=qenv, capture_output=True, text=True, timeout=120)
        print(
            f"[R3-A] `./qwen.sh claude -p` rc={res_claude.returncode}\n"
            f"  stdout={res_claude.stdout.strip()!r}\n"
            f"  stderr={res_claude.stderr.strip()[:400]!r}",
            flush=True,
        )
        assert res_claude.returncode == 0 and res_claude.stdout.strip(), (
            f"qwen.sh claude -p failed: rc={res_claude.returncode} stderr={res_claude.stderr}"
        )

        # 6. Manager restart adoption (stop Manager #1, start Manager #2 -> adopt without re-upload/re-exec).
        print("[R3-A] shutting down Manager #1 to test restart adoption...", flush=True)
        srv1.stop()
        app1.shutdown()

        app2, srv2 = build_real_app(cfg, gateway_host="0.0.0.0", spawn_workers=False, async_stop=False)
        app2.startup(start_gateway=True, start_monitor=False)
        srv2.start()
        app2.monitor.tick()
        gport2 = app2.gateway.bound_port
        key2 = app2.key_store.current_key()
        assert key2 == key
        rec2 = app2.deploy.get_record(mid)
        assert rec2.phase == MachinePhase.running, f"Expected adopted running, got {rec2.phase}"
        lock_pid_after = app2.ssh.run(tgt, "cat /content/colab-agent/agent.lock", timeout=15.0).strip()
        assert lock_pid_after == lock_pid_before, f"Agent lock PID changed ({lock_pid_before} -> {lock_pid_after})!"
        rep_adopt = _stream_openai(lan_ip, gport2, key2, anth_model)
        print(
            f"[R3-A] restart adoption PASS: phase=running, agent.lock pid unchanged ({lock_pid_after}), "
            f"post-adopt LAN chat={rep_adopt!r}",
            flush=True,
        )

        # 7. Idle self-release while manager is CLOSED: set VM idle-minutes=1, close Manager #2, wait for unassign!
        print("[R3-A] writing VM idle-minutes=1 and shutting down Manager #2 for offline idle self-release...", flush=True)
        app2.ssh.run(
            tgt,
            "printf '1\\n' > /content/colab-agent/idle-minutes.tmp && mv -f /content/colab-agent/idle-minutes.tmp /content/colab-agent/idle-minutes",
            timeout=15.0,
        )
        srv2.stop()
        app2.shutdown()
        srv2 = app2 = None

        t_idle0 = time.monotonic()
        gone = False
        while time.monotonic() - t_idle0 < 210.0:
            try:
                cur = colab_lib.list_assignments(cred_path)
                if not cur:
                    gone = True
                    break
            except Exception as exc:
                print(f"[R3-A] idle poll error: {exc}", flush=True)
            time.sleep(10.0)
        assert gone, f"{gpu} VM did not self-release within 210s after idle-minutes=1 with manager closed!"
        print(f"[R3-A] offline idle self-release CONFIRMED in {time.monotonic() - t_idle0:.1f}s (0 active sessions)", flush=True)

        # Restart Manager #3 -> confirm phase=ended, frozen spend, routes not_running, 0 new machines!
        app3, srv3 = build_real_app(cfg, gateway_host="127.0.0.1", spawn_workers=False, async_stop=False)
        app3.startup(start_gateway=False, start_monitor=False)
        app3.monitor.tick()
        st3 = app3.state()
        m3 = next(x for x in st3.machines if x.id == mid)
        assert m3.phase == MachinePhase.ended, f"Expected ended after restart, got {m3.phase}"
        assert m3.spend is not None and m3.spend.final is True, f"Expected final spend, got {m3.spend}"
        for rv in st3.gateway.routes:
            if rv.served_name in expected_served:
                assert rv.state == RouteState.not_running, f"Route {rv.served_name} still {rv.state}"
        assert colab_lib.list_assignments(cred_path) == []
        print(
            f"[R3-A] post-idle restart PASS: phase=ended (reason={m3.ended.reason if m3.ended else None}), "
            f"spend={m3.spend.value:.2f} (final={m3.spend.final}), routes=not_running, 0 new machines!",
            flush=True,
        )
        ccu_end = colab_lib.ccu_info(cred_path)
        print(f"[R3-A] COMPLETE | ccu_end: {format_ccu(ccu_end)} | spent={ccu_start.balance - ccu_end.balance:.4f} units", flush=True)
        return ccu_start.balance, ccu_end.balance
    finally:
        for s in (srv1, srv2, srv3):
            if s is not None:
                try:
                    s.stop()
                except Exception:
                    pass
        for a in (app1, app2, app3):
            if a is not None:
                try:
                    a.shutdown()
                except Exception:
                    pass
        left = cleanup_all_assignments(cred_path, label="R3-A-finally")
        if left:
            print(f"[R3-A-finally] WARNING remaining: {[x.endpoint for x in left]}", flush=True)


def _run_session_b(base_dir: Path, gpu: str, *, fast_fail_503: bool) -> tuple[float, float]:
    b_model = "qwen3-0.6b-test" if gpu == "T4" else "qwen3-8b-fp8"
    b_served = "qwen3-0.6b-test" if gpu == "T4" else "qwen3-8b"
    print(f"\n=== R3 Session B ({gpu} · {b_model}): Deploy + Manual User Stop + Burn Rate -> 0 ===", flush=True)
    sub = base_dir / "b"
    cfg = _make_r3_config(sub, gpu=gpu)
    email, cred_path = seed_keyring_account(cfg)
    ccu_start = colab_lib.ccu_info(cred_path)
    print(f"[R3-B] account={safe_account_label(email)} gpu={gpu} ccu_start: {format_ccu(ccu_start)}", flush=True)
    assert not colab_lib.list_assignments(cred_path), "Expected 0 active sessions before R3-B"

    app, srv = build_real_app(cfg, gateway_host="0.0.0.0", spawn_workers=True, async_stop=False)
    try:
        app.startup(start_gateway=True, start_monitor=False)
        app.monitor.tick()
        app.monitor.start()
        srv.start()
        mport = srv.bound_port
        mhdrs = {"Host": f"127.0.0.1:{mport}", "Content-Type": "application/json"}

        t0 = time.monotonic()
        draft = {
            "name": f"R3-B-{gpu}",
            "idle_minutes": 15,
            "machines": [{"account": email, "gpu": gpu, "models": [b_model]}],
        }
        st_c, b_c = _http_req("127.0.0.1", mport, "POST", "/api/presets", headers=mhdrs, body=draft)
        assert st_c == 201
        pid = json.loads(b_c)["id"]
        st_d, b_d = _http_req("127.0.0.1", mport, "POST", f"/api/presets/{pid}/deploy", headers=mhdrs, body={})
        assert st_d == 202
        mid = json.loads(b_d)["machine_ids"][0]
        print(f"[R3-B] deployed preset={pid} machine={mid}", flush=True)

        # Wait until deploying (VM allocated + SSH up + agent running) to verify manual stop works cleanly.
        deadline = time.monotonic() + 300.0
        while time.monotonic() < deadline:
            _, raw_s = _http_req("127.0.0.1", mport, "GET", "/api/state", headers={"Host": f"127.0.0.1:{mport}"})
            st = StateView.model_validate_json(raw_s)
            m = next(x for x in st.machines if x.id == mid)
            if m.phase in (MachinePhase.deploying, MachinePhase.running):
                print(f"[R3-B +{time.monotonic() - t0:5.1f}s] reached phase={m.phase.value}, triggering manual stop...", flush=True)
                break
            if fast_fail_503 and m.allocating and m.allocating.next_retry_at is not None:
                _http_req("127.0.0.1", mport, "POST", f"/api/machines/{mid}/stop", headers=mhdrs, body={})
                raise GpuOutOfStockError("Session B GPU returned 503")
            time.sleep(3.0)

        # Trigger manual stop via POST /api/machines/{mid}/stop
        st_stop, _ = _http_req("127.0.0.1", mport, "POST", f"/api/machines/{mid}/stop", headers=mhdrs, body={})
        assert st_stop == 202
        assigns_after = colab_lib.list_assignments(cred_path)
        assert len(assigns_after) == 0, f"Expected 0 sessions after stop, got {assigns_after}"

        st_end = app.state()
        m_end = next(x for x in st_end.machines if x.id == mid)
        assert m_end.phase == MachinePhase.ended
        r_b = next(r for r in st_end.gateway.routes if r.served_name == b_served)
        assert r_b.state == RouteState.not_running

        ccu_end = colab_lib.ccu_info(cred_path)
        t_rate = time.monotonic()
        while ccu_end.rate_hourly > 0.0 and time.monotonic() - t_rate < 45.0:
            time.sleep(5.0)
            ccu_end = colab_lib.ccu_info(cred_path)
        print(
            f"[R3-B] manual stop PASS: phase=ended, route=not_running, assignments=0, "
            f"ccu_end: {format_ccu(ccu_end)} | spent={ccu_start.balance - ccu_end.balance:.4f} units",
            flush=True,
        )
        assert ccu_end.rate_hourly == 0.0, f"Expected burn rate 0.0 after stop, got {ccu_end.rate_hourly}"
        return ccu_start.balance, ccu_end.balance
    finally:
        srv.stop()
        app.shutdown()
        left = cleanup_all_assignments(cred_path, label="R3-B-finally")
        if left:
            print(f"[R3-B-finally] WARNING remaining: {[x.endpoint for x in left]}", flush=True)


def run_r3() -> int:
    if os.environ.get("ALLOW_REAL_R3_GPU") != "1":
        print(
            "[R3] Refusing to bill GPU compute units without ALLOW_REAL_R3_GPU=1 environment authorization.",
            file=sys.stderr,
        )
        return 2

    gpu = os.environ.get("R3_GPU", "G4").strip().upper()
    fast_fail = os.environ.get("R3_FAST_FAIL_503") == "1"
    colab_lib.self_check()
    lan_ip = netinfo.detect_lan_ip() or "127.0.0.1"
    if R3_TMP_DIR.exists():
        shutil.rmtree(R3_TMP_DIR)
    R3_TMP_DIR.mkdir(parents=True, exist_ok=True)
    try:
        b_start_a, b_end_a = _run_session_a(R3_TMP_DIR, lan_ip, gpu, fast_fail_503=fast_fail)
        b_start_b, b_end_b = _run_session_b(R3_TMP_DIR, gpu, fast_fail_503=fast_fail)
        print(
            f"\n=== R3 ({gpu}) ALL COMPLETE ===\n"
            f"Session A spent: {b_start_a - b_end_a:.4f} units\n"
            f"Session B spent: {b_start_b - b_end_b:.4f} units\n"
            f"Total R3 spent:  {b_start_a - b_end_b:.4f} units (final balance={b_end_b:.4f})",
            flush=True,
        )
        return 0
    except GpuOutOfStockError as exc:
        print(f"[R3] {gpu} OUT OF STOCK (503): {exc}", file=sys.stderr, flush=True)
        return 3
    finally:
        shutil.rmtree(R3_TMP_DIR, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run_r3())
