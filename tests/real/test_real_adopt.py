"""R0 (0 compute units): Real keyring import, ccu_info, persistence, deploy refusal, low-balance remind."""

from __future__ import annotations

import http.client
import json
import sys
from pathlib import Path
from urllib.parse import quote

from manager import colab_lib
from manager.contract import ErrorResponse, StateView, TodoKind
from tests.real import (
    build_real_app,
    format_ccu,
    isolated_real_dir,
    make_isolated_config,
    safe_account_label,
)


def _http_json(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, bytes]:
    hdrs = {"Host": f"127.0.0.1:{port}"}
    raw: bytes | None = None
    if method in ("POST", "PUT", "PATCH", "DELETE"):
        hdrs["Content-Type"] = "application/json"
    if body is not None:
        raw = json.dumps(body).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    try:
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def run_r0() -> int:
    print("=== R0: Real Account Facts, Refusal & Low-Balance Remind (0 compute units) ===", flush=True)
    colab_lib.self_check()
    print("[R0] colab_lib.self_check(): PASS", flush=True)

    with isolated_real_dir("r0") as run_dir:
        cfg = make_isolated_config(run_dir)
        notifications: list[tuple[str, str]] = []
        app, srv = build_real_app(cfg, notifications=notifications)

        # R0-①: Real keyring import (once) + real ccu_info & list_assignments + restart persistence
        imported = app.accounts.import_keyring_once()
        assert imported, "Expected local keyring credential to be imported"
        print(f"[R0-1] imported keyring account: {safe_account_label(imported)}", flush=True)

        # Verify keyring import does not re-import on a second call.
        imported_again = app.accounts.import_keyring_once()
        assert imported_again is None, f"Expected None on 2nd import, got {imported_again}"

        cred_path = cfg.account_cred_path(imported)
        ccu_before = colab_lib.ccu_info(cred_path)
        assigns_before = colab_lib.list_assignments(cred_path)
        print(f"[R0-1] raw ccu_info: {format_ccu(ccu_before)}", flush=True)
        print(f"[R0-1] raw list_assignments count: {len(assigns_before)}", flush=True)
        assert len(assigns_before) == 0, f"Expected 0 active sessions before R0, found {len(assigns_before)}"

        # Check local accounts count (keyring provides 1; 2nd account requires interactive OAuth with user).
        real_mgr_state = Path.home() / ".config" / "colab-manager" / "state.json"
        existing_accounts_note = (
            "1 keyring account available locally (2nd account OAuth requires interactive browser login)"
            if not real_mgr_state.is_file()
            else f"existing manager state found at {real_mgr_state}"
        )
        print(f"[R0-1] local accounts note: {existing_accounts_note}", flush=True)

        # Restart persistence: instantiate a fresh ManagerApp on the same isolated config dir.
        app2, srv2 = build_real_app(cfg, notifications=notifications)
        assert app2.accounts.list_emails() == [imported], "Account did not persist across restart"
        print("[R0-1] restart persistence check: PASS (account retained in state.json)", flush=True)

        # Run one real monitor tick to populate live ccu & list_assignments via AccountManager.record_facts.
        app2.monitor.tick()
        srv2.start()
        try:
            port = srv2.bound_port
            st_s, raw_s = _http_json(port, "GET", "/api/state")
            assert st_s == 200
            state = StateView.model_validate_json(raw_s)
            assert len(state.accounts) == 1
            acct_view = state.accounts[0]
            assert acct_view.balance is not None and abs(acct_view.balance - ccu_before.balance) < 1e-6
            assert acct_view.rate_hourly is not None and abs(acct_view.rate_hourly - ccu_before.rate_hourly) < 1e-6
            eligible_ids = sorted(g.id for g in acct_view.gpus if g.eligible)
            assert eligible_ids == sorted(ccu_before.eligible_gpus)
            print(
                f"[R0-1] StateView account matches raw ccu_info: balance={acct_view.balance:.2f}, "
                f"rate={acct_view.rate_hourly:.2f}/h, eligible={eligible_ids}",
                flush=True,
            )

            # R0-②: Refusal real chain (over-VRAM + over-account-limit -> 409 deploy_refused, 0 colab calls)
            limit = state.catalog.max_machines_per_account
            bad_machines = [
                {
                    "account": imported,
                    "gpu": "T4",
                    "models": ["qwen3.8-27b-uc-1m"],  # 65 GB VRAM > 15 GB T4
                }
            ]
            for _ in range(limit):
                bad_machines.append(
                    {
                        "account": imported,
                        "gpu": "T4",
                        "models": ["qwen3-8b-fp8"],  # 1 + limit machines on same account > limit
                    }
                )
            bad_preset = {
                "name": "R0超限测试",
                "idle_minutes": 30,
                "machines": bad_machines,
            }
            st_cr, raw_cr = _http_json(port, "POST", "/api/presets", bad_preset)
            assert st_cr == 201, f"create preset failed: {st_cr} {raw_cr!r}"
            pid = json.loads(raw_cr)["id"]

            st_dep, raw_dep = _http_json(port, "POST", f"/api/presets/{pid}/deploy", {})
            assert st_dep == 409, f"Expected 409 deploy_refused, got {st_dep} {raw_dep!r}"
            err = ErrorResponse.model_validate_json(raw_dep).error
            assert err.code == "deploy_refused"
            assert err.details is not None and err.details["ok"] is False
            reason_codes = sorted({r["code"] for r in err.details["reasons"]})
            assert "vram_over" in reason_codes, f"Missing vram_over in {reason_codes}"
            assert "account_limit" in reason_codes, f"Missing account_limit in {reason_codes}"
            assigns_after_refusal = colab_lib.list_assignments(cred_path)
            assert len(assigns_after_refusal) == len(assigns_before) == 0
            print(
                f"[R0-2] deploy_refused PASS: HTTP 409 codes={reason_codes}, "
                f"assignments_after={len(assigns_after_refusal)} (0 colab new calls)",
                flush=True,
            )

            # R0-③: Low-balance remind real chain (threshold above balance -> todo.low_balance + notify once)
            high_threshold = round(ccu_before.balance + 50.0, 2)
            enc_email = quote(imported, safe="")
            st_th, raw_th = _http_json(
                port,
                "PUT",
                f"/api/accounts/{enc_email}/threshold",
                {"threshold": high_threshold, "action": "remind"},
            )
            assert st_th == 200, f"threshold update failed: {st_th} {raw_th!r}"
            assert json.loads(raw_th)["below_threshold"] is True

            # Force one fresh CCU cycle in Monitor to test real notification + latch once.
            app2.monitor._last_ccu_at = None
            app2.monitor.tick()
            assert len(notifications) == 1, f"Expected 1 low-balance notification, got {len(notifications)}"
            # Second cycle while still below threshold must NOT repeat notification.
            app2.monitor._last_ccu_at = None
            app2.monitor.tick()
            assert len(notifications) == 1, f"Latch failed: got {len(notifications)} notifications"

            st_s2, raw_s2 = _http_json(port, "GET", "/api/state")
            assert st_s2 == 200
            state2 = StateView.model_validate_json(raw_s2)
            low_todos = [t for t in state2.todo if t.kind == TodoKind.low_balance]
            assert len(low_todos) == 1
            print(
                f"[R0-3] low_balance remind PASS: threshold={high_threshold}, "
                f"todo='{low_todos[0].message}', notifications={len(notifications)} (latched once)",
                flush=True,
            )

            # Restore threshold back to 0.
            st_th0, _ = _http_json(
                port,
                "PUT",
                f"/api/accounts/{enc_email}/threshold",
                {"threshold": 0.0, "action": "remind"},
            )
            assert st_th0 == 200
            _, raw_s3 = _http_json(port, "GET", "/api/state")
            state3 = StateView.model_validate_json(raw_s3)
            assert not any(t.kind == TodoKind.low_balance for t in state3.todo)
            print("[R0-3] threshold restored to 0 -> todo.low_balance cleared: PASS", flush=True)
        finally:
            srv2.stop()

        ccu_after = colab_lib.ccu_info(cred_path)
        delta = round(ccu_before.balance - ccu_after.balance, 4)
        print(f"[R0] COMPLETE | ccu_after: {format_ccu(ccu_after)} | spent={delta:.4f} units", flush=True)
        return 0


if __name__ == "__main__":
    sys.exit(run_r0())
