"""R2 (T4 ≈0.3–0.6 units): Measure single-account concurrent GPU limit for models.json."""

from __future__ import annotations

import sys
import threading

from manager import allocation, colab_lib
from tests.real import (
    cleanup_all_assignments,
    format_ccu,
    isolated_real_dir,
    make_isolated_config,
    safe_account_label,
    seed_keyring_account,
)


def run_r2() -> int:
    print("=== R2: Real Single-Account T4 Concurrency Probe ===", flush=True)
    colab_lib.self_check()

    with isolated_real_dir("r2") as run_dir:
        cfg = make_isolated_config(run_dir)
        email, cred_path = seed_keyring_account(cfg)
        sessions_path = cfg.account_sessions_path(email)
        print(f"[R2] account={safe_account_label(email)}", flush=True)

        ccu_start = colab_lib.ccu_info(cred_path)
        print(f"[R2] ccu_start: {format_ccu(ccu_start)}", flush=True)
        existing = colab_lib.list_assignments(cred_path)
        assert not existing, f"Refusing R2 with active sessions: {[a.endpoint for a in existing]}"

        max_observed = 0
        second_outcome = "not_attempted"
        try:
            print("[R2] allocating T4 #1 (no long retry wait)...", flush=True)
            a1 = allocation.run_allocation(
                colab_bin=cfg.colab_bin,
                cred_path=cred_path,
                sessions_path=sessions_path,
                session_name="cm-r2-t4-1",
                gpu="T4",
                high_mem=False,
                cancel_event=threading.Event(),
                retry_interval_s=3.0,
                max_window_s=15.0,
            )
            if not a1.ok or a1.assignment is None:
                print(f"[R2] T4 #1 allocation did not succeed: {a1.error}", flush=True)
                return 2
            max_observed = 1
            print(f"[R2] T4 #1 allocated: endpoint={a1.assignment.endpoint} accel={a1.assignment.accelerator}", flush=True)

            print("[R2] allocating T4 #2 concurrently on the same account...", flush=True)
            a2 = allocation.run_allocation(
                colab_bin=cfg.colab_bin,
                cred_path=cred_path,
                sessions_path=sessions_path,
                session_name="cm-r2-t4-2",
                gpu="T4",
                high_mem=False,
                cancel_event=threading.Event(),
                retry_interval_s=3.0,
                max_window_s=15.0,
            )
            if a2.ok and a2.assignment is not None:
                max_observed = 2
                second_outcome = f"allocated endpoint={a2.assignment.endpoint}"
                print(f"[R2] T4 #2 SUCCEEDED: {second_outcome} -> Colab gave this account 2 machines at once", flush=True)
            else:
                second_outcome = f"rejected: {a2.error}"
                print(f"[R2] T4 #2 REJECTED: {second_outcome}", flush=True)
        finally:
            left = cleanup_all_assignments(cred_path, label="R2-finally")
            assert not left, f"R2 cleanup failed, remaining: {[a.endpoint for a in left]}"
            print("[R2-finally] verified 0 active assignments remaining", flush=True)

        ccu_end = colab_lib.ccu_info(cred_path)
        spent = round(ccu_start.balance - ccu_end.balance, 4)
        print(
            f"[R2] COMPLETE | max_observed={max_observed} | second_outcome={second_outcome} | "
            f"ccu_end: {format_ccu(ccu_end)} | spent={spent:.4f} units",
            flush=True,
        )
        return 0


if __name__ == "__main__":
    sys.exit(run_r2())
