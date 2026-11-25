"""Stateless Colab VM allocation retries, snapshot adoption, and restart PID reconciliation.

Never mutates deploy/machine state directly; returns AllocationResult for deploy.py to persist (N1).
"""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from manager import colab_cmd, colab_lib, procs
from manager.colab_cmd import NewErrorKind, build_new_cmd, classify_new_error
from manager.colab_lib import AuthExpiredError, ServerAssignment

RETRY_INTERVAL_S = 180.0
MAX_ALLOC_WINDOW_S = 7200.0


@dataclass(frozen=True)
class AllocationResult:
    ok: bool
    assignment: ServerAssignment | None = None
    assignments_after: tuple[ServerAssignment, ...] | None = None
    error: str | None = None
    cancelled: bool = False
    auth_expired: bool = False


def diff_new_assignments(
    before_endpoints: set[str], after: Sequence[ServerAssignment]
) -> list[ServerAssignment]:
    return [a for a in after if a.endpoint not in before_endpoints]


def reconcile_snapshot(
    before_endpoints: set[str],
    after: Sequence[ServerAssignment],
    *,
    sessions_path: Path,
    session_name: str,
    adopt_fn: Callable[[Path, str, ServerAssignment], None] = colab_lib.adopt_session,
) -> AllocationResult:
    """Adopt exactly 1 newly appeared server assignment; leave >=2 untouched as unmanaged."""
    added = diff_new_assignments(before_endpoints, after)
    after_tuple = tuple(after)
    if len(added) == 1:
        chosen = added[0]
        adopt_fn(sessions_path, session_name, chosen)
        return AllocationResult(
            ok=True, assignment=chosen, assignments_after=after_tuple
        )
    if len(added) >= 2:
        return AllocationResult(
            ok=False,
            assignments_after=after_tuple,
            error=(
                f"申请窗口内出现 {len(added)} 台新机器，无法唯一接管；"
                "均保持不动，请在未受管理机器列表中检查并释放"
            ),
        )
    return AllocationResult(
        ok=False,
        assignments_after=after_tuple,
        error="colab new 结束后服务器列表未出现新机器",
    )


def _wait_process_cancellable(
    proc: Any,
    cancel_event: threading.Event,
    *,
    poll_interval_s: float = 0.05,
    on_cancel_kill: Callable[[Any], None] | None = None,
) -> tuple[int, str, bool]:
    """Wait for a Popen-like process while honoring cancel_event."""
    while proc.poll() is None:
        if cancel_event.is_set():
            if on_cancel_kill is not None:
                on_cancel_kill(proc)
            else:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                out, err = proc.communicate(timeout=5)
            except Exception:  # noqa: BLE001
                try:
                    proc.kill()
                except OSError:
                    pass
                out, err = ("", "")
            return proc.returncode if proc.returncode is not None else -1, f"{out or ''}{err or ''}", True
        cancel_event.wait(poll_interval_s)
    out, err = proc.communicate()
    return int(proc.returncode or 0), f"{out or ''}{err or ''}", False


def run_allocation(
    *,
    colab_bin: Path,
    cred_path: Path,
    sessions_path: Path,
    session_name: str,
    gpu: str | None,
    high_mem: bool,
    cancel_event: threading.Event,
    list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
    adopt_fn: Callable[[Path, str, ServerAssignment], None] = colab_lib.adopt_session,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    clock_fn: Callable[[], float] = time.time,
    retry_interval_s: float = RETRY_INTERVAL_S,
    max_window_s: float = MAX_ALLOC_WINDOW_S,
    on_attempt: Callable[[int, float | None, float], None] | None = None,
    on_pid: Callable[[int, set[str]], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> AllocationResult:
    """Snapshot list_assignments -> colab new (503 retry <=2h) -> snapshot diff -> adopt_session.

    One attempt is one `colab new`, whose own retry re-posts the same request under one notebook ID
    (reconciling an uncertain POST first) until it is assigned or its retries run out; after an attempt
    that ends out of stock the manager waits `retry_interval_s` and starts the next one."""
    log = on_log or (lambda _m: None)
    try:
        before = list_fn(cred_path)
    except AuthExpiredError as exc:
        return AllocationResult(ok=False, error=str(exc), auth_expired=True)
    except Exception as exc:  # noqa: BLE001
        return AllocationResult(ok=False, error=f"申请前查询服务器列表失败：{exc}")

    before_endpoints = {a.endpoint for a in before}
    deadline = clock_fn() + max_window_s
    attempt = 0

    while not cancel_event.is_set():
        attempt += 1
        if on_attempt:
            on_attempt(attempt, None, deadline)
        try:
            argv, env = build_new_cmd(
                colab_bin, cred_path, sessions_path, session_name=session_name, gpu=gpu, high_mem=high_mem
            )
        except Exception as exc:  # noqa: BLE001
            return AllocationResult(ok=False, error=f"构造 colab new 命令失败：{exc}")

        log(f"第 {attempt} 次申请 {gpu or 'CPU'}（会话 {session_name}）")
        proc = popen_fn(
            argv,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        if on_pid and getattr(proc, "pid", None):
            on_pid(int(proc.pid), before_endpoints)

        rc, output, cancelled = _wait_process_cancellable(proc, cancel_event)
        if cancelled:
            return AllocationResult(ok=False, cancelled=True, error="用户取消申请")

        kind = classify_new_error(rc, output)
        if kind == NewErrorKind.ok:
            try:
                after = list_fn(cred_path)
            except AuthExpiredError as exc:
                return AllocationResult(ok=False, error=str(exc), auth_expired=True)
            except Exception as exc:  # noqa: BLE001
                return AllocationResult(ok=False, error=f"申请后查询服务器列表失败：{exc}")
            return reconcile_snapshot(
                before_endpoints,
                after,
                sessions_path=sessions_path,
                session_name=session_name,
                adopt_fn=adopt_fn,
            )

        if kind == NewErrorKind.unavailable_503:
            now = clock_fn()
            next_at = now + retry_interval_s
            if next_at >= deadline:
                return AllocationResult(
                    ok=False,
                    error=f"2 小时内未申请到 {gpu or 'CPU'}（累计 {attempt} 次 503）",
                )
            log(f"{gpu or 'CPU'} 暂时没货（503），{int(retry_interval_s)} 秒后第 {attempt + 1} 次重试")
            if on_attempt:
                on_attempt(attempt, next_at, deadline)
            if cancel_event.wait(retry_interval_s):
                return AllocationResult(ok=False, cancelled=True, error="用户取消申请")
            continue

        if kind == NewErrorKind.too_many_412:
            return AllocationResult(ok=False, error=f"412 会话数达上限或临时限流：{output.strip()[-200:]}")
        if kind == NewErrorKind.rejected_400:
            shape = "（以高内存规格申请，--high-mem；没有该规格资格的账号会被拒绝）" if high_mem else ""
            return AllocationResult(ok=False, error=f"400 后端拒绝所选 GPU{shape}：{output.strip()[-200:]}")
        if kind == NewErrorKind.auth_error:
            return AllocationResult(
                ok=False, auth_expired=True, error=f"授权失效：{output.strip()[-200:]}"
            )
        return AllocationResult(ok=False, error=f"colab new 失败（code {rc}）：{output.strip()[-200:]}")

    return AllocationResult(ok=False, cancelled=True, error="用户取消申请")


def wait_restarted_allocation(
    *,
    pid: int | None,
    session_name: str,
    before_endpoints: set[str],
    cred_path: Path,
    sessions_path: Path,
    cancel_event: threading.Event,
    is_matching_fn: Callable[[int, Sequence[str]], bool] = procs.is_matching_process,
    terminate_fn: Callable[..., bool] = procs.terminate_verified,
    list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
    adopt_fn: Callable[[Path, str, ServerAssignment], None] = colab_lib.adopt_session,
    poll_interval_s: float = 0.2,
) -> AllocationResult:
    """On manager restart, wait for an in-flight cmdline-verified `colab new` PID then reconcile."""
    tokens = ["new", session_name]
    if pid is not None and pid > 0:
        while is_matching_fn(pid, tokens):
            if cancel_event.is_set():
                terminate_fn(pid, tokens, kill_pg=True)
                return AllocationResult(ok=False, cancelled=True, error="重启后取消申请")
            cancel_event.wait(poll_interval_s)

    if cancel_event.is_set():
        return AllocationResult(ok=False, cancelled=True, error="重启后取消申请")

    try:
        after = list_fn(cred_path)
    except AuthExpiredError as exc:
        return AllocationResult(ok=False, error=str(exc), auth_expired=True)
    except Exception as exc:  # noqa: BLE001
        return AllocationResult(ok=False, error=f"重启接管查询服务器列表失败：{exc}")

    return reconcile_snapshot(
        before_endpoints,
        after,
        sessions_path=sessions_path,
        session_name=session_name,
        adopt_fn=adopt_fn,
    )
