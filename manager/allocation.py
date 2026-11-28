"""Colab VM allocation: the retried `colab new` loop, which machine on the account an allocation may take as
its own, and reconciliation after a manager restart (logic layer).

Never mutates deploy/machine state directly: the caller gives the account's exclusion, the endpoints its records
hold, and the way to record an adopted endpoint (AccountClaims), and persists the AllocationResult (N1).

Every `colab new` asks under a fresh notebook ID (colab_cli/commands/session.py:167-169) and reconciles only within
its own run (colab_cli/client.py:286-313): an attempt whose answer was lost may still have been given a machine,
and only the account's list shows it. So before every new attempt, and once more at every end, the account is
looked at, and a machine found is taken by one rule (adoptable) inside the account's exclusion.
"""

from __future__ import annotations

import contextlib
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from manager import colab_lib, procs
from manager.colab_cmd import NewErrorKind, build_new_cmd, classify_new_error, new_error_cause
from manager.colab_lib import AuthExpiredError, CredentialsUnreachableError, ServerAssignment
from manager.contract import AllocationWaitReason

RETRY_INTERVAL_S = 180.0
MAX_ALLOC_WINDOW_S = 7200.0
# Attempts the wait continues after, and the reason the wait then shows.
_RETRIED: dict[NewErrorKind, AllocationWaitReason] = {
    NewErrorKind.unavailable_503: AllocationWaitReason.no_capacity,
    NewErrorKind.network: AllocationWaitReason.network,
    NewErrorKind.server_error: AllocationWaitReason.server_error,
}
# Said whenever the account could not be read after an attempt: that attempt may have been given a machine.
_MAYBE_UNMANAGED = "，账号下可能有一台未受管理的机器"
_RETRIED_NAMES: dict[NewErrorKind, str] = {
    NewErrorKind.unavailable_503: "没货（503）",
    NewErrorKind.network: "网络错误",
    NewErrorKind.server_error: "服务器暂时出错（502/504）",
}
# What a failed allocation says before Colab's own words when Colab refused it (412: too many sessions or a usage
# or capacity limit; 400: no quota or entitlement for the accelerator or its shape).
_COLAB_REFUSED = "Colab 拒绝了这次申请："


def colab_refused(output: str, *, high_mem: bool) -> str:
    """The failure of an allocation Colab refused (412 / 400): Colab's own answer as `colab new` printed it (the
    CLI's line, or the assignment call's HTTP status), and whether the high-memory shape was asked for. The manager
    sets no machine count of its own unless the account has one (placement.fit)."""
    shape = "（本次以高内存规格申请，--high-mem；没有该规格资格的账号会被拒绝）" if high_mem else ""
    return f"{_COLAB_REFUSED}{new_error_cause(output)}{shape}"


@dataclass(frozen=True)
class AllocationResult:
    ok: bool
    assignment: ServerAssignment | None = None  # with cancelled: a machine found at the end, to be released
    assignments_after: tuple[ServerAssignment, ...] | None = None
    error: str | None = None
    cancelled: bool = False
    auth_expired: bool = False
    # The account could not be read after the last attempt: a machine may exist unmanaged (said in `error`,
    # which the record shows even when the allocation ended as cancelled).
    unconfirmed: bool = False


@dataclass(frozen=True)
class AccountClaims:
    """How allocations on one account stay out of each other's way (given by the deploy layer)."""

    # At most one allocation of the account at a time inside "look, attempt, record what was adopted"; the
    # waits between attempts are outside it.
    exclusive: Callable[[], AbstractContextManager[Any]] = contextlib.nullcontext
    # Endpoints held by any machine record of this manager.
    held_endpoints: Callable[[], set[str]] = field(default=set)
    # Records an adopted endpoint on this allocation's machine record (called inside `exclusive`).
    claim: Callable[[ServerAssignment], None] = lambda _assignment: None


def requested_accelerator(gpu: str | None) -> str:
    """The accelerator the account list shows for a machine allocated for `gpu` (None: a CPU runtime)."""
    return gpu or "NONE"


def adoptable(
    after: Sequence[ServerAssignment], *, before_endpoints: frozenset[str], held_endpoints: set[str], accelerator: str
) -> list[ServerAssignment]:
    """The one rule for which listed machine an allocation may take as its own: not on the account when this
    manager first looked for the allocation, held by no machine record of this manager, and of the accelerator
    the allocation asked for (the account list carries it per entry)."""
    return [
        a for a in after
        if a.endpoint not in before_endpoints and a.endpoint not in held_endpoints and a.accelerator == accelerator
    ]


def _take(
    after: Sequence[ServerAssignment],
    *,
    before_endpoints: frozenset[str],
    accelerator: str,
    claims: AccountClaims,
    sessions_path: Path,
    session_name: str,
    adopt_fn: Callable[[Path, str, ServerAssignment], None],
    cancelled: bool,
    log: Callable[[str], None],
    own: str | None = None,
) -> AllocationResult | None:
    """Inside the account's exclusion: an adoptable machine is adopted and claimed (and, for a cancelled
    allocation, handed back to be released); none returns None. `own` is the endpoint a successful `colab new`
    of this allocation recorded: taken when adoptable. Otherwise (a look, where nothing names the owner) any
    adoptable machine serves (two allocations of one GPU on one account that both lost an answer find each
    other's machine too): the first by endpoint. What is left is named in the log. One take ends the
    allocation, and the claim refuses an endpoint another record holds, so an allocation never takes two
    machines and two allocations never take one."""
    found = adoptable(
        after, before_endpoints=before_endpoints, held_endpoints=claims.held_endpoints(), accelerator=accelerator
    )
    after_tuple = tuple(after)
    if own is not None and own not in {a.endpoint for a in found}:
        log(f"本次 colab new 记录的机器 {own} 不在可接管之列（不在账号列表中、申请前已在账号下，或已属于其他机器记录）")
    if not found:
        return None
    chosen = next((a for a in found if a.endpoint == own), None) or min(found, key=lambda a: a.endpoint)
    left = sorted(a.endpoint for a in found if a is not chosen)
    if left:
        log(f"另有 {len(left)} 台可接管的 {accelerator} 机器未接管：{'、'.join(left)}；"
            "它们会出现在未受管理机器列表中（同账号仍有机器在申请时，可能先被该申请接管）")
    adopt_fn(sessions_path, session_name, chosen)
    claims.claim(chosen)
    if cancelled:
        return AllocationResult(
            ok=False, cancelled=True, assignment=chosen, assignments_after=after_tuple,
            error=f"用户取消申请；申请期间已分配的机器 {chosen.endpoint} 随即释放",
        )
    return AllocationResult(ok=True, assignment=chosen, assignments_after=after_tuple)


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
    get_local_fn: Callable[[Path, str], ServerAssignment | None] = colab_lib.get_local_session,
    check_credentials_fn: Callable[[Path], None] = colab_lib.check_credentials,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    clock_fn: Callable[[], float] = time.time,
    wait_fn: Callable[[threading.Event, float], bool] = threading.Event.wait,
    retry_interval_s: float = RETRY_INTERVAL_S,
    max_window_s: float = MAX_ALLOC_WINDOW_S,
    claims: AccountClaims = AccountClaims(),
    on_snapshot: Callable[[frozenset[str]], None] | None = None,
    on_attempt: Callable[[int, float | None, float, AllocationWaitReason | None], None] | None = None,
    on_pid: Callable[[int], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> AllocationResult:
    """Snapshot the account -> `colab new`, retried for up to two hours -> take the machine it was given.

    The snapshot is handed to `on_snapshot` (to be saved) before anything else happens, so a restart always
    knows what was on the account before any attempt of this allocation.

    One attempt is one `colab new`, whose own retry re-posts the same request under one notebook ID until it is
    assigned or its retries run out. After an attempt answered 503, 502 / 504, or failed underneath HTTP, the
    loop waits `retry_interval_s` (outside the account's exclusion). Before every attempt, the first one too,
    it looks at the account inside the exclusion and takes a machine it may (adoptable), or starts the attempt. When `colab new` reports a failed
    refresh of the credentials without its cause, they are checked by refreshing them (check_credentials_fn):
    only a refusal marks the account; Google not reached, or a refresh that works, is a network error. A 401 /
    403 answered by the assignment call marks the account at once. Every end looks at the account
    once more: a machine found is taken (released if the allocation was cancelled)."""
    log = on_log or (lambda _m: None)
    label, accelerator = gpu or "CPU", requested_accelerator(gpu)
    try:
        before = list_fn(cred_path)
    except AuthExpiredError as exc:
        return AllocationResult(ok=False, error=str(exc), auth_expired=True)
    except Exception as exc:  # noqa: BLE001
        return AllocationResult(ok=False, error=f"申请前查询服务器列表失败：{exc}")

    before_endpoints = frozenset(a.endpoint for a in before)
    if on_snapshot:
        on_snapshot(before_endpoints)
    deadline = clock_fn() + max_window_s
    retried = {kind: 0 for kind in _RETRIED}
    last_cause = {kind: "" for kind in _RETRIED}
    attempt = 0

    def take(after: Sequence[ServerAssignment], own: str | None = None) -> AllocationResult | None:
        return _take(
            after, before_endpoints=before_endpoints, accelerator=accelerator, claims=claims,
            sessions_path=sessions_path, session_name=session_name, adopt_fn=adopt_fn,
            cancelled=cancel_event.is_set(), log=log, own=own,
        )

    def recorded() -> tuple[bool, ServerAssignment | None]:
        """(read, the session's local record): `colab new` writes it under the session's name only when it
        succeeds, after its own reconcile (colab_cli/commands/session.py:215-232)."""
        try:
            return True, get_local_fn(sessions_path, session_name)
        except Exception as exc:  # noqa: BLE001 - the take then cannot tell this run's machine; it is logged
            log(f"读取本次会话的本地记录失败（{exc}），无法据此认出本次申请的机器")
            return False, None

    def lost_answer(found: AllocationResult) -> AllocationResult:
        if found.assignment is not None:
            log(f"账号下有一台申请结果未送达的 {accelerator} 机器 {found.assignment.endpoint}"
                + ("，申请已取消，随即释放" if found.cancelled else "，直接接管"))
        return found

    def unreadable(error: str, *, auth_expired: bool = False) -> AllocationResult:
        """The account could not be read: after an attempt, that attempt may have been given a machine."""
        if not attempt:
            return AllocationResult(ok=False, error=error, auth_expired=auth_expired)
        return AllocationResult(ok=False, error=f"{error}{_MAYBE_UNMANAGED}", auth_expired=auth_expired, unconfirmed=True)

    def ended(result: AllocationResult) -> AllocationResult:
        """Every end looks at the account once more, inside the exclusion."""
        with claims.exclusive():
            try:
                after = list_fn(cred_path)
            except AuthExpiredError as exc:
                return replace(
                    result, auth_expired=True, unconfirmed=True,
                    error=f"{result.error}；结束时查询账号授权失效（{exc}）{_MAYBE_UNMANAGED}",
                )
            except Exception as exc:  # noqa: BLE001
                return replace(
                    result, unconfirmed=True, error=f"{result.error}；结束时无法查询账号（{exc}）{_MAYBE_UNMANAGED}"
                )
            found = take(after)
        return lost_answer(found) if found is not None else replace(result, assignments_after=tuple(after))

    def finish(result: AllocationResult) -> AllocationResult:
        """An end after an attempt looks at the account once more; before any, nothing there is this one's."""
        return ended(result) if attempt else result

    def window_ended() -> AllocationResult:
        parts = [f"{retried[NewErrorKind.unavailable_503]} 次没货（503）"]
        for kind in (NewErrorKind.network, NewErrorKind.server_error):
            if retried[kind]:
                parts.append(f"{retried[kind]} 次{_RETRIED_NAMES[kind]}（最后一次：{last_cause[kind]}）")
        return AllocationResult(ok=False, error=f"2 小时内未申请到 {label}（共 {attempt} 次申请：{'，'.join(parts)}）")

    cancelled_result = AllocationResult(ok=False, cancelled=True, error="用户取消申请")
    while True:
        end: AllocationResult | None = None
        wait_reason: AllocationWaitReason | None = None
        what = ""
        with claims.exclusive():
            if cancel_event.is_set():
                end = cancelled_result
            else:
                # Before every attempt, the first one too: the account may hold a machine this allocation can
                # take (one an earlier attempt was given, or another allocation of this GPU, both answers lost).
                try:
                    after = list_fn(cred_path)
                except AuthExpiredError as exc:
                    return unreadable(f"查询服务器列表时授权失效（{exc}）", auth_expired=True)
                except Exception as exc:  # noqa: BLE001
                    wait_reason = AllocationWaitReason.network
                    what = f"查询服务器列表失败（{exc}），查清之前不发起新的申请"
                else:
                    found = take(after)
                    if found is not None:
                        return lost_answer(found)
            if end is None and wait_reason is None:
                attempt += 1
                if on_attempt:
                    on_attempt(attempt, None, deadline, None)
                try:
                    argv, env = build_new_cmd(
                        colab_bin, cred_path, sessions_path, session_name=session_name, gpu=gpu, high_mem=high_mem
                    )
                except Exception as exc:  # noqa: BLE001
                    return AllocationResult(ok=False, error=f"构造 colab new 命令失败：{exc}")
                log(f"第 {attempt} 次申请 {label}（会话 {session_name}）")
                prior = recorded()  # a record already there is not this attempt's
                proc = popen_fn(
                    argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, start_new_session=True,
                )
                if on_pid and getattr(proc, "pid", None):
                    on_pid(int(proc.pid))
                rc, output, cancelled = _wait_process_cancellable(proc, cancel_event)
                kind = classify_new_error(rc, output)
                if cancelled:
                    end = cancelled_result
                elif kind == NewErrorKind.ok:
                    try:
                        after = list_fn(cred_path)
                    except AuthExpiredError as exc:
                        return unreadable(f"申请后查询服务器列表时授权失效（{exc}）", auth_expired=True)
                    except Exception as exc:  # noqa: BLE001
                        return unreadable(f"申请后查询服务器列表失败（{exc}）")
                    now = recorded()
                    mine = now[1] if prior[0] and now[0] and now[1] is not None and now[1] != prior[1] else None
                    found = take(after, own=mine.endpoint if mine is not None else None)
                    return found if found is not None else AllocationResult(
                        ok=False, assignments_after=tuple(after),
                        error=f"colab new 成功，但服务器列表里没有属于本次申请的 {accelerator} 机器",
                    )
                else:
                    end, wait_reason, what = _after_failure(
                        kind, rc, output, attempt=attempt, label=label, high_mem=high_mem, cred_path=cred_path,
                        check_credentials_fn=check_credentials_fn, retried=retried, last_cause=last_cause,
                    )
        if end is not None:
            return finish(end)
        assert wait_reason is not None
        next_at = clock_fn() + retry_interval_s
        if next_at >= deadline:
            return finish(window_ended())
        log(f"{what}，{int(retry_interval_s)} 秒后第 {attempt + 1} 次重试（先查看账号下是否已有本次申请的机器）")
        if on_attempt:
            on_attempt(attempt, next_at, deadline, wait_reason)
        if wait_fn(cancel_event, retry_interval_s):
            return finish(cancelled_result)


def _after_failure(
    kind: NewErrorKind,
    rc: int,
    output: str,
    *,
    attempt: int,
    label: str,
    high_mem: bool,
    cred_path: Path,
    check_credentials_fn: Callable[[Path], None],
    retried: dict[NewErrorKind, int],
    last_cause: dict[NewErrorKind, str],
) -> tuple[AllocationResult | None, AllocationWaitReason | None, str]:
    """A failed attempt: (the allocation's end, None, "") or (None, the wait's reason, what to log)."""
    tail = output.strip()[-200:]
    cause = new_error_cause(output)
    if kind == NewErrorKind.auth_unconfirmed:
        # A failed refresh reported without its cause; refresh the manager's way for the evidence.
        try:
            check_credentials_fn(cred_path)
        except AuthExpiredError as exc:
            return AllocationResult(ok=False, auth_expired=True, error=f"授权失效：{tail}（刷新凭据确认：{exc}）"), None, ""
        except CredentialsUnreachableError as exc:
            kind, cause = NewErrorKind.network, f"{cause}（刷新凭据时：{exc}）"
        except Exception as exc:  # noqa: BLE001 - neither evidence: end loudly with both
            return AllocationResult(ok=False, error=f"colab new 报告凭据刷新失败，且无法核实：{exc}；{cause}"), None, ""
        else:
            kind, cause = NewErrorKind.network, f"{cause}（凭据刷新正常，按网络问题重试）"
    if kind in _RETRIED:
        retried[kind] += 1
        last_cause[kind] = cause
        what = {
            NewErrorKind.unavailable_503: f"{label} 暂时没货（503）",
            NewErrorKind.network: f"第 {attempt} 次申请遇到网络错误：{cause}",
            NewErrorKind.server_error: f"第 {attempt} 次申请时 Colab 服务器暂时出错：{cause}",
        }[kind]
        return None, _RETRIED[kind], what
    if kind == NewErrorKind.auth_error:
        return AllocationResult(ok=False, auth_expired=True, error=f"授权失效：{tail}"), None, ""
    if kind in (NewErrorKind.too_many_412, NewErrorKind.rejected_400):
        return AllocationResult(ok=False, error=colab_refused(output, high_mem=high_mem)), None, ""
    return AllocationResult(ok=False, error=f"colab new 失败（code {rc}）：{tail}"), None, ""


def wait_restarted_allocation(
    *,
    pid: int | None,
    session_name: str,
    gpu: str | None,
    before_endpoints: set[str],
    cred_path: Path,
    sessions_path: Path,
    cancel_event: threading.Event,
    is_matching_fn: Callable[[int, Sequence[str]], bool] = procs.is_matching_process,
    terminate_fn: Callable[..., bool] = procs.terminate_verified,
    list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
    adopt_fn: Callable[[Path, str, ServerAssignment], None] = colab_lib.adopt_session,
    claims: AccountClaims = AccountClaims(),
    on_log: Callable[[str], None] | None = None,
    poll_interval_s: float = 0.2,
) -> AllocationResult:
    """On manager restart, wait for an in-flight cmdline-verified `colab new` PID, then look at the account once
    and take this allocation's machine by the same rule (released if the allocation was cancelled)."""
    tokens = ["new", session_name]
    cancelled = False
    if pid is not None and pid > 0:
        while is_matching_fn(pid, tokens):
            if cancel_event.is_set():
                terminate_fn(pid, tokens, kill_pg=True)
                break
            cancel_event.wait(poll_interval_s)
    cancelled = cancel_event.is_set()
    accelerator = requested_accelerator(gpu)
    with claims.exclusive():
        try:
            after = list_fn(cred_path)
        except AuthExpiredError as exc:
            return AllocationResult(
                ok=False, auth_expired=True, cancelled=cancelled, unconfirmed=True,
                error=f"重启接管查询服务器列表时授权失效（{exc}）{_MAYBE_UNMANAGED}",
            )
        except Exception as exc:  # noqa: BLE001
            return AllocationResult(
                ok=False, cancelled=cancelled, unconfirmed=True,
                error=f"重启接管查询服务器列表失败（{exc}）{_MAYBE_UNMANAGED}",
            )
        found = _take(
            after, before_endpoints=frozenset(before_endpoints), accelerator=accelerator, claims=claims,
            sessions_path=sessions_path, session_name=session_name, adopt_fn=adopt_fn, cancelled=cancelled,
            log=on_log or (lambda _m: None),
        )
    if found is not None:
        return found
    if cancelled:
        return AllocationResult(ok=False, cancelled=True, assignments_after=tuple(after), error="重启后取消申请")
    return AllocationResult(
        ok=False, assignments_after=tuple(after), error=f"重启接管：服务器列表里没有属于本次申请的 {accelerator} 机器"
    )
