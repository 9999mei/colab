"""Unified idempotent release routines (stop_machine & unassign_endpoint).

Shares one unassign + fresh list_assignments confirmation helper.
Returns structured results without mutating machine or account state (N1).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from manager import colab_lib, procs
from manager.colab_lib import AuthExpiredError, ServerAssignment
from manager.contract import ApiError, ErrorCode
from manager.ssh_link import MachineSshTarget, MasterMissing, SshCommandError, SshLink


@dataclass(frozen=True)
class StopResult:
    ok: bool
    assignments_after: tuple[ServerAssignment, ...] | None = None
    error: str | None = None
    local_removed: bool = False
    auth_expired: bool = False


@dataclass(frozen=True)
class UnassignEndpointResult:
    released: bool
    assignments_after: tuple[ServerAssignment, ...] | None = None
    error: str | None = None


def _unassign_and_confirm(
    cred_path: Path,
    endpoint: str,
    *,
    unassign_fn: Callable[[Path, str], None] = colab_lib.unassign,
    list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
) -> tuple[bool, tuple[ServerAssignment, ...] | None, str | None, bool]:
    """Call unassign(endpoint) then confirm disappearance via a fresh successful list_assignments()."""
    try:
        unassign_fn(cred_path, endpoint)
    except AuthExpiredError as exc:
        return False, None, f"账号授权已过期：{exc}", True
    except Exception as exc:  # noqa: BLE001
        return False, None, f"unassign({endpoint}) 失败：{exc}", False

    try:
        fresh = list_fn(cred_path)
    except AuthExpiredError as exc:
        return False, None, f"确认服务器列表时授权已过期：{exc}", True
    except Exception as exc:  # noqa: BLE001
        return False, None, f"确认服务器列表失败：{exc}", False

    fresh_tuple = tuple(fresh)
    if any(a.endpoint == endpoint for a in fresh_tuple):
        return False, fresh_tuple, f"会话 {endpoint} 仍在服务器列表中，未确认释放", False
    return True, fresh_tuple, None, False


def stop_machine(
    *,
    session_name: str,
    endpoint: str | None,
    exec_pid: int | None,
    cred_path: Path,
    sessions_path: Path,
    ssh_target: MachineSshTarget | None,
    forward_sockets: Sequence[Path],
    ssh: SshLink,
    stop_worker_and_reconnect: Callable[[], None],
    terminate_fn: Callable[..., bool] = procs.terminate_verified,
    unassign_fn: Callable[[Path, str], None] = colab_lib.unassign,
    list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
    remove_local_fn: Callable[[Path, str], None] = colab_lib.remove_local_session,
) -> StopResult:
    """Ordered release sequence (logic §4.1-4):
    1. Stop worker & reconnect loop (caller already set route to releasing)
    2. Kill local `colab exec` process after cmdline verification
    3. Exit SSH master (`-O exit`) and remove local forward sockets
    4. `unassign(endpoint)` + fresh `list_assignments()` confirmation
    5. Remove local `sessions.json` record ONLY after master/reconnect stopped & release confirmed
    """
    stop_worker_and_reconnect()

    if exec_pid is not None and exec_pid > 0:
        terminate_fn(exec_pid, ["exec", session_name], kill_pg=True)

    if ssh_target is not None:
        try:
            ssh.exit_master(ssh_target)
        except (MasterMissing, SshCommandError):
            pass
        ssh_target.master_socket.unlink(missing_ok=True)

    for sock in forward_sockets:
        sock.unlink(missing_ok=True)

    assignments_after: tuple[ServerAssignment, ...] | None = None
    if endpoint:
        ok, assignments_after, err, auth_exp = _unassign_and_confirm(
            cred_path, endpoint, unassign_fn=unassign_fn, list_fn=list_fn
        )
        if not ok:
            return StopResult(
                ok=False,
                assignments_after=assignments_after,
                error=err,
                local_removed=False,
                auth_expired=auth_exp,
            )

    remove_local_fn(sessions_path, session_name)
    return StopResult(
        ok=True,
        assignments_after=assignments_after,
        error=None,
        local_removed=True,
        auth_expired=False,
    )


def unassign_endpoint(
    *,
    account: str,
    endpoint: str,
    cred_path: Path,
    is_managed_or_in_window: bool,
    in_unmanaged_list: bool,
    auth_expired: bool,
    unassign_fn: Callable[[Path, str], None] = colab_lib.unassign,
    list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
) -> UnassignEndpointResult:
    """Synchronously release an unmanaged endpoint using the shared unassign + confirm helper."""
    if is_managed_or_in_window:
        raise ApiError(
            ErrorCode.not_unmanaged,
            f"会话 {endpoint} 属于本管理器记录或正在申请窗口中，不能按未受管理机器释放",
        )
    if auth_expired:
        raise ApiError(
            ErrorCode.reauth_required,
            f"账号 {account} 授权已过期，请先重新授权后再释放",
        )
    if not in_unmanaged_list:
        raise ApiError(
            ErrorCode.not_found,
            f"会话 {endpoint} 不在账号 {account} 最近一次未受管理列表中",
        )

    ok, fresh, err, _auth_exp = _unassign_and_confirm(
        cred_path, endpoint, unassign_fn=unassign_fn, list_fn=list_fn
    )
    return UnassignEndpointResult(released=ok, assignments_after=fresh, error=err)
