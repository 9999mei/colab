"""Taking over a machine started from the Colab web page: the inspection and the take-over's guard (business).

The inspection opens its own SSH connection to an unmanaged machine under an id and a session record of its
own, runs the one read-only script (manager/vm_inspect.py), and always ends that connection and removes the
record again. Colab allows one SSH session per machine (README §8), so ending it must be certain: what
`exit_master` leaves running is ended by signal, found by its command line (procs.end_matching); and an
inspection whose connection had to be ended that way yields no result, because Colab may hold the session
slot until it notices (the next inspection, which must connect, proves it free again). OpenSSH's `-O exit`
returns before the master has exited, and the bridge ends only after the master drops it, so the inspection's
processes first get SELF_EXIT_WAIT_S to end on their own; only what is still there then is ended by signal.

One inspection or take-over at a time per (account, endpoint): the take-over holds that lock from its fresh
list through its claim, so its own setup never meets an inspection's connection, and after the claim no
inspection starts (the machine is managed). Lock order: this lock, then the deploy lock.

Only an accepted result (no refusal) is kept, in memory, for INSPECTION_TTL_S; a take-over needs one and
consumes it. A refused result is answered and forgotten: the user may free the GPU memory or stop the agent,
and the next press inspects again.
"""

from __future__ import annotations

import secrets
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from manager import colab_lib, procs, vm, vm_inspect
from manager.catalog import GpuSpec
from manager.colab_lib import ServerAssignment
from manager.config import Config
from manager.contract import ActionView, ApiError, ErrorCode, InspectionView
from manager.deploy_models import TakeoverFacts
from manager.ssh_link import MachineSshTarget, MasterMissing, PrecheckFailedError, PrecheckProof, SshCommandError, SshLink

INSPECTION_TTL_S = 600.0
TAKEOVER_MAX_USED_GIB = 1.0
OPEN_MASTER_TIMEOUT_S = 60.0
# How long the inspection's master and bridge get to end on their own after the close, before they are signalled.
SELF_EXIT_WAIT_S = 5.0
# Accelerators the account list carries for a machine with no NVIDIA GPU (colab_cli client.Accelerator).
NOT_GPU_ACCELERATORS = frozenset({"NONE", "V5E1", "V6E1"})
INSPECTION_ID_PREFIX = "insp-"
INSPECTION_SESSION_PREFIX = f"cm-{INSPECTION_ID_PREFIX}"
FORCED_CLOSE_MESSAGE = "这次检查的连接未能正常关闭，请过几分钟再检查这台机器"
EXPIRED_MESSAGE = "检查结果已过期或不存在，请重新检查这台机器"
# What reaching and reading the machine can fail with; anything else is a fault and propagates.
_INSPECTION_FAILURES = (SshCommandError, PrecheckFailedError, MasterMissing, subprocess.TimeoutExpired,
                        vm.VmProtocolError, OSError)


def offered(accelerator: str) -> ActionView:
    """Whether a listed machine is offered for take-over at all, decided from the account list alone."""
    if accelerator in NOT_GPU_ACCELERATORS:
        return ActionView(allowed=False, reason="不是 NVIDIA GPU 机器，不能接管")
    return ActionView(allowed=True, reason=None)


def refusal(inspection: vm_inspect.Inspection) -> str | None:
    """Why the measured machine cannot be taken over, or None."""
    if not inspection.gpus:
        return f"没有 NVIDIA GPU（{inspection.gpu_note}）"
    if len(inspection.gpus) > 1:
        return f"有 {len(inspection.gpus)} 块 GPU，只支持 1 块"
    used_gib = inspection.gpus[0].used_mib / 1024
    if used_gib > TAKEOVER_MAX_USED_GIB:
        return f"显存已被占用 {used_gib:.1f} GiB"
    if inspection.agent_pid is not None:  # never truthiness: the lock table can report pid 0 or -1
        return f"机器上有正在运行的代理（部署 {inspection.agent_deployment_id or '未知'}）"
    return None


def _gib(n_bytes: float) -> float:
    return round(n_bytes / 1024**3, 2)


def gpu_figure(inspection: vm_inspect.Inspection, accelerator: str) -> GpuSpec:
    """The one GPU figure a taken-over machine is judged and planned on: the listed id, the measured memory
    total, and the measured free disk (for a machine refusal() accepted: exactly one GPU)."""
    gpu = inspection.gpus[0]
    return GpuSpec(
        id=accelerator,
        vram_gib=_gib(gpu.total_mib * 1024**2),
        disk_gib=_gib(inspection.disk_free_bytes),
        disk_estimated=False,
    )


@dataclass(frozen=True)
class InspectionResult:
    account: str
    endpoint: str
    accelerator: str
    inspection: vm_inspect.Inspection
    inspected_at: float
    expires_at: float
    refusal: str | None

    def view(self) -> InspectionView:
        insp = self.inspection
        first = insp.gpus[0] if insp.gpus else None
        return InspectionView(
            account=self.account,
            endpoint=self.endpoint,
            accelerator=self.accelerator,
            gpu_name=first.name if first else None,
            gpu_count=len(insp.gpus),
            vram_total_gib=_gib(first.total_mib * 1024**2) if first else None,
            vram_used_gib=_gib(first.used_mib * 1024**2) if first else None,
            ram_total_gib=insp.ram_total_gib,
            disk_total_gib=_gib(insp.disk_total_bytes),
            disk_free_gib=_gib(insp.disk_free_bytes),
            agent_deployment_id=insp.agent_deployment_id if insp.agent_pid is not None else None,
            leftovers=list(insp.leftovers),
            inspected_at=self.inspected_at,
            expires_at=self.expires_at,
            refusal=self.refusal,
        )

    def facts(self) -> TakeoverFacts:
        """What the machine's record keeps of the measurement (MachineRecord.takeover); for an accepted
        machine (refusal() None: exactly one GPU)."""
        gpu = self.inspection.gpus[0]
        return TakeoverFacts(
            gpu_name=gpu.name,
            vram_total_gib=_gib(gpu.total_mib * 1024**2),
            vram_used_gib=_gib(gpu.used_mib * 1024**2),
            ram_total_gib=self.inspection.ram_total_gib,
            disk_total_gib=_gib(self.inspection.disk_total_bytes),
            disk_free_gib=_gib(self.inspection.disk_free_bytes),
            inspected_at=self.inspected_at,
        )


class TakeoverService:
    def __init__(
        self,
        *,
        config: Config,
        ssh: SshLink,
        account_emails: Callable[[], list[str]],
        refresh_account: Callable[[str], list[ServerAssignment]],
        listed_unmanaged: Callable[[str, str], ServerAssignment | None],
        is_being_released: Callable[[str, str], bool],
        adopt_fn: Callable[[Any, str, ServerAssignment], None] = colab_lib.adopt_session,
        get_local_fn: Callable[[Any, str], ServerAssignment | None] = colab_lib.get_local_session,
        remove_local_fn: Callable[[Any, str], None] = colab_lib.remove_local_session,
        remove_local_by_prefix_fn: Callable[..., list[str]] = colab_lib.remove_local_sessions,
        inspect_fn: Callable[[SshLink, MachineSshTarget], vm_inspect.Inspection] = vm_inspect.inspect,
        end_matching_fn: Callable[..., procs.EndResult] = procs.end_matching,
        new_id_fn: Callable[[], str] = lambda: secrets.token_hex(4),
        clock_fn: Callable[[], float] = time.time,
        log_fn: Callable[[str], None] = lambda _m: None,
    ) -> None:
        self._config = config
        self._ssh = ssh
        self._account_emails = account_emails
        self._refresh_account = refresh_account
        self._listed_unmanaged = listed_unmanaged
        self._is_being_released = is_being_released
        self._adopt = adopt_fn
        self._get_local = get_local_fn
        self._remove_local = remove_local_fn
        self._remove_local_by_prefix = remove_local_by_prefix_fn
        self._inspect = inspect_fn
        self._end_matching = end_matching_fn
        self._new_id = new_id_fn
        self._clock = clock_fn
        self._log = log_fn
        self._guard = threading.Lock()
        self._locks: dict[tuple[str, str], threading.Lock] = {}
        self._results: dict[tuple[str, str], InspectionResult] = {}

    # ---- the per-endpoint lock and the kept results ----

    def _endpoint_lock(self, account: str, endpoint: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault((account, endpoint), threading.Lock())

    def fresh_result(self, account: str, endpoint: str) -> InspectionResult | None:
        """The kept result for this machine while it has not expired."""
        with self._guard:
            result = self._results.get((account, endpoint))
            if result is not None and self._clock() >= result.expires_at:
                del self._results[(account, endpoint)]
                result = None
            return result

    def _keep_only_listed(self, account: str, listed: list[ServerAssignment]) -> None:
        live = {a.endpoint for a in listed}
        with self._guard:
            for key in [k for k in self._results if k[0] == account and k[1] not in live]:
                del self._results[key]

    def _usable_assignment(self, account: str, endpoint: str) -> ServerAssignment:
        """A fresh list of the account; the machine must be on it, unmanaged, not hidden, and offered."""
        if self._is_being_released(account, endpoint):
            raise ApiError(ErrorCode.not_unmanaged, f"这台机器正在释放：{endpoint}")
        listed = self._refresh_account(account)
        self._keep_only_listed(account, listed)
        if not any(a.endpoint == endpoint for a in listed):
            raise ApiError(ErrorCode.not_unmanaged, f"这台机器已不在账号下：{endpoint}")
        assignment = self._listed_unmanaged(account, endpoint)
        if assignment is None:
            raise ApiError(ErrorCode.not_unmanaged, f"这台机器不在未受管理机器列表中：{endpoint}")
        offer = offered(assignment.accelerator)
        if not offer.allowed:
            raise ApiError(ErrorCode.not_offered, offer.reason or "不能接管")
        return assignment

    # ---- the inspection ----

    def inspect(self, account: str, endpoint: str) -> InspectionResult:
        """Inspect an unmanaged machine, one at a time per machine; a kept result still fresh (one a request
        waiting on the lock finds, for instance) is answered as is once the machine is confirmed listed."""
        with self._endpoint_lock(account, endpoint):
            assignment = self._usable_assignment(account, endpoint)
            kept = self.fresh_result(account, endpoint)
            if kept is not None:
                return kept
            inspection = self._inspect_once(account, assignment)
            now = self._clock()
            result = InspectionResult(
                account=account,
                endpoint=endpoint,
                accelerator=assignment.accelerator,
                inspection=inspection,
                inspected_at=now,
                expires_at=now + INSPECTION_TTL_S,
                refusal=refusal(inspection),
            )
            if result.refusal is None:
                with self._guard:
                    self._results[(account, endpoint)] = result
            return result

    def _inspect_once(self, account: str, assignment: ServerAssignment) -> vm_inspect.Inspection:
        """Connect under an id of its own, run the script, and always end the connection and remove the session
        record again. A close that had to end anything by signal yields no result (module docstring)."""
        insp_id = f"{INSPECTION_ID_PREFIX}{self._new_id()}"
        target = MachineSshTarget(
            machine_id=insp_id,
            session_name=f"cm-{insp_id}",
            master_socket=self._config.master_socket(insp_id),
            colab_bin=self._config.colab_bin,
            ssh_bin=self._config.ssh_bin,
            cred_path=self._config.account_cred_path(account),
            sessions_path=self._config.account_sessions_path(account),
        )
        opened = False
        outcome: vm_inspect.Inspection | ApiError
        try:
            self._adopt(target.sessions_path, target.session_name, assignment)
            proof = PrecheckProof(
                local_record_exists=self._get_local(target.sessions_path, target.session_name) is not None,
                server_has_endpoint=True,  # from the fresh list taken under this machine's lock
                endpoint=assignment.endpoint,
                fresh_list=True,
            )
            self._ssh.open_master(target, proof, timeout=OPEN_MASTER_TIMEOUT_S)
            opened = True
            outcome = self._inspect(self._ssh, target)
        except _INSPECTION_FAILURES as exc:
            outcome = ApiError(ErrorCode.vm_unreachable, f"检查这台机器失败：{exc}")
        finally:
            try:
                clean = self._close(target, opened)
            finally:  # whatever the close met, nothing of this inspection stays on disk
                target.master_socket.unlink(missing_ok=True)
                self._remove_local(target.sessions_path, target.session_name)
        if not clean:
            raise ApiError(ErrorCode.vm_unreachable, FORCED_CLOSE_MESSAGE)
        if isinstance(outcome, ApiError):
            raise outcome
        return outcome

    def _close(self, target: MachineSshTarget, opened: bool) -> bool:
        """End the inspection's connection for certain; True when it closed cleanly: its exit worked (or it never
        opened) and nothing of it had to be ended by signal once it had had SELF_EXIT_WAIT_S to end."""
        clean = True
        if opened:
            try:
                self._ssh.exit_master(target)
            except (MasterMissing, SshCommandError) as exc:
                self._log(f"检查连接 {target.machine_id} 的 exit 失败：{exc}")
                clean = False
        for tokens in self._tokens(target):
            ended = self._end_matching(tokens, grace_s=SELF_EXIT_WAIT_S)
            if ended.signalled:
                clean = False
                self._log(f"检查连接 {target.machine_id} 留下的进程 {SELF_EXIT_WAIT_S:g} 秒内未自行结束，已结束：{list(ended.signalled)}")
            if ended.remaining:
                self._log(f"检查连接 {target.machine_id} 的进程未能结束：{list(ended.remaining)}")
        return clean

    def _tokens(self, target: MachineSshTarget) -> list[list[str]]:
        """The command-line tokens unique to this inspection's master and its bridge (the ProxyCommand that
        holds the WebSocket): the id, its socket path, and this account's sessions path."""
        return [
            ["-S", str(target.master_socket), f"{target.machine_id}.colab"],
            ["--proxy-mode", f"--config {target.sessions_path.resolve()}", f"-s {target.session_name}"],
        ]

    # ---- the take-over's guard ----

    def take_over(
        self,
        account: str,
        endpoint: str,
        claim: Callable[[ServerAssignment, GpuSpec, TakeoverFacts], str],
    ) -> str:
        """Under this machine's lock, through the claim: a fresh list, a kept result, then `claim` (the deploy
        layer's locked step). The result is consumed when the claim succeeds."""
        with self._endpoint_lock(account, endpoint):
            assignment = self._usable_assignment(account, endpoint)
            result = self._accepted_result(account, endpoint)
            machine_id = claim(assignment, gpu_figure(result.inspection, result.accelerator), result.facts())
            with self._guard:
                self._results.pop((account, endpoint), None)
            return machine_id

    def check_figure(self, account: str, endpoint: str) -> tuple[ServerAssignment, GpuSpec]:
        """For the take-over's fit check, from what is recorded (no lock, no list, no connection): the listed
        unmanaged machine and the figure of its kept inspection."""
        assignment = self._listed_unmanaged(account, endpoint)
        if assignment is None:
            raise ApiError(ErrorCode.not_unmanaged, f"这台机器不在未受管理机器列表中：{endpoint}")
        offer = offered(assignment.accelerator)
        if not offer.allowed:
            raise ApiError(ErrorCode.not_offered, offer.reason or "不能接管")
        result = self._accepted_result(account, endpoint)
        return assignment, gpu_figure(result.inspection, result.accelerator)

    def _accepted_result(self, account: str, endpoint: str) -> InspectionResult:
        result = self.fresh_result(account, endpoint)  # only accepted results are kept
        if result is None:
            raise ApiError(ErrorCode.inspection_required, EXPIRED_MESSAGE)
        return result

    # ---- startup ----

    def sweep(self) -> None:
        """At startup, before any request: end the processes, unlink the sockets, and remove the session
        records an inspection interrupted by a crash left."""
        ssh_dir = self._config.ssh_dir
        accounts_dir = self._config.accounts_dir.resolve()
        for tokens in (
            ["-S", f"{ssh_dir}/{INSPECTION_ID_PREFIX}", ".colab"],
            ["--proxy-mode", f"--config {accounts_dir}/", f"-s {INSPECTION_SESSION_PREFIX}"],
        ):
            ended = self._end_matching(tokens)
            if ended.signalled:
                self._log(f"启动时结束了检查连接留下的进程：{list(ended.found)}")
        if ssh_dir.is_dir():
            for sock in ssh_dir.glob(f"{INSPECTION_ID_PREFIX}*.sock"):
                sock.unlink(missing_ok=True)
        for email in self._account_emails():
            self._remove_local_by_prefix(self._config.account_sessions_path(email), prefix=INSPECTION_SESSION_PREFIX)
