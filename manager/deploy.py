"""Deployment state machine — sole writer of machine state and sole publisher of RoutesSnapshot."""

from __future__ import annotations

import json
import secrets
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, TypeVar

from manager import agent_launch, allocation, colab_cmd, colab_lib, deploy_models, placement, procs, release, vm
from manager.accounts import AccountManager
from manager.catalog import CatalogStore, GpuSpec, ModelEntry
from manager.colab_lib import AuthExpiredError, CcuSnapshot, ServerAssignment
from manager.config import Config
from manager.contract import (
    ActionView,
    AllocatingView,
    AllocationWaitReason,
    ApiError,
    AuthStatus,
    ErrorCode,
    FitView,
    IdleMinutes,
    InstanceState,
    LogSource,
    MachineAlert,
    MachineAlertView,
    MachinePhase,
    MachineView,
    ModelKind,
    PresetDraft,
    SwitchStep,
    TERMINAL_PHASES,
)
from manager.deploy_models import (
    IDENTITY_TIMEOUT_S,
    SWITCH_ABORTED,
    SWITCH_FAILED,
    MachineInstanceRecord,
    MachineRecord,
    SwitchState,
    TakeoverFacts,
    format_step_label,
    verify_comfyui_identity,
    verify_llm_identity,
)
from manager.logbook import MachineLogBook
from manager.placement import ActiveMachineInfo
from manager.presets import (
    PresetManager,
    PresetRecord,
    apply_create_in_doc,
    apply_update_in_doc,
    same_draft,
)
from manager.routes import (
    InstanceRouteInput,
    MachineRouteInput,
    RoutesSnapshot,
    build_routes_snapshot,
)
from manager.ssh_link import (
    MachineSshTarget,
    MasterMissing,
    PrecheckProof,
    SshCommandError,
    SshLink,
)
from manager.store import JsonStore
from manager.vm import VmProtocolError, VmStatus

HEARTBEAT_STALE_S = 90.0
# Why nothing on the VM will release a machine whose bootstrap failed (the failure texts, _fail_before_agent).
NO_AGENT_ON_VM = "VM 上没有运行中的代理"
OWN_AGENT_NOT_STARTED = "本次部署的代理未启动"  # another deployment's agent runs there: not "no agent"
# How a failure of a model switch ends (README 更换模型): nothing releases the machine automatically.
SWITCH_KEPT = "不会空闲释放：机器保留，仍在计费，请重新选择模型或停止"
SWITCH_KEPT_AGENT = "更换模型后的部署就绪前不自动释放：机器保留，仍在计费，请重新选择模型或停止"
# The bootstrap's connection is retried while the CLI says the machine's one SSH session is taken
# (colab_cmd.ssh_slot_busy): Colab may free a closed session's slot only seconds later (mapping §3.5a).
SLOT_RETRY_INTERVAL_S = 5.0
SLOT_WAIT_S = 60.0
T = TypeVar("T")


@dataclass(frozen=True)
class Taken:
    """An inspected unmanaged machine a take-over claims instead of allocating one."""

    assignment: ServerAssignment
    figure: GpuSpec  # takeover.gpu_figure: the measured card and free disk
    facts: TakeoverFacts


def unbuildable_plan_message(exc: Exception) -> str:
    """The failure of a deployment whose stored plan names bundled assets that no longer exist."""
    return f"该部署由旧版本发起，内置节点已变更，请重新部署（{exc}）"


class ForeignAgentRunning(RuntimeError):
    """The bootstrap's leftover step found another deployment's agent running on the VM: nothing is deployed."""

    def __init__(self, pid: int) -> None:
        super().__init__(f"VM 上有另一个部署的代理正在运行（pid {pid}），未部署")
        self.pid = pid


class EndpointHeld(RuntimeError):
    """A claim refused: another machine record holds the endpoint, or it is being released as unmanaged."""

    def __init__(self, endpoint: str, holder: str, claimant: str) -> None:
        super().__init__(f"机器 {endpoint} 已属于记录 {holder}，不能再分给 {claimant}")
        self.holder = holder


class PersistedRecordError(RuntimeError):
    """A machine record in the state file cannot be read; the manager does not start on it."""


def switch_aborted_message(why: str, *, stop_request: str | None = None) -> str:
    """The alert of a machine whose switch was abandoned before anything of its old deployment was changed.
    `stop_request`: None when no stop request is left on the VM (none was written, or it was withdrawn); else why
    it could not be withdrawn, so the old agent may still stop later (observe_probe then keeps the machine)."""
    if stop_request is None:
        return f"更换模型未进行：{why}；原部署保持不变"
    return (
        f"更换模型未进行：{why}；停止请求未能撤回（{stop_request}），旧模型的代理之后仍可能停止，"
        "届时机器保留并提醒"
    )


def deploy_refused(fit_view: FitView) -> ApiError:
    """The one refusal of a deployment (or a model switch) whose check did not pass."""
    return ApiError(
        ErrorCode.deploy_refused,
        "部署前检查未通过：" + "；".join(r.message for r in fit_view.reasons),
        details=fit_view.model_dump(mode="json"),
    )


def preset_all_running(preset: PresetRecord) -> ApiError:
    """The refusal of starting a preset unchanged while every one of its machines runs (deploy and check alike)."""
    return ApiError(ErrorCode.preset_busy, f"预设「{preset.name}」所有机器都在运行中")


def _held_names(m: MachineRecord) -> frozenset[str]:
    """The served names a machine holds: those it serves, and while a switch of it is in progress those its new
    deployment will serve (claimed with the switch, they move to the record's instances only at its commit)."""
    switching = m.switch.instances if m.switch is not None and m.switch.in_progress else ()
    return frozenset(i.served_name for i in (*m.instances, *switching))


def instance_records(entries: Sequence[ModelEntry], served: Mapping[str, str]) -> list[MachineInstanceRecord]:
    """The records of a machine's planned instances, in plan order (ports from 8001), under the names `served`
    gives them (MachineFitView.served_names)."""
    return [
        MachineInstanceRecord(
            index=i,
            entry_id=e.id,
            name=e.name,
            kind=e.kind,
            served_name=served[e.id],
            port=8001 + i,
            max_model_len=e.engine_args.get("max_model_len") if e.kind == ModelKind.llm else None,
        )
        for i, e in enumerate(entries)
    ]


class DeployManager:
    """Single writer of all machine records and sole publisher of immutable RoutesSnapshot."""

    def __init__(
        self,
        *,
        config: Config,
        store: JsonStore,
        catalog_store: CatalogStore,
        accounts: AccountManager,
        presets: PresetManager,
        ssh: SshLink | None = None,
        clock_fn: Callable[[], float] = time.time,
        list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
        check_credentials_fn: Callable[[Path], None] = colab_lib.check_credentials,
        adopt_fn: Callable[[Path, str, ServerAssignment], None] = colab_lib.adopt_session,
        get_local_fn: Callable[[Path, str], ServerAssignment | None] = colab_lib.get_local_session,
        remove_local_fn: Callable[[Path, str], None] = colab_lib.remove_local_session,
        unassign_fn: Callable[[Path, str], None] = colab_lib.unassign,
        popen_fn: Callable[..., Any] = subprocess.Popen,
        verify_identity_fn: Callable[[Path, str, int | None], bool] = verify_llm_identity,
        verify_comfyui_identity_fn: Callable[[Path, str, str], bool] = verify_comfyui_identity,
        on_notify: Callable[[str, str], None] | None = None,
        spawn_workers: bool = True,
        wait_fn: Callable[[threading.Event, float], bool] = threading.Event.wait,
    ) -> None:
        self._config = config
        self._store = store
        self._catalog_store = catalog_store
        self._accounts = accounts
        self._presets = presets
        self._ssh = ssh or SshLink()
        self._clock = clock_fn
        self._list_fn = list_fn
        self._check_credentials_fn = check_credentials_fn
        self._adopt_fn = adopt_fn
        self._get_local_fn = get_local_fn
        self._remove_local_fn = remove_local_fn
        self._unassign_fn = unassign_fn
        self._popen_fn = popen_fn
        self._verify_identity = verify_identity_fn
        self._verify_comfyui_identity = verify_comfyui_identity_fn
        self._notify = on_notify or (lambda _t, _b: None)
        self._spawn_workers = spawn_workers
        self._wait_fn = wait_fn  # waits on a machine's stop event; True when it was set
        self._on_routes_published: Callable[[RoutesSnapshot], None] = lambda _snap: None

        self._lock = threading.RLock()
        self._machines: dict[str, MachineRecord] = {}
        self._logbooks: dict[str, MachineLogBook] = {}
        self._cancel_events: dict[str, threading.Event] = {}
        # Allocations that may still adopt a machine: their loop has saved its snapshot and not yet returned.
        self._adopting: set[str] = set()
        # Unmanaged machines being released (account, endpoint): nobody may claim or inspect one meanwhile.
        self._releasing_unmanaged: set[tuple[str, str]] = set()
        # One allocation per account at a time inside "look, attempt, record" (allocation.AccountClaims).
        self._account_sections: dict[str, threading.Lock] = {}
        # Machines whose allocation worker is running: a stop only cancels it and leaves its reason here; the
        # worker ends the record with it, releasing what its allocation found (one release per record).
        self._alloc_workers: set[str] = set()
        self._stop_reasons: dict[str, str] = {}
        self._reconnecting: set[str] = set()
        self._bootstrapping: set[str] = set()
        self._log_sync_locks: dict[str, threading.Lock] = {}
        self._connect_locks: dict[str, threading.Lock] = {}
        self._routes: RoutesSnapshot = build_routes_snapshot([], self._catalog_store.last_good)

        self._load_persisted()
        self._republish_routes()

    def _load_persisted(self) -> None:
        doc = self._store.read()
        raw = doc.get("machines") or {}
        with self._lock:
            for mid, item in raw.items():
                try:
                    self._machines[mid] = MachineRecord.from_dict(item)
                except Exception as exc:  # noqa: BLE001 - any reason: the manager cannot start on this record
                    raise PersistedRecordError(f"{self._store.path} 中的机器记录 {mid} 无法读取：{exc}") from exc

    def _account_section(self, account: str) -> threading.Lock:
        with self._lock:
            return self._account_sections.setdefault(account, threading.Lock())

    def _held_endpoints(self, *, other_than: str) -> set[str]:
        """Endpoints no allocation may take: held by a machine record (any phase) other than `other_than`, or
        being released as unmanaged. An allocation may take back the one its own record claimed before a
        restart."""
        with self._lock:
            held = {m.endpoint for m in self._machines.values() if m.endpoint and m.id != other_than}
            return held | {ep for _acct, ep in self._releasing_unmanaged}

    def _holder_locked(self, endpoint: str, *, other_than: str | None) -> str | None:
        """Who holds `endpoint`: a machine record's id, "正在释放" while it is released as unmanaged, or None."""
        holder = next((o.id for o in self._machines.values() if o.endpoint == endpoint and o.id != other_than), None)
        if holder is None and any(ep == endpoint for _acct, ep in self._releasing_unmanaged):
            return "正在释放"
        return holder

    def _claim_locked(self, m: MachineRecord, endpoint: str) -> None:
        """The one write of an allocated endpoint onto its record; no two records may hold one endpoint."""
        holder = self._holder_locked(endpoint, other_than=m.id)
        if holder is not None:
            raise EndpointHeld(endpoint, holder, m.id)
        m.endpoint = endpoint

    def _allocation_claims(self, machine_id: str, account: str) -> allocation.AccountClaims:
        def claim(assignment: ServerAssignment) -> None:
            with self._lock:
                self._claim_locked(self._machines[machine_id], assignment.endpoint)
                self._persist_locked()

        return allocation.AccountClaims(
            exclusive=lambda: self._account_section(account),
            held_endpoints=lambda: self._held_endpoints(other_than=machine_id),
            claim=claim,
        )

    def _enter_allocation(self, machine_id: str) -> bool:
        """Register the allocation worker of a record, unless it was stopped before the worker started (that
        stop releases the record itself). Atomic with stop_machine's check, so exactly one of them ends it."""
        with self._lock:
            if self._cancel_events.setdefault(machine_id, threading.Event()).is_set():
                return False
            self._alloc_workers.add(machine_id)
            return True

    def _leave_allocation(self, machine_id: str) -> None:
        """Unregister the allocation worker; a later stop releases the record itself."""
        with self._lock:
            self._alloc_workers.discard(machine_id)
            self._stop_reasons.pop(machine_id, None)

    def _persist_locked(self) -> None:
        snapshot = {mid: m.to_dict() for mid, m in self._machines.items()}
        self._store.update(lambda d: d.__setitem__("machines", snapshot))

    def _machine_label(self, rec: MachineRecord) -> str:
        return deploy_models.machine_label(rec.index, rec.gpu, rec.account)

    def _republish_routes(self) -> RoutesSnapshot:
        with self._lock:
            inputs = [
                MachineRouteInput(
                    machine_id=m.id,
                    label=self._machine_label(m),
                    phase=m.phase,
                    alert=m.alert.kind if m.alert else None,
                    started_at=m.started_at,
                    instances=tuple(
                        InstanceRouteInput(
                            entry_id=i.entry_id,
                            served_name=i.served_name,
                            kind=i.kind,
                            state=i.state,
                            forward_ready=i.forward_ready,
                            sock_path=Path(i.sock_path) if i.sock_path else None,
                            max_model_len=i.max_model_len,
                            error=i.error,
                        )
                        for i in m.instances
                    ),
                )
                for m in self._machines.values()
            ]
            snap = build_routes_snapshot(inputs, self._catalog_store.last_good)
            # Published and observed under the lock, so listeners follow publications in order.
            self._routes = snap
            self._on_routes_published(snap)
        return snap

    def refresh_routes(self) -> RoutesSnapshot:
        return self._republish_routes()

    def observe_routes(self, observer: Callable[[RoutesSnapshot], None]) -> None:
        """The one observer of route publication (the app's listeners); called under the lock."""
        with self._lock:
            self._on_routes_published = observer

    def routes(self) -> RoutesSnapshot:
        """Read-only immutable route snapshot for gateway and StateView."""
        return self._routes

    def logbook(self, machine_id: str) -> MachineLogBook:
        with self._lock:
            if machine_id not in self._machines:
                raise ApiError(ErrorCode.not_found, f"机器不存在：{machine_id}")
            book = self._logbooks.get(machine_id)
            if book is None:
                book = MachineLogBook(
                    self._config.machine_log_path(machine_id), clock_fn=self._clock
                )
                self._logbooks[machine_id] = book
            return book

    def append_log(self, machine_id: str, src: LogSource, tag: str, text: str) -> None:
        with self._lock:
            if machine_id not in self._machines:
                return
            book = self._logbooks.get(machine_id)
            if book is None:
                book = MachineLogBook(
                    self._config.machine_log_path(machine_id), clock_fn=self._clock
                )
                self._logbooks[machine_id] = book
        book.append(src, tag, text)

    def _models_in_use_locked(self) -> dict[str, list[str]]:
        used: dict[str, list[str]] = {}
        for m in self._machines.values():
            if m.phase in TERMINAL_PHASES:
                continue
            for inst in m.instances:
                used.setdefault(inst.entry_id, []).append(self._machine_label(m))
        return used

    def models_in_use(self) -> dict[str, list[str]]:
        """Model id -> labels of the machines that have not ended and run it."""
        with self._lock:
            return self._models_in_use_locked()

    def run_catalog_write(self, fn: Callable[[dict[str, list[str]]], T]) -> T:
        """Run a catalog write under the lock a deployment launch takes, so a launch and a save cannot
        pass each other; `fn` receives the models in use. The state poll and gateway logging take
        this lock too, so `fn` must not do anything slow (no network)."""
        with self._lock:
            return fn(self._models_in_use_locked())

    def list_records(self) -> list[MachineRecord]:
        with self._lock:
            return [MachineRecord.from_dict(m.to_dict()) for m in self._machines.values()]

    def get_record(self, machine_id: str) -> MachineRecord:
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None:
                raise ApiError(ErrorCode.not_found, f"机器不存在：{machine_id}")
            return MachineRecord.from_dict(m.to_dict())

    def active_machine_infos(self) -> list[ActiveMachineInfo]:
        with self._lock:
            return [
                ActiveMachineInfo(
                    machine_id=m.id,
                    account=m.account,
                    served_names=_held_names(m),
                )
                for m in self._machines.values()
                if m.phase not in TERMINAL_PHASES
            ]

    def managed_endpoints_by_account(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        with self._lock:
            for m in self._machines.values():
                if m.endpoint and m.phase not in TERMINAL_PHASES:
                    out.setdefault(m.account, set()).add(m.endpoint)
        return out

    def adoptable_by_waiting_allocation(self, account: str, assignment: ServerAssignment) -> bool:
        """True while an allocation on `account` could still adopt this machine, by the one rule its look uses
        (allocation.adoptable): not in its snapshot, held by no other record, the accelerator it asked for.
        Such a machine is hidden from the unmanaged list; any other is shown."""
        norm = account.strip().lower()
        with self._lock:
            for mid in self._adopting:
                m = self._machines.get(mid)
                if m is None or m.account != norm or m.alloc_before_endpoints is None:
                    continue
                if allocation.adoptable(
                    [assignment],
                    before_endpoints=frozenset(m.alloc_before_endpoints),
                    held_endpoints=self._held_endpoints(other_than=mid),
                    accelerator=allocation.requested_accelerator(m.gpu),
                ):
                    return True
        return False

    def is_managed_or_hidden(self, account: str, assignment: ServerAssignment) -> bool:
        norm = account.strip().lower()
        if assignment.endpoint in self.managed_endpoints_by_account().get(norm, set()):
            return True
        return self.adoptable_by_waiting_allocation(norm, assignment)

    def is_being_released(self, account: str, endpoint: str) -> bool:
        with self._lock:
            return (account.strip().lower(), endpoint) in self._releasing_unmanaged

    @contextmanager
    def unmanaged_release(
        self, account: str, endpoint: str, assignment: ServerAssignment | None
    ) -> Iterator[tuple[bool, bool]]:
        """Mark an unmanaged machine as being released for the whole release; yields the two facts the release
        rule takes, decided together under the deploy lock: (managed or hidden, in the unmanaged list).
        Claims, inspections, and a second release refuse a marked machine; the mark goes however it ends."""
        norm = account.strip().lower()
        with self._lock:
            if (norm, endpoint) in self._releasing_unmanaged:
                raise ApiError(ErrorCode.not_unmanaged, f"这台机器正在释放：{endpoint}")
            if assignment is None:
                facts = (False, False)
            else:
                managed_or_hidden = self.is_managed_or_hidden(norm, assignment)
                facts = (managed_or_hidden, not managed_or_hidden)
            self._releasing_unmanaged.add((norm, endpoint))
        try:
            yield facts
        finally:
            with self._lock:
                self._releasing_unmanaged.discard((norm, endpoint))

    @property
    def spawns_workers(self) -> bool:
        """Whether machine workers run on threads of their own (False: in the caller, as tests drive them)."""
        return self._spawn_workers

    def is_bootstrapping(self, machine_id: str) -> bool:
        """True while a newly allocated machine is opening SSH master and starting its VM agent."""
        with self._lock:
            return machine_id in self._bootstrapping

    def _machine_lock(
        self,
        table: dict[str, threading.Lock],
        machine_id: str,
        *,
        require_exists: bool = False,
    ) -> threading.Lock:
        with self._lock:
            if require_exists and machine_id not in self._machines:
                raise ApiError(ErrorCode.not_found, f"机器不存在：{machine_id}")
            lock = table.get(machine_id)
            if lock is None:
                lock = threading.Lock()
                table[machine_id] = lock
            return lock

    def has_non_terminal_for_preset(self, preset_id: str) -> bool:
        with self._lock:
            return any(
                m.preset_id == preset_id and m.phase not in TERMINAL_PHASES
                for m in self._machines.values()
            )

    def has_non_terminal_for_account(self, email: str) -> bool:
        norm = email.strip().lower()
        with self._lock:
            return any(
                m.account == norm and m.phase not in TERMINAL_PHASES
                for m in self._machines.values()
            )

    def active_counts_by_account(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self._lock:
            for m in self._machines.values():
                if m.phase not in TERMINAL_PHASES:
                    counts[m.account] = counts.get(m.account, 0) + 1
        return counts

    def starting_indices_for_preset(self, preset: PresetRecord) -> list[int]:
        with self._lock:
            active_idx = {
                m.index
                for m in self._machines.values()
                if m.preset_id == preset.id and m.phase not in TERMINAL_PHASES
            }
        return [idx for idx in range(len(preset.machines)) if idx not in active_idx]

    def ssh_target_for(self, rec: MachineRecord) -> MachineSshTarget:
        return MachineSshTarget(
            machine_id=rec.id,
            session_name=rec.session_name,
            master_socket=self._config.master_socket(rec.id),
            colab_bin=self._config.colab_bin,
            ssh_bin=self._config.ssh_bin,
            cred_path=self._config.account_cred_path(rec.account),
            sessions_path=self._config.account_sessions_path(rec.account),
        )

    def _mark_overlap_locked(self, account: str) -> None:
        managed_eps = {
            m.endpoint
            for m in self._machines.values()
            if m.account == account and m.endpoint and m.phase not in TERMINAL_PHASES
        }
        unmanaged = self._accounts.unmanaged_assignments(
            account,
            managed_endpoints=managed_eps,
            hidden=self.adoptable_by_waiting_allocation,
        )
        active = [
            m
            for m in self._machines.values()
            if m.account == account and m.phase not in TERMINAL_PHASES
        ]
        if len(active) + len(unmanaged) > 1:
            for m in active:
                m.includes_others = True

    def _mark_terminal_locked(
        self,
        m: MachineRecord,
        phase: MachinePhase,
        *,
        ended_reason: str | None = None,
        clear_forwards: bool = True,
        stop_instances: bool = False,
    ) -> None:
        m.phase = phase
        if m.ended_at is None:
            m.ended_at = self._clock()
        if phase == MachinePhase.ended:
            m.alert = None
            if ended_reason is not None:
                m.ended_reason = ended_reason
        if clear_forwards:
            for mi in m.instances:
                if stop_instances:
                    mi.state = InstanceState.stopped
                mi.forward_ready = False
                mi.sock_path = None

    def _spawn_worker_threads(self, machine_ids: Sequence[str]) -> None:
        if not self._spawn_workers:
            return
        for mid in machine_ids:
            threading.Thread(
                target=self.run_machine_worker,
                args=(mid,),
                daemon=True,
                name=f"deploy-{mid}",
            ).start()

    def _launch_draft_locked(
        self,
        *,
        preset_id: str | None,
        draft: PresetDraft,
        starting_indices: list[int],
        preset_op: str | None,
        taken: Mapping[int, Taken] | None = None,
    ) -> tuple[list[str], str | None]:
        """Validate fit, precompute overlaps outside JsonStore._lock, and atomically persist. Each machine serves its
        models under the names the fit gave them, decided here under the deploy lock, so two launches never give
        out one name. A machine in `taken` is judged and planned on its measured figure and recorded `deploying`
        with its endpoint (a take-over); every other one is recorded `allocating`, in the high-memory shape when
        its draft asks for it."""
        taken = taken or {}
        measured = {idx: t.figure for idx, t in taken.items()}
        catalog = self._catalog_store.last_good
        cat_err = self._catalog_store.error
        acct_facts = self._accounts.placement_facts(
            managed_endpoints_by_account=self.managed_endpoints_by_account(),
            hidden=self.adoptable_by_waiting_allocation,
        )
        fit_view = placement.fit(
            draft,
            catalog=catalog,
            catalog_error=cat_err,
            accounts=acct_facts,
            active_machines=self.active_machine_infos(),
            starting_indices=starting_indices,
            measured=measured,
        )
        if not fit_view.ok:
            raise deploy_refused(fit_view)
        assert catalog is not None

        # Precompute account overlaps and start balances BEFORE entering JsonStore._lock
        # so JsonStore._lock never nests with AccountManager._lock (B-3 lock-order rule).
        affected_accounts = {draft.machines[idx].account for idx in starting_indices}
        overlap_accounts: set[str] = set()
        acct_balances: dict[str, float | None] = {}
        for acct in affected_accounts:
            acct_balances[acct] = self._accounts.get_facts(acct).balance
            managed_eps = {
                m.endpoint
                for m in self._machines.values()
                if m.account == acct and m.endpoint and m.phase not in TERMINAL_PHASES
            }
            # A machine being taken over is counted once, among those added (mapping §3.11).
            managed_eps |= {t.assignment.endpoint for idx, t in taken.items() if draft.machines[idx].account == acct}
            unmanaged = self._accounts.unmanaged_assignments(
                acct,
                managed_endpoints=managed_eps,
                hidden=self.adoptable_by_waiting_allocation,
            )
            existing_active = sum(
                1
                for m in self._machines.values()
                if m.account == acct and m.phase not in TERMINAL_PHASES
            )
            adding = sum(1 for idx in starting_indices if draft.machines[idx].account == acct)
            if existing_active + adding + len(unmanaged) > 1:
                overlap_accounts.add(acct)

        base_machines_snapshot: dict[str, dict[str, Any]] = {}
        for mid_old, m_old in self._machines.items():
            d_old = m_old.to_dict()
            if m_old.account in overlap_accounts and m_old.phase not in TERMINAL_PHASES:
                d_old["includes_others"] = True
            base_machines_snapshot[mid_old] = d_old

        def _build_staged_records(bound_pid: str | None) -> dict[str, MachineRecord]:
            staged: dict[str, MachineRecord] = {}
            id_prefix = bound_pid or "adhoc"
            for idx in starting_indices:
                pm = draft.machines[idx]
                dep_id = secrets.token_hex(8)
                mid = f"{id_prefix}-m{idx + 1}-{dep_id[:4]}"
                session_name = f"cm-{id_prefix}-m{idx + 1}-{dep_id[:8]}"
                entries = placement.order_entries([catalog.models[e_id] for e_id in pm.models])
                gpu_spec = placement.machine_gpu(catalog, pm, measured.get(idx))
                assert gpu_spec is not None  # the fit refuses a machine without a figure (gpu_unknown)
                served = fit_view.machines[idx].served_names
                plan = placement.instance_plan(
                    machine_id=mid,
                    deployment_id=dep_id,
                    gpu=gpu_spec,
                    entries=entries,
                    served=served,
                    engines=catalog.engines,
                    idle_minutes=draft.idle_minutes,
                )
                instances = instance_records(entries, served)
                bal = acct_balances.get(pm.account)
                staged[mid] = MachineRecord(
                    id=mid,
                    deployment_id=dep_id,
                    preset_id=bound_pid,
                    preset_name=draft.name,
                    index=idx,
                    account=pm.account,
                    gpu=pm.gpu,
                    high_mem=pm.high_mem,
                    session_name=session_name,
                    idle_minutes=draft.idle_minutes,
                    phase=MachinePhase.allocating,
                    instances=instances,
                    start_balance=bal,
                    current_balance=bal,
                    includes_others=(pm.account in overlap_accounts),
                    plan=plan,
                )
                if idx in taken:
                    rec = staged[mid]
                    self._claim_locked(rec, taken[idx].assignment.endpoint)  # take_over checked; an invariant
                    rec.phase = MachinePhase.deploying
                    rec.started_at = self._clock()
                    rec.takeover = taken[idx].facts
            return staged

        def _atomic_commit(doc: dict[str, Any]) -> tuple[str | None, dict[str, MachineRecord]]:
            bound_pid = preset_id
            if preset_op == "update":
                assert bound_pid is not None
                apply_update_in_doc(doc, bound_pid, draft)
            elif preset_op == "create":
                bound_pid = apply_create_in_doc(doc, draft)
            new_records = _build_staged_records(bound_pid)
            merged_machines = dict(base_machines_snapshot)
            for new_mid, new_rec in new_records.items():
                merged_machines[new_mid] = new_rec.to_dict()
            doc["machines"] = merged_machines
            return bound_pid, new_records

        committed_pid, staged_records = self._store.update(_atomic_commit)

        # Commit in-memory state only AFTER atomic disk write succeeds.
        for m_old in self._machines.values():
            if m_old.account in overlap_accounts and m_old.phase not in TERMINAL_PHASES:
                m_old.includes_others = True
        for new_mid, new_rec in staged_records.items():
            self._machines[new_mid] = new_rec
            self._cancel_events[new_mid] = threading.Event()
        self._republish_routes()
        return list(staged_records.keys()), committed_pid

    def start_preset(self, preset_id: str) -> list[str]:
        """Lock-protected fit check + intent write (partial redeploy starts only missing machines)."""
        with self._lock:
            preset = self._presets.get(preset_id)
            starting_indices = self.starting_indices_for_preset(preset)
            if not starting_indices:
                raise preset_all_running(preset)
            started_ids, _ = self._launch_draft_locked(
                preset_id=preset.id,
                draft=preset.to_draft(),
                starting_indices=starting_indices,
                preset_op=None,
            )
        self._spawn_worker_threads(started_ids)
        return started_ids

    def start_deploy(
        self,
        draft: PresetDraft,
        *,
        source_preset_id: str | None = None,
        update_preset: bool = False,
    ) -> tuple[list[str], str | None]:
        """Deploy from a template (unmodified, tweaked one-shot, or atomic preset update/create)."""
        with self._lock:
            if source_preset_id is not None:
                source = self._presets.get(source_preset_id)
                if update_preset:
                    if self.has_non_terminal_for_preset(source_preset_id):
                        raise ApiError(
                            ErrorCode.preset_busy,
                            "预设有未结束的机器记录，不能编辑，请先停止",
                        )
                    target_pid: str | None = source_preset_id
                    starting_indices = list(range(len(draft.machines)))
                    preset_op: str | None = "update"
                elif same_draft(draft, source.to_draft()):
                    starting_indices = self.starting_indices_for_preset(source)
                    if not starting_indices:
                        raise preset_all_running(source)
                    target_pid = source.id
                    preset_op = None
                else:
                    target_pid = None
                    starting_indices = list(range(len(draft.machines)))
                    preset_op = None
            else:
                target_pid = None
                starting_indices = list(range(len(draft.machines)))
                preset_op = "create" if update_preset else None

            started_ids, committed_pid = self._launch_draft_locked(
                preset_id=target_pid,
                draft=draft,
                starting_indices=starting_indices,
                preset_op=preset_op,
            )
        self._spawn_worker_threads(started_ids)
        return started_ids, committed_pid

    def take_over(self, draft: PresetDraft, taken: Taken) -> str:
        """Claim an inspected unmanaged machine and start its deployment, in one step under the deploy lock: not
        being released, still in the account's unmanaged list (so not hidden for a waiting allocation), held by
        no record, and the fit on the measured figure (no account limit for it); then its record is written
        `deploying` with the endpoint, marked bootstrapping, and its bootstrap starts (no allocation).
        `draft` has the one machine, whose account is the listed machine's (manager/app.py builds it)."""
        account = draft.machines[0].account
        endpoint = taken.assignment.endpoint
        with self._lock:
            if (account, endpoint) in self._releasing_unmanaged:
                raise ApiError(ErrorCode.not_unmanaged, f"这台机器正在释放：{endpoint}")
            unmanaged = self._accounts.unmanaged_assignments(
                account,
                managed_endpoints=self.managed_endpoints_by_account().get(account, set()),
                hidden=self.adoptable_by_waiting_allocation,
            )
            if not any(a.endpoint == endpoint for a in unmanaged):
                raise ApiError(ErrorCode.not_unmanaged, f"这台机器不在未受管理机器列表中：{endpoint}")
            holder = self._holder_locked(endpoint, other_than=None)
            if holder is not None:
                raise ApiError(ErrorCode.not_unmanaged, f"这台机器已属于机器记录 {holder}")
            [machine_id], _ = self._launch_draft_locked(
                preset_id=None, draft=draft, starting_indices=[0], preset_op=None, taken={0: taken}
            )
            self._bootstrapping.add(machine_id)  # before the monitor can look at it
        if self._spawn_workers:
            threading.Thread(
                target=self._bootstrap_vm,
                args=(machine_id,),
                kwargs={"adopt": taken.assignment},
                daemon=True,
                name=f"deploy-{machine_id}",
            ).start()
        return machine_id

    def run_machine_worker(self, machine_id: str) -> None:
        """Execute allocation -> open_master -> upload_bundle -> start_exec for one machine."""
        rec = self.get_record(machine_id)
        cancel_ev = self._cancel_events.setdefault(machine_id, threading.Event())

        def _on_attempt(
            attempt: int, next_at: float | None, deadline_at: float, wait_reason: AllocationWaitReason | None
        ) -> None:
            with self._lock:
                m = self._machines.get(machine_id)
                if m is None or m.phase != MachinePhase.allocating:
                    return
                m.allocating = AllocatingView(
                    attempt=attempt, next_retry_at=next_at, deadline_at=deadline_at, wait_reason=wait_reason
                )
                self._persist_locked()

        def _on_snapshot(before_eps: frozenset[str]) -> None:
            # Saved before the first attempt, so a restart never has to guess what was there before.
            with self._lock:
                self._adopting.add(machine_id)
                m = self._machines.get(machine_id)
                if m is not None:
                    m.alloc_before_endpoints = sorted(before_eps)
                    self._persist_locked()

        def _on_pid(pid: int) -> None:
            with self._lock:
                m = self._machines.get(machine_id)
                if m is not None:
                    m.alloc_pid = pid
                    self._persist_locked()

        if not self._enter_allocation(machine_id):
            return
        catalog = self._catalog_store.last_good
        if catalog is None or rec.gpu not in catalog.gpus:
            self._complete_allocation_and_bootstrap(
                machine_id, allocation.AllocationResult(ok=False, error=f"模型目录中已没有 GPU {rec.gpu}，未申请")
            )
            return
        self._finish_allocation(
            machine_id, lambda: self._allocate(machine_id, rec, cancel_ev, _on_attempt, _on_snapshot, _on_pid)
        )

    def _finish_allocation(self, machine_id: str, run: Callable[[], allocation.AllocationResult]) -> None:
        """Run a registered allocation and end its record with the result. An exception in it becomes a failed
        result naming it: a worker never ends without its record ending."""
        try:
            res = run()
        except Exception as exc:  # noqa: BLE001 - shown on the record; the machine, if claimed, is released
            res = allocation.AllocationResult(ok=False, error=self.converted(machine_id, "申请过程出错", exc))
        self._complete_allocation_and_bootstrap(machine_id, res)

    def converted(self, machine_id: str, what: str, exc: Exception) -> str:
        """The one place a worker's exception becomes its record's text: the traceback goes to stderr as an
        unhandled error's would, one line to the machine log; returns the text for the record."""
        text = f"{what}：{type(exc).__name__}: {exc}"
        print(f"Exception in thread {threading.current_thread().name} (machine {machine_id}, {what}):", file=sys.stderr)
        traceback.print_exception(exc, file=sys.stderr)
        try:
            self.append_log(machine_id, LogSource.local, "本机", text)
        except Exception as log_exc:  # noqa: BLE001 - the log may be what failed; the record still shows the text
            print(f"machine {machine_id}: the log line could not be written: {log_exc!r}", file=sys.stderr)
        return text

    def _allocate(
        self,
        machine_id: str,
        rec: MachineRecord,
        cancel_ev: threading.Event,
        on_attempt: Callable[[int, float | None, float, AllocationWaitReason | None], None],
        on_snapshot: Callable[[frozenset[str]], None],
        on_pid: Callable[[int], None],
    ) -> allocation.AllocationResult:
        return allocation.run_allocation(
            colab_bin=self._config.colab_bin,
            cred_path=self._config.account_cred_path(rec.account),
            sessions_path=self._config.account_sessions_path(rec.account),
            session_name=rec.session_name,
            gpu=rec.gpu,
            high_mem=rec.high_mem,
            cancel_event=cancel_ev,
            list_fn=self._list_fn,
            check_credentials_fn=self._check_credentials_fn,
            adopt_fn=self._adopt_fn,
            get_local_fn=self._get_local_fn,
            popen_fn=self._popen_fn,
            clock_fn=self._clock,
            wait_fn=self._wait_fn,
            claims=self._allocation_claims(machine_id, rec.account),
            on_snapshot=on_snapshot,
            on_attempt=on_attempt,
            on_pid=on_pid,
            on_log=lambda msg: self.append_log(machine_id, LogSource.local, "本机", msg),
        )

    def _complete_allocation_and_bootstrap(
        self, machine_id: str, res: allocation.AllocationResult
    ) -> None:
        """End the allocation: bootstrap the machine it took; or release through the stop path when a stop came
        during it (the record ends with the stop's reason) or when it failed while its record holds a machine
        (the record ends alloc_failed). A stop during the worker only cancelled it (stop_machine), so the worker
        stays registered until that release is done and a stop meanwhile defers to it."""
        with self._lock:
            self._adopting.discard(machine_id)
            stop_reason = self._stop_reasons.pop(machine_id, None)
            if res.ok and stop_reason is not None:  # stopped as the machine was taken: never kept
                res = replace(res, ok=False, cancelled=True, error="用户取消申请；申请到的机器随即释放")
            will_bootstrap = bool(res.ok and res.assignment is not None)
            try:
                must_release = self.apply_allocation_result(machine_id, res, stop_reason=stop_reason)
            except BaseException:
                self._alloc_workers.discard(machine_id)
                raise
            if not must_release:
                self._alloc_workers.discard(machine_id)
            if will_bootstrap:
                self._bootstrapping.add(machine_id)
        try:
            if must_release and stop_reason is not None:
                self._release_record(machine_id, stop_reason)
            elif must_release:
                self._release_record(machine_id, None, end_as=MachinePhase.alloc_failed)
                self._note_release_outcome(machine_id, res.error or "申请失败", "本次申请已占用一台机器")
            elif will_bootstrap:
                self._bootstrap_vm(machine_id)
        finally:
            self._leave_allocation(machine_id)
            if will_bootstrap:
                with self._lock:
                    self._bootstrapping.discard(machine_id)

    def apply_allocation_result(
        self, machine_id: str, res: allocation.AllocationResult, *, stop_reason: str | None = None
    ) -> bool:
        """Apply an AllocationResult to its record (deploy.py is the sole state writer). True when the record
        must now be released through the stop path: a stop came during the allocation (`stop_reason`), or the
        allocation failed while the record holds a machine. A failure, and a cancelled allocation's warning
        that the account could not be read at its end, are shown on the record."""
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None:
                return False
            if res.assignment is not None:
                self._claim_locked(m, res.assignment.endpoint)  # before anything changes: it may refuse
            if res.assignments_after is not None:
                self._accounts.record_facts(m.account, assignments=list(res.assignments_after))
            if res.auth_expired:
                self._accounts.record_facts(m.account, auth=AuthStatus.reauth_required)
            m.alloc_pid = None
            m.allocating = None
            shown = res.error if not res.ok and (not res.cancelled or res.unconfirmed) else None
            if shown is not None:
                m.failure = {"message": shown, "deterministic": False, "auto_release_at": None}
            must_release = False
            if stop_reason is not None:
                m.phase = MachinePhase.releasing  # the stop's release follows (stop_machine left it to the worker)
                must_release = True
            elif res.ok and res.assignment is not None:
                m.phase = MachinePhase.deploying
                m.started_at = self._clock()
                self._mark_overlap_locked(m.account)
            elif m.endpoint:  # ended without keeping the machine it holds: released, then alloc_failed
                m.failure = {
                    "message": f"{res.error or '申请失败'}（本次申请已占用一台机器，正在通过停止流程释放）",
                    "deterministic": False,
                    "auto_release_at": None,
                }
                m.phase = MachinePhase.releasing
                must_release = True
            elif res.cancelled:
                self._mark_terminal_locked(m, MachinePhase.ended, ended_reason="cancelled", clear_forwards=False)
            else:
                self._mark_terminal_locked(m, MachinePhase.alloc_failed, clear_forwards=False)
            self._persist_locked()
            self._republish_routes()
            return must_release

    def _bootstrap_vm(self, machine_id: str, *, adopt: ServerAssignment | None = None) -> None:
        """Bootstrap the machine a record holds; `adopt` (a take-over) is written as the record's session first,
        as an allocation's claim writes it."""
        with self._lock:
            self._bootstrapping.add(machine_id)
        try:
            if adopt is not None:
                rec = self.get_record(machine_id)
                self._adopt_fn(self._config.account_sessions_path(rec.account), rec.session_name, adopt)
            self._bootstrap_steps(machine_id)
        except Exception as exc:  # noqa: BLE001 - a worker never ends without its record ending
            self._fail_before_agent(machine_id, self.converted(machine_id, "初始化 VM 失败", exc), deterministic=False)
        finally:
            with self._lock:
                self._bootstrapping.discard(machine_id)

    def _bootstrap_steps(self, machine_id: str, *, reuse_connection: bool = False) -> None:
        """Upload and launch the record's deployment. A fresh machine gets its SSH connection opened; a switch
        (`reuse_connection`) uses the machine's open one, reconnected only when it is gone: opening a second
        master would ask Colab for a second SSH session, which it refuses while the first holds the slot."""
        rec = self.get_record(machine_id)
        if not rec.endpoint or not rec.plan:
            return
        # Built first, from the stored plan, before anything is opened or uploaded: a plan stored
        # before an upgrade can name bundled assets that no longer exist.
        try:
            extra_files = vm.collect_comfy_bundle_files(self._config.project_root, rec.plan)
        except (ValueError, FileNotFoundError) as exc:
            self._fail_unbuildable_plan(machine_id, exc)
            return
        target = self.ssh_target_for(rec)
        proof = PrecheckProof(
            local_record_exists=True,
            server_has_endpoint=True,
            endpoint=rec.endpoint,
            fresh_list=True,
        )
        connect_lock = self._machine_lock(self._connect_locks, machine_id)

        def open_master() -> None:
            if reuse_connection:
                self.ensure_connection(machine_id)
                return
            with connect_lock:
                self._open_master_when_the_slot_is_free(machine_id, target, proof)

        try:
            open_master()
            self._clear_other_deployment(rec, target)
            vm.upload_bundle(
                self._ssh,
                target,
                self._config.project_root / "agent",
                rec.plan,
                extra_files=extra_files or None,
            )
            self._record_upload(machine_id, extra_files)
            self.append_log(machine_id, LogSource.local, "本机", "已上传代理包")
            launched = self._launch_agent(rec, target, open_master)
        except Exception as exc:  # noqa: BLE001
            self.append_log(machine_id, LogSource.local, "本机", f"初始化 VM 失败：{exc}")
            situation = OWN_AGENT_NOT_STARTED if isinstance(exc, ForeignAgentRunning) else NO_AGENT_ON_VM
            self._fail_before_agent(machine_id, f"初始化 VM 失败：{exc}", deterministic=False, situation=situation)
            return
        if launched.error is not None:
            self._fail_before_agent(machine_id, launched.error, deterministic=False)

    def _open_master_when_the_slot_is_free(
        self, machine_id: str, target: MachineSshTarget, proof: PrecheckProof
    ) -> None:
        """Open the bootstrap's connection. A refusal because the machine's one SSH session is taken (the CLI's
        own lines only: colab_cmd.ssh_slot_busy) is tried again every SLOT_RETRY_INTERVAL_S until SLOT_WAIT_S
        have passed since the first one; then, or on a stop, or on any other error, the error propagates."""
        cancel_ev = self._cancel_events.setdefault(machine_id, threading.Event())
        first_refused_at: float | None = None
        while True:
            try:
                self._ssh.open_master(target, proof)
                return
            except SshCommandError as exc:
                if not colab_cmd.ssh_slot_busy(exc.stderr):
                    raise
                now = self._clock()
                first_refused_at = now if first_refused_at is None else first_refused_at
                if now - first_refused_at >= SLOT_WAIT_S:
                    raise
                self.append_log(
                    machine_id, LogSource.local, "本机",
                    f"这台机器的 SSH 会话仍被占用，{int(SLOT_RETRY_INTERVAL_S)} 秒后重试：{exc.stderr.strip()}",
                )
                if self._wait_fn(cancel_ev, SLOT_RETRY_INTERVAL_S):
                    raise

    def _clear_other_deployment(self, rec: MachineRecord, target: MachineSshTarget) -> None:
        """Before the upload: remove what a different deployment left in the VM's agent directory (vm.py);
        another deployment's agent still running there fails the bootstrap."""
        cleared = vm.clear_other_deployment(self._ssh, target, rec.deployment_id)
        if cleared.result == "foreign_agent":
            assert cleared.pid is not None
            raise ForeignAgentRunning(cleared.pid)
        if cleared.result == "cleared":
            self.append_log(
                rec.id, LogSource.local, "本机", f"已清除 VM 上另一个部署留下的代理目录内容：{list(cleared.removed)}"
            )

    def _record_upload(self, machine_id: str, extra_files: dict[str, bytes]) -> None:
        """What the upload just done says of the deployment: the sha256 of each workflow, from the bundle's
        manifest (a bundle without one, no bundled assets, records {}, which marks the machine as deployed by
        this version), and that its agent ends on a stop request (更换模型)."""
        raw = extra_files.get(vm.COMFY_MANIFEST_ARCNAME)
        hashes = dict(json.loads(raw.decode("utf-8"))["workflows"]) if raw is not None else {}
        with self._lock:
            m = self._machines.get(machine_id)
            if m is not None and m.phase not in TERMINAL_PHASES:
                m.workflow_sha256 = hashes
                m.agent_stops = True
                self._persist_locked()

    def _launch_agent(
        self, rec: MachineRecord, target: MachineSshTarget, open_master: Callable[[], None]
    ) -> agent_launch.LaunchResult:
        """Start the agent and confirm it runs (agent_launch); each launch is recorded as the exec to end.
        `open_master` is how the bootstrap opened its SSH connection; the monitor skips a bootstrapping
        machine, so a lost connection is reopened here, the same way, before it is looked through again."""
        machine_id = rec.id
        cancel_ev = self._cancel_events.setdefault(machine_id, threading.Event())
        exec_log = self._config.logs_dir / f"{rec.id}.exec.log"

        def start() -> Any:
            return colab_cmd.start_exec(
                self._config.colab_bin,
                target.cred_path,
                target.sessions_path,
                session_name=rec.session_name,
                script_path=self._config.project_root / "agent" / "launch.py",
                log_path=exec_log,
                popen_fn=self._popen_fn,
            )

        def keep(proc: Any) -> bool:
            # Recorded under the lock, so a stop either finds this launch or is seen here first.
            with self._lock:
                m = self._machines.get(machine_id)
                if m is None or m.phase != MachinePhase.deploying:
                    return False
                m.exec_pid = int(proc.pid) if getattr(proc, "pid", None) else None
                self._persist_locked()
                return True

        def stop(proc: Any) -> None:
            if getattr(proc, "pid", None):
                procs.terminate_verified(int(proc.pid), ["exec", rec.session_name], kill_pg=True)

        return agent_launch.launch_agent(
            deployment_id=rec.deployment_id,
            exec_log=exec_log,
            start_fn=start,
            keep_fn=keep,
            stop_fn=stop,
            probe_fn=self._look_fn(target, open_master),
            log_fn=lambda msg: self.append_log(machine_id, LogSource.local, "本机", msg),
            wait_fn=lambda s: self._wait_fn(cancel_ev, s),
            clock_fn=self._clock,
        )

    def _look_fn(self, target: MachineSshTarget, open_master: Callable[[], None]) -> Callable[[], VmStatus]:
        """How a launch looks at the agent's status file (agent_launch probe_fn)."""

        def look() -> VmStatus:
            # Only a look is evidence about the agent; a connection that is gone is reopened, not judged.
            try:
                return vm.probe(self._ssh, target)
            except MasterMissing:
                pass
            except subprocess.TimeoutExpired as exc:
                raise agent_launch.CannotLook(f"读取状态文件超时：{exc}") from exc
            try:
                open_master()
            except Exception as exc:  # noqa: BLE001 - reported as the reason nothing could be looked at
                raise agent_launch.CannotLook(f"SSH 主连接已断开，重新建立失败：{exc}") from exc
            try:
                return vm.probe(self._ssh, target)
            except (MasterMissing, subprocess.TimeoutExpired) as exc:
                raise agent_launch.CannotLook(f"重新建立 SSH 主连接后仍无法读取状态文件：{exc}") from exc

        return look

    def _fail_unbuildable_plan(self, machine_id: str, exc: Exception) -> None:
        self.append_log(machine_id, LogSource.local, "本机", f"无法从保存的部署计划打包内置节点与工作流：{exc}")
        self._fail_before_agent(machine_id, unbuildable_plan_message(exc), deterministic=True)

    def _fail_before_agent(
        self, machine_id: str, message: str, *, deterministic: bool, situation: str = NO_AGENT_ON_VM
    ) -> None:
        """A final failure decided while no agent of this deployment runs on the VM, so nothing there will ever
        release it (`situation` says so in the failure text):
        released at once through the stop path, except with idle release 0, which means no automatic
        release of any kind (README). `deterministic` keeps the agent's meaning: the same deployment would
        fail again (an unbuildable plan), released as deterministic_failure; any other cause (a launch, an
        upload, an SSH connection) is released as not_serving, the agent's own name for a deployment that
        will not serve. The failure text ends with what became of the machine, from the release's result.
        A switch's new deployment is never released before it is ready (README 更换模型), so it is kept and
        alerts; a kept machine has no agent of this deployment, so a switch has nothing to stop there."""
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None or m.phase != MachinePhase.deploying:
                return
            switching = m.switch is not None and m.switch.describes(m)
            kept = switching or m.idle_minutes == 0
            if kept:
                if switching:
                    outcome = f"{situation}，{SWITCH_KEPT}"
                    m.switch = replace(m.switch, step=SWITCH_FAILED)
                else:
                    outcome = f"{situation}；空闲释放为 0，机器保留并持续计费，请手动停止"
                m.failure = {"message": f"{message}（{outcome}）", "deterministic": deterministic, "auto_release_at": None}
                m.phase = MachinePhase.failed
                m.no_agent = True
                notify = ("Colab 机器更换模型失败", f"{m.preset_name} {machine_id}：{m.failure['message']}") if switching else None
                self._persist_locked()
                self._republish_routes()
            else:
                m.failure = {
                    "message": f"{message}（{situation}，正在通过停止流程释放机器）",
                    "deterministic": deterministic,
                    "auto_release_at": None,
                }
                self._persist_locked()
        if kept:
            if notify is not None:
                self._notify(*notify)
            return
        # The release makes network calls, so it runs only after the lock is left.
        reason = "deterministic_failure" if deterministic else "not_serving"
        self.stop_machine(machine_id, reason=reason, async_run=False)
        self._note_release_outcome(machine_id, message, situation)

    def _note_release_outcome(self, machine_id: str, message: str, situation: str) -> None:
        """End a failure's text with what became of the machine, from the release's result."""
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None or m.failure is None:
                return
            outcome = (
                f"{situation}，已通过停止流程释放机器"
                if m.phase in TERMINAL_PHASES
                else f"{situation}，释放未完成：{m.release_error or '原因未知'}"
            )
            m.failure = {**m.failure, "message": f"{message}（{outcome}）"}
            self._persist_locked()

    def _ensure_forwards(self, machine_id: str) -> None:
        rec = self.get_record(machine_id)
        target = self.ssh_target_for(rec)
        for inst in rec.instances:
            if inst.state != InstanceState.ready or inst.forward_ready:
                continue
            sock = self._config.forward_socket(rec.id, inst.index)
            try:
                self._ssh.forward(target, sock, inst.port)
                if inst.kind == ModelKind.llm:
                    ok = self._verify_identity(sock, inst.served_name, inst.max_model_len)
                elif inst.kind in (ModelKind.image, ModelKind.video):
                    ok = self._verify_comfyui_identity(sock, rec.deployment_id, inst.entry_id)
                else:
                    ok = True
                if not ok:
                    self.append_log(
                        machine_id,
                        LogSource.local,
                        "本机",
                        f"转发身份核对未通过：{inst.served_name}",
                    )
                    continue
            except MasterMissing:
                self.reconnect_machine(machine_id)
                return
            except TimeoutError:
                # A busy instance is not a wrong one: it stays ready, unforwarded, and is checked again
                # at the next probe.
                self.append_log(
                    machine_id,
                    LogSource.local,
                    "本机",
                    f"{inst.served_name} 的身份核对 {IDENTITY_TIMEOUT_S:g} 秒内未应答，暂不转发，下次探测时重试",
                )
                continue
            except Exception as exc:  # noqa: BLE001
                self.append_log(machine_id, LogSource.local, "本机", f"建立转发失败：{exc}")
                continue
            with self._lock:
                m = self._machines.get(machine_id)
                if m is None:
                    return
                for mi in m.instances:
                    if mi.entry_id == inst.entry_id:
                        mi.forward_ready = True
                        mi.sock_path = str(sock)
                if m.phase == MachinePhase.deploying and all(
                    x.state == InstanceState.ready and x.forward_ready for x in m.instances
                ):
                    m.phase = MachinePhase.running
                self._persist_locked()
                self._republish_routes()

    def sync_vm_logs(self, machine_id: str) -> None:
        """Incrementally pull VM agent.log and per-instance <entry_id>.log into the local logbook."""
        sync_lock = self._machine_lock(self._log_sync_locks, machine_id, require_exists=True)
        with sync_lock:
            rec = self.get_record(machine_id)
            if not rec.endpoint or rec.phase in TERMINAL_PHASES:
                return
            target = self.ssh_target_for(rec)
            sources: list[tuple[str, LogSource, str]] = [("agent.log", LogSource.agent, "agent")]
            for inst in rec.instances:
                sources.append(
                    (f"{inst.entry_id}.log", LogSource.engine, inst.served_name or inst.entry_id)
                )

            updated_offsets: dict[str, int] = {}
            try:
                for filename, src, tag in sources:
                    offset = int(rec.log_offsets.get(filename, 0))
                    try:
                        text, next_off = vm.read_log(self._ssh, target, filename, offset=offset)
                    except (MasterMissing, SshCommandError, VmProtocolError, OSError):
                        continue
                    if next_off != offset:
                        updated_offsets[filename] = next_off
                    if text:
                        for line in text.splitlines():
                            if line:
                                self.append_log(machine_id, src, tag, line)
            finally:
                if updated_offsets:
                    with self._lock:
                        m = self._machines.get(machine_id)
                        if m is not None:
                            m.log_offsets.update(updated_offsets)
                            self._persist_locked()

    def observe_probe(self, machine_id: str, status: VmStatus) -> None:
        """Apply a fresh VM status.json probe to machine state."""
        need_forwards = False
        entered_failed = False
        notify_task_lost: tuple[str, str] | None = None
        notify_switch: tuple[str, str] | None = None
        switch_done = False
        agent_back = False
        age = self._clock() - status.updated_at

        with self._lock:
            m = self._machines.get(machine_id)
            if m is None or m.phase in TERMINAL_PHASES or m.phase == MachinePhase.releasing:
                return
            if machine_id in self._bootstrapping:  # its bootstrap or switch owns it (a probe begun before it began)
                return
            if status.deployment_id != m.deployment_id:
                return
            if m.no_agent and (age > HEARTBEAT_STALE_S or status.phase == "stopped"):
                return  # no agent of this deployment runs there: its last status says nothing new

            if age > HEARTBEAT_STALE_S:
                was_task_lost = m.alert is not None and m.alert.kind == MachineAlert.task_lost
                msg = (
                    f"VM 代理心跳已过期 {int(age)} 秒（>{int(HEARTBEAT_STALE_S)} 秒），"
                    "不重新 exec，请停止并释放"
                )
                m.data_at = status.updated_at
                m.alert = MachineAlertView(kind=MachineAlert.task_lost, message=msg)
                self._persist_locked()
                self._republish_routes()
                if not was_task_lost:
                    notify_task_lost = (
                        "Colab 机器任务丢失",
                        f"{m.preset_name} {machine_id}：{msg}",
                    )
            else:
                if m.no_agent:
                    self._agent_runs_after_all_locked(m)
                    agent_back = True
                prev_phase = m.phase
                m.data_at = status.updated_at
                m.steps = list(status.steps)
                m.resources = status.resources
                m.idle = status.idle
                if status.idle and isinstance(status.idle.get("minutes"), int):
                    m.idle_minutes = int(status.idle["minutes"])
                if status.release_reason:
                    m.ended_reason = status.release_reason
                if m.alert and m.alert.kind in {
                    MachineAlert.vm_unreachable,
                    MachineAlert.forward_reconnecting,
                    MachineAlert.task_lost,
                }:
                    m.alert = None

                by_id = {i["entry_id"]: i for i in status.instances}
                for mi in m.instances:
                    raw = by_id.get(mi.entry_id)
                    if raw is None:
                        continue
                    mi.port = int(raw["port"])
                    mi.state = InstanceState(raw["state"])
                    mi.error = raw.get("error")
                    raw_view = raw.get("view")
                    mi.view = dict(raw_view) if isinstance(raw_view, dict) else None
                    if mi.state == InstanceState.ready and not mi.forward_ready:
                        need_forwards = True

                # the switch whose new deployment this status is (in progress, or kept after its failure)
                own_switch = m.switch if m.switch is not None and m.switch.describes(m) else None
                if status.phase == "stopped":
                    # A stop request is written only by a switch; outside one (its stopping step owns the record) it
                    # is the request of a switch abandoned while the agent was already ending: that switch failed.
                    entered_failed = m.phase != MachinePhase.failed
                    m.phase = MachinePhase.failed
                    m.no_agent = True
                    for mi in m.instances:
                        mi.forward_ready = False
                    if m.switch is not None and m.switch.step == SWITCH_ABORTED:
                        m.switch = replace(m.switch, step=SWITCH_FAILED)
                    if m.alert is not None and m.alert.kind == MachineAlert.switch_aborted:
                        m.alert = None  # it said the old deployment stays: no longer true
                    held = f"：{status.error}" if status.error else ""
                    message = f"更换模型放弃后，VM 上的代理仍按停止请求结束了实例{held}（{NO_AGENT_ON_VM}，{SWITCH_KEPT}）"
                    m.failure = {"message": message, "deterministic": False, "auto_release_at": None}
                    notify_switch = ("Colab 机器更换模型失败", f"{m.preset_name} {machine_id}：{message}")
                elif status.phase == "failed":
                    m.phase = MachinePhase.failed
                    auto_at: float | None = None
                    if m.idle_minutes > 0:
                        since = (status.idle or {}).get("since")
                        prev_auto = (m.failure or {}).get("auto_release_at")
                        delay_s = 30.0 if status.deterministic else m.idle_minutes * 60.0
                        if since is not None:
                            auto_at = float(since) + delay_s
                        elif prev_auto is not None:
                            auto_at = float(prev_auto)
                        else:
                            auto_at = status.updated_at + delay_s
                    message = status.error or "部署失败"
                    if own_switch is not None:
                        if auto_at is None:  # its agent releases nothing before it is ready (release_policy after_ready)
                            message = f"{message}（{SWITCH_KEPT_AGENT}）"
                        if own_switch.in_progress:
                            m.switch = replace(own_switch, step=SWITCH_FAILED)
                            notify_switch = ("Colab 机器更换模型失败", f"{m.preset_name} {machine_id}：{message}")
                    m.failure = {
                        "message": message,
                        "deterministic": status.deterministic,
                        "auto_release_at": auto_at,
                    }
                    entered_failed = prev_phase != MachinePhase.failed
                elif status.phase == "ready":
                    if all(x.state == InstanceState.ready and x.forward_ready for x in m.instances):
                        m.phase = MachinePhase.running
                    if own_switch is not None:  # the switch is done: its agent put the chosen idle release in force
                        m.switch = None
                        switch_done = True
                self._persist_locked()
                self._republish_routes()

        if age > HEARTBEAT_STALE_S:
            if notify_task_lost is not None:
                self._notify(notify_task_lost[0], notify_task_lost[1])
            return
        if agent_back:
            self.append_log(machine_id, LogSource.local, "本机", "这台机器上本次部署的代理仍在运行：按它的状态继续")
        if notify_switch is not None:
            self._notify(*notify_switch)
        if entered_failed:
            self.sync_vm_logs(machine_id)
        if switch_done:
            self.append_log(machine_id, LogSource.local, "本机", "更换模型完成：新模型已就绪，空闲释放由机器上的代理启用")
        if need_forwards:
            self._ensure_forwards(machine_id)

    def _agent_runs_after_all_locked(self, m: MachineRecord) -> None:
        """A fresh status of the record's own deployment while it was kept as having no agent there (a launch the
        manager could not see, a reconnect that failed): its agent runs after all, so the record follows it again,
        as deploying until its status says more; a failed switch of this deployment is in progress again."""
        m.no_agent = False
        m.failure = None
        m.phase = MachinePhase.deploying
        if m.switch is not None and m.switch.step == SWITCH_FAILED and m.switch.describes(m):
            m.switch = replace(m.switch, step=SwitchStep.deploying.value)

    def observe_probe_unreachable(self, machine_id: str, message: str) -> None:
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None or m.phase in TERMINAL_PHASES:
                return
            m.alert = MachineAlertView(kind=MachineAlert.vm_unreachable, message=message)
            self._persist_locked()

    def observe_auth_expired(self, account: str) -> None:
        """Mark running machines on `account` as status_unknown; NEVER mark ended."""
        norm = account.strip().lower()
        with self._lock:
            changed = False
            for m in self._machines.values():
                if m.account == norm and m.phase not in TERMINAL_PHASES:
                    m.alert = MachineAlertView(
                        kind=MachineAlert.status_unknown,
                        message="账号授权已过期，读不到机器状态；机器可能仍在计费",
                    )
                    changed = True
            if changed:
                self._persist_locked()
                self._republish_routes()

    def observe_assignments(self, account: str, assignments: list[ServerAssignment]) -> None:
        """Reconcile a fresh successful server assignment list for ended detection & overlap."""
        norm = account.strip().lower()
        live_eps = {a.endpoint for a in assignments}
        with self._lock:
            changed = False
            for m in self._machines.values():
                if m.account != norm or m.phase in TERMINAL_PHASES:
                    continue
                if m.alert and m.alert.kind == MachineAlert.status_unknown:
                    m.alert = None
                    changed = True
                if m.endpoint and m.endpoint not in live_eps and m.phase not in {
                    MachinePhase.allocating,
                    MachinePhase.releasing,
                }:
                    self._mark_terminal_locked(
                        m, MachinePhase.ended, ended_reason=m.ended_reason or "idle"
                    )
                    changed = True
            self._mark_overlap_locked(norm)
            if changed:
                self._persist_locked()
                self._republish_routes()

    def observe_ccu(self, account: str, ccu: CcuSnapshot) -> None:
        """Update running spend and freeze end_balance on the first successful ccu after ended."""
        norm = account.strip().lower()
        with self._lock:
            changed = False
            self._mark_overlap_locked(norm)
            for m in self._machines.values():
                if m.account != norm:
                    continue
                if m.phase not in TERMINAL_PHASES:
                    if m.start_balance is None:
                        m.start_balance = ccu.balance
                    m.current_balance = ccu.balance
                    changed = True
                elif m.phase == MachinePhase.ended and m.end_balance is None and m.start_balance is not None:
                    m.end_balance = ccu.balance
                    m.current_balance = ccu.balance
                    changed = True
            if changed:
                self._persist_locked()

    def reconnect_machine(self, machine_id: str, *, ensure_forwards: bool = True) -> bool:
        """Fresh-list precheck reconnect (NB1 / logic §4.1-1).

        Always fetches a FRESH list_assignments() from Google (never the 60s monitor cache):
        - Query failure -> neither marks ended nor calls open_master
        - Endpoint absent from fresh list -> marks ended, NEVER calls open_master (R1-5)
        - Endpoint present & local record pruned -> restores via adopt_session, then open_master
        """
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None or m.phase in TERMINAL_PHASES or m.phase == MachinePhase.releasing:
                return False
            if not m.endpoint:
                return False
            if machine_id in self._reconnecting:
                return False
            self._reconnecting.add(machine_id)
            m.alert = MachineAlertView(
                kind=MachineAlert.forward_reconnecting,
                message="SSH 主连接断开，正在核实会话并重连",
            )
            for mi in m.instances:
                mi.forward_ready = False
            self._persist_locked()
            self._republish_routes()
            rec = MachineRecord.from_dict(m.to_dict())

        try:
            cred_path = self._config.account_cred_path(rec.account)
            sessions_path = self._config.account_sessions_path(rec.account)
            try:
                fresh = self._list_fn(cred_path)
            except AuthExpiredError:
                self._accounts.record_facts(rec.account, auth=AuthStatus.reauth_required)
                self.observe_auth_expired(rec.account)
                return False
            except Exception as exc:  # noqa: BLE001
                self.append_log(
                    machine_id, LogSource.local, "本机", f"重连核实列表失败（暂不重连）：{exc}"
                )
                return False

            # Hand the fresh server list straight to accounts (single writer of account facts).
            self._accounts.record_facts(rec.account, assignments=fresh)
            matched = next((a for a in fresh if a.endpoint == rec.endpoint), None)
            if matched is None:
                with self._lock:
                    m = self._machines.get(machine_id)
                    if m is not None and m.phase not in TERMINAL_PHASES:
                        self._mark_terminal_locked(
                            m, MachinePhase.ended, ended_reason=m.ended_reason or "idle"
                        )
                        self._persist_locked()
                        self._republish_routes()
                self.append_log(
                    machine_id, LogSource.local, "本机", "最新服务器列表已无该会话，判为已结束（不重连）"
                )
                return False

            # Restore local sessions.json entry if colab_cli pruned it.
            local = self._get_local_fn(sessions_path, rec.session_name)
            if local is None or local.endpoint != matched.endpoint:
                self._adopt_fn(sessions_path, rec.session_name, matched)
                self.append_log(
                    machine_id, LogSource.local, "本机", "本地会话记录缺失，已通过 adopt_session 恢复"
                )

            proof = PrecheckProof(
                local_record_exists=True,
                server_has_endpoint=True,
                endpoint=matched.endpoint,
                fresh_list=True,
            )
            target = self.ssh_target_for(rec)
            connect_lock = self._machine_lock(self._connect_locks, machine_id)
            with connect_lock:
                self._ssh.open_master(target, proof)
            with self._lock:
                m = self._machines.get(machine_id)
                if m is not None and m.phase not in TERMINAL_PHASES:
                    m.alert = None
                    self._persist_locked()
                    self._republish_routes()
            if ensure_forwards:
                self._ensure_forwards(machine_id)
            return True
        except Exception as exc:  # noqa: BLE001
            self.append_log(machine_id, LogSource.local, "本机", f"重连主连接失败：{exc}")
            return False
        finally:
            with self._lock:
                self._reconnecting.discard(machine_id)

    def _resume_allocation(self, rec: MachineRecord, cancel_ev: threading.Event) -> allocation.AllocationResult:
        if rec.alloc_before_endpoints is None:  # no snapshot saved: no attempt was made, nothing to look for
            return allocation.AllocationResult(ok=False, error="管理器重启时本次申请尚未发起，未申请，请重新部署")
        return allocation.wait_restarted_allocation(
            pid=rec.alloc_pid,
            session_name=rec.session_name,
            gpu=rec.gpu,
            before_endpoints=set(rec.alloc_before_endpoints),
            cred_path=self._config.account_cred_path(rec.account),
            sessions_path=self._config.account_sessions_path(rec.account),
            cancel_event=cancel_ev,
            list_fn=self._list_fn,
            adopt_fn=self._adopt_fn,
            claims=self._allocation_claims(rec.id, rec.account),
            on_log=lambda msg: self.append_log(rec.id, LogSource.local, "本机", msg),
        )

    def startup_adopt(self) -> None:
        """Adopt persisted non-terminal machines on manager restart (logic §4.1-5/6)."""
        for rec in self.list_records():
            if rec.phase in TERMINAL_PHASES:
                continue
            if rec.phase == MachinePhase.allocating:
                cancel_ev = self._cancel_events.setdefault(rec.id, threading.Event())
                with self._lock:  # without a snapshot it adopts nothing (adoptable_by_waiting_allocation)
                    self._adopting.add(rec.id)
                # Registered before any request is served, so the `colab new` left running is always waited
                # for (and ended on a stop) by this worker.
                self._enter_allocation(rec.id)

                def _resume_alloc(r: MachineRecord = rec, ev: threading.Event = cancel_ev) -> None:
                    self._finish_allocation(r.id, lambda: self._resume_allocation(r, ev))

                if self._spawn_workers:
                    threading.Thread(target=_resume_alloc, daemon=True).start()
                else:
                    _resume_alloc()
                continue

            if rec.switch is not None and rec.switch.in_progress and rec.phase == MachinePhase.deploying:
                with self._lock:  # finished by its switch (manager/switch.py resume); the monitor leaves it alone
                    self._bootstrapping.add(rec.id)
                continue

            if rec.phase in {MachinePhase.deploying, MachinePhase.running, MachinePhase.failed} and rec.endpoint:
                target = self.ssh_target_for(rec)
                if not self._ssh.check(target):
                    if not self.reconnect_machine(rec.id, ensure_forwards=False):
                        continue
                try:
                    st = vm.probe(self._ssh, target)
                except Exception as exc:  # noqa: BLE001
                    self.observe_probe_unreachable(rec.id, f"重启探测失败：{exc}")
                    continue
                age = self._clock() - st.updated_at
                if age > HEARTBEAT_STALE_S:
                    msg = f"VM 代理心跳已过期 {int(age)} 秒（>{int(HEARTBEAT_STALE_S)} 秒），不重新 exec，请停止并释放"
                    with self._lock:
                        m = self._machines.get(rec.id)
                        if m is not None and m.phase not in TERMINAL_PHASES:
                            m.alert = MachineAlertView(kind=MachineAlert.task_lost, message=msg)
                            self._persist_locked()
                            self._republish_routes()
                    self._notify("Colab 机器任务丢失", f"{rec.preset_name} {rec.id}：{msg}")
                else:
                    # Heartbeat is fresh: reuse running agent without re-upload or re-exec!
                    self.observe_probe(rec.id, st)

    def stop_machine(
        self, machine_id: str, *, reason: str = "user_stop", async_run: bool = False
    ) -> None:
        """Idempotently stop and release one machine (cancel alloc / retry release_failed / stop)."""
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None:
                raise ApiError(ErrorCode.not_found, f"机器不存在：{machine_id}")
            if m.phase in TERMINAL_PHASES:
                return
            # The user stopping a machine still allocating cancels its request; any other stop (low balance)
            # ends the record with its own reason.
            if m.phase == MachinePhase.allocating and reason == "user_stop":
                reason = "cancelled"
            cancel_ev = self._cancel_events.setdefault(machine_id, threading.Event())
            cancel_ev.set()
            m.phase = MachinePhase.releasing
            m.release_error = None
            for mi in m.instances:
                mi.forward_ready = False
            self._persist_locked()
            self._republish_routes()
            if machine_id in self._alloc_workers:
                self._stop_reasons[machine_id] = reason  # the allocation worker ends the record with it
                return

        if async_run:
            threading.Thread(
                target=self._release_record, args=(machine_id, reason), daemon=True, name=f"stop-{machine_id}"
            ).start()
        else:
            self._release_record(machine_id, reason)

    def _release_record(
        self, machine_id: str, reason: str | None, *, end_as: MachinePhase = MachinePhase.ended
    ) -> None:
        """Release a record's machine (if it holds one) and its local session, and end the record: `end_as`
        (ended with `reason`), or release_failed with the release's own error, which a stop retries. An
        exception in the release is such an error: the record never stays releasing."""
        rec = self.get_record(machine_id)
        try:
            res = release.stop_machine(
                session_name=rec.session_name,
                endpoint=rec.endpoint,
                exec_pid=rec.exec_pid,
                cred_path=self._config.account_cred_path(rec.account),
                sessions_path=self._config.account_sessions_path(rec.account),
                ssh_target=self.ssh_target_for(rec) if rec.endpoint else None,
                forward_sockets=[self._config.forward_socket(rec.id, i.index) for i in rec.instances],
                ssh=self._ssh,
                stop_worker_and_reconnect=lambda: self._cancel_events.setdefault(
                    machine_id, threading.Event()
                ).set(),
                unassign_fn=self._unassign_fn,
                list_fn=self._list_fn,
                remove_local_fn=self._remove_local_fn,
            )
        except Exception as exc:  # noqa: BLE001 - shown as the release's error
            res = release.StopResult(ok=False, error=self.converted(machine_id, "释放过程出错", exc))
        if res.assignments_after is not None:
            self._accounts.record_facts(rec.account, assignments=list(res.assignments_after))
        if res.auth_expired:
            self._accounts.record_facts(rec.account, auth=AuthStatus.reauth_required)

        with self._lock:
            m = self._machines.get(machine_id)
            if m is None:
                return
            if res.ok:
                m.release_error = None
                self._mark_terminal_locked(m, end_as, ended_reason=reason, stop_instances=True)
            else:
                m.phase = MachinePhase.release_failed
                m.release_error = res.error or "释放失败"
            self._persist_locked()
            self._republish_routes()

    def stop_preset(self, preset_id: str, *, async_run: bool = False) -> None:
        self._presets.get(preset_id)
        with self._lock:
            mids = [
                m.id
                for m in self._machines.values()
                if m.preset_id == preset_id and m.phase not in TERMINAL_PHASES
            ]
        for mid in mids:
            self.stop_machine(mid, reason="user_stop", async_run=async_run)

    def stop_account_machines(self, email: str, *, async_run: bool = False) -> list[str]:
        norm = email.strip().lower()
        with self._lock:
            mids = [
                m.id
                for m in self._machines.values()
                if m.account == norm and m.phase not in TERMINAL_PHASES
            ]
        for mid in mids:
            self.stop_machine(mid, reason="low_balance", async_run=async_run)
        return mids

    def clear_ended_machines(self) -> int:
        """Delete all terminal (ended / alloc_failed) machine records, caches, and local log files."""
        removed_books: list[MachineLogBook] = []
        with self._lock:
            removed_ids = [
                mid for mid, m in self._machines.items() if m.phase in TERMINAL_PHASES
            ]
            if not removed_ids:
                return 0
            for mid in removed_ids:
                self._machines.pop(mid, None)
                book = self._logbooks.pop(mid, None)
                if book is not None:
                    removed_books.append(book)
                self._cancel_events.pop(mid, None)
                self._adopting.discard(mid)
                self._log_sync_locks.pop(mid, None)
                self._connect_locks.pop(mid, None)
                self._reconnecting.discard(mid)
                self._bootstrapping.discard(mid)
            self._persist_locked()

        deleted_paths: set[Path] = set()
        for book in removed_books:
            deleted_paths.add(book.path)
            book.delete_files()
        for mid in removed_ids:
            log_path = self._config.machine_log_path(mid)
            if log_path not in deleted_paths:
                MachineLogBook(log_path, clock_fn=self._clock).delete_files()
            exec_log = self._config.logs_dir / f"{mid}.exec.log"
            try:
                exec_log.unlink()
            except FileNotFoundError:
                pass
        return len(removed_ids)

    def update_idle(self, machine_id: str, idle_minutes: IdleMinutes) -> None:
        rec = self.get_record(machine_id)
        if rec.phase not in {MachinePhase.deploying, MachinePhase.running, MachinePhase.failed}:
            raise ApiError(ErrorCode.not_running, f"机器 {machine_id} 当前不在运行中，无法修改空闲释放时间")
        if rec.switch is not None and rec.switch.in_progress:  # its new deployment gets the chosen one when ready
            raise ApiError(ErrorCode.not_running, f"机器 {machine_id} 正在更换模型，完成后再修改空闲释放时间")
        if rec.no_agent:  # an idle-minutes file there would be read by no one
            raise ApiError(
                ErrorCode.not_running,
                f"机器 {machine_id} 上没有运行中的代理，空闲释放不会生效：请重新选择模型，或停止并释放这台机器",
            )
        target = self.ssh_target_for(rec)
        try:
            vm.write_idle_minutes(self._ssh, target, idle_minutes, rec.deployment_id)
        except vm.AgentNotUploaded as exc:
            raise ApiError(ErrorCode.not_running, f"这台机器上没有本次部署的代理，无法在机器上修改空闲释放时间（{exc}）") from exc
        except Exception as exc:  # noqa: BLE001
            raise ApiError(ErrorCode.vm_unreachable, f"写入 VM 空闲释放分钟失败：{exc}") from exc
        with self._lock:
            m = self._machines.get(machine_id)
            if m is not None:
                m.idle_minutes = int(idle_minutes)
                if m.idle is not None:
                    m.idle = {**m.idle, "minutes": int(idle_minutes)}
                self._persist_locked()

    def cleanup_smoke_outputs(self, machine_id: str, served_name: str, prefix: str) -> None:
        """Best-effort cleanup of consolesmoke_* artifacts under isolated ComfyUI output dir."""
        with self._lock:
            rec = self._machines.get(machine_id)
            if rec is None or not rec.endpoint or rec.phase in TERMINAL_PHASES:
                return
            inst = next(
                (i for i in rec.instances if i.served_name == served_name or i.entry_id == served_name),
                None,
            )
            if inst is None:
                return
            dep_id = rec.deployment_id
            entry_id = inst.entry_id
            target = self.ssh_target_for(rec)
        try:
            vm.cleanup_smoke_outputs(self._ssh, target, dep_id, entry_id, prefix)
        except Exception as exc:  # noqa: BLE001
            self.append_log(
                machine_id,
                LogSource.local,
                "本机",
                f"清理冒烟产物失败（已忽略）：{exc}",
            )

    def build_machine_views(
        self, extras_fn: deploy_models.InstanceExtras, switch_fn: Callable[[MachineRecord], ActionView]
    ) -> list[MachineView]:
        return deploy_models.build_machine_views(
            self.list_records(), label_fn=self._machine_label, extras_fn=extras_fn, switch_fn=switch_fn
        )

    # ---------------------------------------------------------------- 更换模型 (the record steps; manager/switch.py runs them)

    def claim_switch(
        self,
        machine_id: str,
        draft: PresetDraft,
        judge: Callable[[MachineRecord], tuple[FitView, GpuSpec]],
    ) -> None:
        """Start a model switch in one step under the deploy lock: `judge` (the business layer's rule and fit,
        raising when the machine may not switch) passes on the record as it is now; the new deployment is
        planned on the judged figure with the chosen idle release under release_policy after_ready (its agent
        releases nothing until every instance is ready, README 更换模型); the switch is recorded at step stopping,
        the record goes deploying (every old name answers 部署中 at once) and is marked bootstrapping, so the
        monitor leaves it to the switch."""
        with self._lock:
            m = self._machines.get(machine_id)
            if m is None:
                raise ApiError(ErrorCode.not_found, f"机器不存在：{machine_id}")
            fit_view, figure = judge(MachineRecord.from_dict(m.to_dict()))
            if not fit_view.ok:
                raise deploy_refused(fit_view)
            catalog = self._catalog_store.last_good
            assert catalog is not None  # the fit refuses without a catalog
            dep_id = secrets.token_hex(8)
            entries = placement.order_entries([catalog.models[e] for e in draft.machines[0].models])
            served = fit_view.machines[0].served_names  # this machine's own names are not taken (switch.check_fit)
            plan = placement.instance_plan(
                machine_id=m.id, deployment_id=dep_id, gpu=figure, entries=entries, served=served,
                engines=catalog.engines, idle_minutes=draft.idle_minutes, release_policy=vm.RELEASE_AFTER_READY,
            )
            m.switch = SwitchState(
                from_deployment_id=m.deployment_id,
                from_phase=m.phase,
                from_failed_switch=m.switch is not None and not m.switch.in_progress,
                from_models=tuple(i.name for i in m.instances),
                to_models=tuple(e.name for e in entries),
                deployment_id=dep_id,
                plan=plan,
                instances=tuple(instance_records(entries, served)),
                name=draft.name,
                idle_minutes=draft.idle_minutes,
                step="stopping",
                started_at=self._clock(),
            )
            m.phase = MachinePhase.deploying
            if m.alert is not None and m.alert.kind == MachineAlert.switch_aborted:
                m.alert = None
            self._bootstrapping.add(machine_id)
            self._persist_locked()
            self._republish_routes()
            text = f"开始更换模型：{'、'.join(m.switch.from_models)} → {'、'.join(m.switch.to_models)}（不释放机器）"
        self.append_log(machine_id, LogSource.local, "本机", text)

    def end_bootstrapping(self, machine_id: str) -> None:
        with self._lock:
            self._bootstrapping.discard(machine_id)

    def wait_or_stopped(self, machine_id: str, seconds: float) -> bool:
        """Wait `seconds` on the machine's stop; True when it was stopped meanwhile."""
        return self._wait_fn(self._cancel_events.setdefault(machine_id, threading.Event()), seconds)

    def ensure_connection(self, machine_id: str) -> None:
        """The machine's SSH connection is open: kept when it answers, else restored through the fresh-list
        reconnect (never a second master beside a live one)."""
        rec = self.get_record(machine_id)
        if self._ssh.check(self.ssh_target_for(rec)):
            return
        if not self.reconnect_machine(machine_id, ensure_forwards=False):
            raise RuntimeError("SSH 主连接已断开，重新建立失败（原因见机器日志）")

    def _switch_step_locked(self, machine_id: str, step: str) -> MachineRecord | None:
        """The record when it is deploying with its switch at `step`, else None (stopped meanwhile, or done)."""
        m = self._machines.get(machine_id)
        if m is None or m.phase != MachinePhase.deploying or m.switch is None or m.switch.step != step:
            return None
        return m

    def abort_switch(self, machine_id: str, message: str) -> None:
        """The old agent did not stop (or began releasing the machine itself): the switch is abandoned, the record
        goes back to its old deployment as it was, with `message` as its alert and a desktop notification; the
        switch is kept as aborted (as failed when the record was a failed switch already), so a stop the old agent
        still makes is known as this switch's failure (observe_probe)."""
        with self._lock:
            m = self._switch_step_locked(machine_id, "stopping")
            if m is None:
                return
            state = m.switch
            assert state is not None
            m.phase = state.from_phase
            m.switch = replace(state, step=SWITCH_FAILED if state.from_failed_switch else SWITCH_ABORTED)
            m.alert = MachineAlertView(kind=MachineAlert.switch_aborted, message=message)
            title, body = "Colab 机器更换模型未进行", f"{m.preset_name} {machine_id}：{message}"
            self._persist_locked()
            self._republish_routes()
        self.append_log(machine_id, LogSource.local, "本机", message)
        self._notify(title, body)

    def fail_switch_stopped(self, machine_id: str, what: str) -> None:
        """The old agent stopped, and then `what` (something still holds an instance port or GPU memory, or an
        error): the new deployment is not started there; the machine is kept, with no agent on it, never back on
        the old deployment."""
        with self._lock:
            m = self._switch_step_locked(machine_id, "stopping")
            if m is None:
                return
            assert m.switch is not None
            message = f"更换模型未完成：旧模型的代理已停止，{what}（{NO_AGENT_ON_VM}，{SWITCH_KEPT}）"
            m.switch = replace(m.switch, step=SWITCH_FAILED)
            m.phase = MachinePhase.failed
            m.no_agent = True
            m.failure = {"message": message, "deterministic": False, "auto_release_at": None}
            for mi in m.instances:
                mi.state = InstanceState.stopped
                mi.forward_ready = False
            title, body = "Colab 机器更换模型失败", f"{m.preset_name} {machine_id}：{message}"
            self._persist_locked()
            self._republish_routes()
        self.append_log(machine_id, LogSource.local, "本机", message)
        self._notify(title, body)

    def commit_switch(self, machine_id: str) -> bool:
        """Nothing of the old deployment runs any more: its forwards are cancelled, its launch process ended, and
        the record moves to the new deployment (deploy_models.redeployed). False when the machine was stopped
        meanwhile."""
        with self._lock:
            m = self._switch_step_locked(machine_id, "stopping")
            if m is None:
                return False
            rec = MachineRecord.from_dict(m.to_dict())
        target = self.ssh_target_for(rec)
        for inst in rec.instances:
            if inst.sock_path is None:
                continue
            try:
                self._ssh.cancel_forward(target, Path(inst.sock_path), inst.port)
            except (MasterMissing, SshCommandError, subprocess.TimeoutExpired) as exc:
                self.append_log(machine_id, LogSource.local, "本机", f"取消旧转发 {inst.served_name} 失败（已忽略）：{exc}")
                Path(inst.sock_path).unlink(missing_ok=True)
        if rec.exec_pid is not None and rec.exec_pid > 0:
            procs.terminate_verified(rec.exec_pid, ["exec", rec.session_name], kill_pg=True)
        with self._lock:
            m = self._switch_step_locked(machine_id, "stopping")
            if m is None:
                return False
            self._machines[machine_id] = deploy_models.redeployed(m)
            self._persist_locked()
            self._republish_routes()
        return True

    def deploy_switched(self, machine_id: str) -> None:
        """The switch's new deployment (step deploying): the bootstrap a fresh machine gets, on the machine's open
        connection. After a restart with a launch of it already recorded, that launch's agent is looked for first,
        as a launch is (agent_launch.await_recorded_launch): it may run, or still show up, and a second launch
        would queue behind it in the kernel. Only when it does not show is that launch ended and the bootstrap
        run."""
        rec = self.get_record(machine_id)
        if rec.switch is None or rec.switch.step != SwitchStep.deploying.value:
            return
        if rec.exec_pid is not None:
            self.ensure_connection(machine_id)
            cancel_ev = self._cancel_events.setdefault(machine_id, threading.Event())
            seen = agent_launch.await_recorded_launch(
                deployment_id=rec.deployment_id,
                launch=agent_launch.RecordedLaunch(rec.exec_pid, rec.session_name),
                probe_fn=self._look_fn(self.ssh_target_for(rec), lambda: self.ensure_connection(machine_id)),
                log_fn=lambda msg: self.append_log(machine_id, LogSource.local, "本机", msg),
                wait_fn=lambda sec: self._wait_fn(cancel_ev, sec),
                clock_fn=self._clock,
            )
            if seen is not False:  # it runs (the monitor takes it from here), or the machine was stopped
                return
            procs.terminate_verified(rec.exec_pid, ["exec", rec.session_name], kill_pg=True)
        try:
            self._bootstrap_steps(machine_id, reuse_connection=True)
        except Exception as exc:  # noqa: BLE001 - a worker never ends without its record ending
            self._fail_before_agent(machine_id, self.converted(machine_id, "初始化 VM 失败", exc), deterministic=False)

    def fail_switch_deploy(self, machine_id: str, text: str) -> None:
        """An unexpected error in a switch's worker once its record moved to the new deployment: that deployment
        failed before its agent (kept: README 更换模型)."""
        self._fail_before_agent(machine_id, text, deterministic=False)
