"""更换模型: replace the models of a running machine on the same VM, keeping the machine (business).

The machine keeps its record, its SSH connection, its spend and its weight caches under /content/models. A switch
asks the old deployment's agent to end its instances (vm.request_agent_stop; the agent answers with phase
"stopped" and returns, releasing nothing), then deploys the new set through the existing bootstrap on the open
connection. The record steps are deploy.py's (the sole writer of machine state); this module decides whether a
machine may switch, judges the new set on the machine's measured figure, and runs the steps in order.

Failure rule (README 更换模型): when the old agent does not report "stopped" in time the switch is abandoned, its
stop request withdrawn, and the old models keep running; once "stopped" has been read nothing goes back to the old
deployment: something still holding a port or GPU memory, any later error, or a new deployment that fails keeps
the machine and alerts (to-do and desktop notification), never released automatically. The new deployment's plan
carries the chosen idle minutes under release_policy after_ready: its agent releases nothing until every instance
is ready and then puts them in force itself, with or without the manager (agent/main.py).
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence

from manager import placement, vm
from manager.accounts import AccountManager
from manager.catalog import Catalog, CatalogLoadError, CatalogStore, GpuSpec
from manager.contract import (
    TERMINAL_PHASES,
    ActionView,
    ApiError,
    DeployResponse,
    ErrorCode,
    FitView,
    LogSource,
    MachineAlert,
    MachinePhase,
    MachineSwitchRequest,
    PresetDraft,
    PresetMachineDraft,
)
from manager.deploy import HEARTBEAT_STALE_S, DeployManager, switch_aborted_message
from manager.deploy_models import MachineRecord
from manager.placement import AccountFacts, ActiveMachineInfo
from manager.ssh_link import SshLink

# The old agent sees its stop request within one heartbeat (15 s), leaves its loop within another, and ends each
# instance within 10 s; the rest covers a slow probe (15 s SSH timeout).
SWITCH_STOP_WAIT_S = 120.0
STOP_POLL_S = 5.0  # the monitor's probe cadence

ENDED = "机器已结束"
RELEASING = "释放中"
RELEASE_FAILED = "释放失败，请重新停止"
SWITCHING = "正在更换模型"
DEPLOYING = "部署中，完成后才能更换模型"
SELF_RELEASING = "机器上的代理正在释放这台机器"
OLD_AGENT = "由旧版本部署，代理不支持停止：停止后重新部署"
STALE = "代理心跳已过期，无法停止旧模型"
NO_FIGURE = "还没有这台机器上报的显存与磁盘，稍后再试"

_PHASE_REASONS: dict[MachinePhase, str] = {
    MachinePhase.allocating: DEPLOYING,
    MachinePhase.deploying: DEPLOYING,
    MachinePhase.releasing: RELEASING,
    MachinePhase.release_failed: RELEASE_FAILED,
    MachinePhase.ended: ENDED,
    MachinePhase.alloc_failed: ENDED,
}


def self_release_message(reason: str | None) -> str:
    """The alert of a switch given up because the old agent began releasing the machine itself."""
    return f"更换模型未进行：机器上的代理已开始自我释放这台机器（{reason or '原因未报告'}），机器即将结束"


def phase_reason(phase: MachinePhase) -> str | None:
    """Why a machine in `phase` cannot switch whatever else holds; None for running and failed."""
    return _PHASE_REASONS.get(phase)


def measured_figure(rec: MachineRecord, catalog: Catalog | None) -> GpuSpec | None:
    """The figure a switch is judged and planned on: the card's total memory and the disk free now, from the
    agent's last report (the old weights stay cached, so a switch is judged conservatively: no credit for files of
    the new set already there); before any report, a take-over's inspection; else the catalog's GPU."""
    res = rec.resources
    if res:
        free = round(float(res["disk_total_gib"]) - float(res["disk_used_gib"]), 2)
        return GpuSpec(id=rec.gpu, vram_gib=float(res["vram_total_gib"]), disk_gib=free, disk_estimated=False)
    if rec.takeover is not None:
        t = rec.takeover
        return GpuSpec(id=rec.gpu, vram_gib=t.vram_total_gib, disk_gib=t.disk_free_gib, disk_estimated=False)
    return catalog.gpus.get(rec.gpu) if catalog is not None else None


def switch_action(rec: MachineRecord, *, now: float, bootstrapping: bool, catalog: Catalog | None) -> ActionView:
    """The one rule of whether a machine may switch its models now, and why not (MachineView.switch)."""
    if rec.switch is not None and rec.switch.in_progress and rec.phase not in TERMINAL_PHASES:
        return _refused(SWITCHING)
    reason = phase_reason(rec.phase)
    if reason is None and bootstrapping:
        reason = DEPLOYING
    if reason is None and rec.ended_reason:  # the agent reported its own release
        reason = SELF_RELEASING
    if reason is None and measured_figure(rec, catalog) is None:
        reason = NO_FIGURE
    if reason is None and not rec.no_agent:  # an agent of this deployment runs there and must be stopped
        if not rec.agent_stops:
            reason = OLD_AGENT
        elif (
            rec.data_at is None
            or now - rec.data_at > HEARTBEAT_STALE_S
            or (rec.alert is not None and rec.alert.kind == MachineAlert.task_lost)
        ):
            reason = STALE
    return _refused(reason) if reason is not None else ActionView(allowed=True, reason=None)


def _refused(reason: str) -> ActionView:
    return ActionView(allowed=False, reason=reason)


def switch_draft(rec: MachineRecord, req: MachineSwitchRequest) -> PresetDraft:
    """The one-machine deployment a switch is judged and planned as: the machine's account and GPU id."""
    return PresetDraft(
        name=req.name,
        idle_minutes=req.idle_minutes,
        machines=[PresetMachineDraft(account=rec.account, gpu=rec.gpu, models=list(req.models))],
    )


def check_fit(
    rec: MachineRecord,
    req: MachineSwitchRequest,
    *,
    catalog: Catalog | None,
    catalog_error: CatalogLoadError | None,
    accounts: dict[str, AccountFacts],
    active_machines: Sequence[ActiveMachineInfo],
    figure: GpuSpec,
) -> FitView:
    """The fit of the new set on `figure` (a machine already running: no account machine limit), with this
    machine left out of the machines whose served names count as taken: a model it serves again keeps its name."""
    return placement.fit(
        switch_draft(rec, req),
        catalog=catalog,
        catalog_error=catalog_error,
        accounts=accounts,
        active_machines=[a for a in active_machines if a.machine_id != rec.id],
        measured={0: figure},
        keep={0: {i.entry_id: i.served_name for i in rec.instances}},
    )


class SwitchService:
    def __init__(
        self,
        *,
        deploy: DeployManager,
        accounts: AccountManager,
        catalog_store: CatalogStore,
        ssh: SshLink,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._deploy = deploy
        self._accounts = accounts
        self._catalog_store = catalog_store
        self._ssh = ssh
        self._clock = clock_fn

    def action(self, rec: MachineRecord) -> ActionView:
        return switch_action(
            rec,
            now=self._clock(),
            bootstrapping=self._deploy.is_bootstrapping(rec.id),
            catalog=self._catalog_store.last_good,
        )

    def _allowed_figure(self, rec: MachineRecord) -> GpuSpec:
        """The figure of a machine that may switch now; not_running with the reason otherwise."""
        action = self.action(rec)
        if not action.allowed:
            raise ApiError(ErrorCode.not_running, action.reason or "当前不能更换模型")
        figure = measured_figure(rec, self._catalog_store.last_good)
        assert figure is not None  # switch_action refuses a machine without one (NO_FIGURE)
        return figure

    def _fit(self, rec: MachineRecord, req: MachineSwitchRequest, figure: GpuSpec) -> FitView:
        return check_fit(
            rec,
            req,
            catalog=self._catalog_store.last_good,
            catalog_error=self._catalog_store.error,
            accounts=self._accounts.placement_facts(
                managed_endpoints_by_account=self._deploy.managed_endpoints_by_account(),
                hidden=self._deploy.adoptable_by_waiting_allocation,
            ),
            active_machines=self._deploy.active_machine_infos(),
            figure=figure,
        )

    def check(self, machine_id: str, req: MachineSwitchRequest) -> FitView:
        rec = self._deploy.get_record(machine_id)
        return self._fit(rec, req, self._allowed_figure(rec))

    def switch(self, machine_id: str, req: MachineSwitchRequest) -> DeployResponse:
        """Claim the switch under the deploy lock (the rule and the fit again there), then run it in the
        background; the page has confirmed that running and queued jobs are interrupted."""

        def judge(rec: MachineRecord) -> tuple[FitView, GpuSpec]:
            figure = self._allowed_figure(rec)
            return self._fit(rec, req, figure), figure

        self._deploy.claim_switch(machine_id, switch_draft(self._deploy.get_record(machine_id), req), judge)
        self._start(machine_id)
        return DeployResponse(machine_ids=[machine_id], preset_id=None)

    def resume(self) -> None:
        """At startup (after deploy.startup_adopt marked them bootstrapping): finish every switch in progress."""
        for rec in self._deploy.list_records():
            if rec.switch is not None and rec.switch.in_progress and rec.phase == MachinePhase.deploying:
                self._start(rec.id)

    def _start(self, machine_id: str) -> None:
        if self._deploy.spawns_workers:
            threading.Thread(target=self.run, args=(machine_id,), daemon=True, name=f"switch-{machine_id}").start()
        else:
            self.run(machine_id)

    def run(self, machine_id: str) -> None:
        """The switch's steps from where the record is; a worker never ends without its record ending its step."""
        try:
            rec = self._deploy.get_record(machine_id)
            state = rec.switch
            if state is None or not state.in_progress or rec.phase != MachinePhase.deploying:
                return
            if state.step == "stopping":
                # no agent of this deployment runs (a kept failure): nothing to stop
                moved = self._deploy.commit_switch(machine_id) if rec.no_agent else self._stop_old(rec)
                if not moved:
                    return
            self._deploy.deploy_switched(machine_id)
        except Exception as exc:  # noqa: BLE001 - the record shows it; what was claimed is never left half-done
            self._fail(machine_id, exc)
        finally:
            self._deploy.end_bootstrapping(machine_id)

    def _fail(self, machine_id: str, exc: Exception) -> None:
        """An unexpected error of the worker: before the record moved to the new deployment the switch is abandoned
        (the old agent has not stopped: _stop_old keeps every error after its "stopped" for itself); after the
        move, the new deployment failed before its agent."""
        text = self._deploy.converted(machine_id, "更换模型出错", exc)
        rec = self._deploy.get_record(machine_id)
        if rec.switch is not None and rec.switch.step == "stopping" and rec.phase == MachinePhase.deploying:
            self._abandon(rec, text)
        else:
            self._deploy.fail_switch_deploy(machine_id, text)

    def _log(self, machine_id: str, text: str) -> None:
        self._deploy.append_log(machine_id, LogSource.local, "本机", text)

    def _abandon(self, rec: MachineRecord, why: str) -> None:
        """Give the switch up while the old agent has not stopped: its stop request is withdrawn first (the write
        may have reached the VM even when it reported an error), so that agent does not stop later; the alert says
        so when it could not be."""
        assert rec.switch is not None
        try:
            vm.withdraw_agent_stop(self._ssh, self._deploy.ssh_target_for(rec), rec.switch.from_deployment_id)
            left = None
        except Exception as exc:  # noqa: BLE001 - reported in the alert: the old agent may still stop
            left = f"{type(exc).__name__}: {exc}"
        self._deploy.abort_switch(rec.id, switch_aborted_message(why, stop_request=left))

    def _stop_old(self, rec: MachineRecord) -> bool:
        """Ask the old agent to stop and wait for its "stopped"; True when the record moved to the new deployment."""
        assert rec.switch is not None
        old = rec.switch.from_deployment_id
        mid = rec.id
        try:
            self._deploy.ensure_connection(mid)
        except Exception as exc:  # noqa: BLE001 - nothing was asked of the agent: the old models keep running
            self._deploy.abort_switch(mid, switch_aborted_message(f"无法连接这台机器，未发出停止请求：{exc}"))
            return False
        try:
            vm.request_agent_stop(self._ssh, self._deploy.ssh_target_for(rec), old)
        except Exception as exc:  # noqa: BLE001
            self._abandon(rec, f"无法向旧模型的代理发出停止请求：{exc}")
            return False
        self._log(mid, f"已请求旧部署 {old} 的代理停止它的实例（不释放机器），最多等待 {SWITCH_STOP_WAIT_S:.0f} 秒")
        st = self._await_stopped(rec)
        if st is None:
            return False
        # The old agent has stopped: from here on nothing goes back to the old deployment.
        try:
            self._deploy.sync_vm_logs(mid)  # the old agent's last lines, before its directory is cleared
            if st.error:
                self._deploy.fail_switch_stopped(mid, f"但{st.error}")
                return False
            self._log(mid, "旧模型的代理已停止，开始部署新模型")
            return self._deploy.commit_switch(mid)
        except Exception as exc:  # noqa: BLE001 - the machine is kept, as for any failure after the stop
            self._deploy.fail_switch_stopped(mid, f"随后出错：{self._deploy.converted(mid, '更换模型出错', exc)}")
            return False

    def _await_stopped(self, rec: MachineRecord) -> vm.VmStatus | None:
        """The old agent's "stopped" status within SWITCH_STOP_WAIT_S; None when the switch was given up meanwhile
        (not in time, or the agent began releasing the machine itself) or the machine was stopped."""
        assert rec.switch is not None
        old = rec.switch.from_deployment_id
        give_up_at = self._clock() + SWITCH_STOP_WAIT_S
        while True:
            try:
                st = vm.probe(self._ssh, self._deploy.ssh_target_for(rec))
            except Exception as exc:  # noqa: BLE001 - looked again at the next poll; reported if it lasts
                last = f"读取状态文件失败：{exc}"
            else:
                if st.deployment_id == old and st.phase == "stopped":
                    return st
                if st.deployment_id == old and st.phase == "releasing":  # it never stops once its release began
                    self._deploy.abort_switch(rec.id, self_release_message(st.release_reason))
                    return None
                last = f"状态文件属于部署 {st.deployment_id}，阶段 {st.phase}"
            if self._clock() >= give_up_at:
                self._abandon(rec, f"旧模型 {SWITCH_STOP_WAIT_S:.0f} 秒内未停止（最后一次读取：{last}）")
                return None
            if self._deploy.wait_or_stopped(rec.id, STOP_POLL_S):
                return None  # stopped meanwhile: its release ends the record
