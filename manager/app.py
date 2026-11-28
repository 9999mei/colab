"""Business facade assembling StateView and dispatching all management API actions (biz layer)."""

from __future__ import annotations

import os
import secrets
import socket
import sys
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from manager import apitest, colab_lib, netinfo, notify, release, takeover
from manager.accounts import AccountManager, mask_email
from manager.apitest import ApiTestError
from manager.catalog import CatalogStore, GpuSpec, reasons_summary
from manager.catalog_edit import CatalogEditor
from manager.colab_lib import ServerAssignment
from manager.comfy_listeners import ComfyUiListeners
from manager.config import Config
from manager.contract import (
    AccountAddRequest,
    AccountAddResponse,
    AccountMaxMachinesRequest,
    AccountThresholdRequest,
    AccountView,
    ActionView,
    ApiError,
    AuthStatus,
    BaseUrlsView,
    CatalogView,
    ComfyUiView,
    ClearEndedResponse,
    DeployRequest,
    DeployResponse,
    ErrorCode,
    FailureKind,
    FitView,
    GENERATE_KINDS,
    InspectionView,
    GatewayKeyView,
    GatewayTestRequest,
    GatewayView,
    IdleUpdateRequest,
    ImageTestResult,
    LlmTestResult,
    LogSource,
    LogView,
    MachineAlert,
    MachinePhase,
    MachineSwitchRequest,
    MachineView,
    ModelKind,
    OAuthStartRequest,
    OAuthStartResponse,
    PageAccessRequest,
    PageAccessView,
    PingView,
    PresetCheckRequest,
    PresetCreateResponse,
    PresetDeployActionView,
    PresetDraft,
    PresetMachineDraft,
    PresetMachineView,
    PresetStatus,
    PresetView,
    ROUTE_PREFIX,
    StateView,
    TERMINAL_PHASES,
    TestResult,
    ThresholdAction,
    TakeoverRequest,
    TodoKind,
    TodoView,
    UnmanagedRef,
    UnmanagedReleaseResponse,
    UnmanagedView,
    VideoTestResult,
)
from manager.deploy import DeployManager, MachineRecord, Taken, preset_all_running
from manager.deploy_models import MachineInstanceRecord, TakeoverFacts
from manager.gateway import GatewayKeyStore, GatewayServer
from manager.generate import GenerateService
from manager.local_comfy import LocalComfy
from manager.local_runtime import LocalRuntime
from manager.hf_resolve import Resolver
from manager.monitor import Monitor
from manager.oauth import OAuthManager
from manager.page_access import PageAccess, SettingNotSaved
from manager.presets import PresetManager, PresetRecord, same_draft
from manager.ssh_link import SshLink
from manager.store import JsonStore
from manager.switch import SwitchService
from manager.takeover import TakeoverService


def unmanaged_todo_message(email: str, count: int, accelerators: list[str]) -> str:
    """The to-do for an account's unmanaged machines; it states the rule that the manager never releases them."""
    gpu_txt = "、".join(sorted(set(accelerators)))
    return (
        f"{mask_email(email)} 有 {count} 台未受管理机器（{gpu_txt}），仍在计费；"
        "管理器不会自动释放它们（余额低于阈值时也不会），请接管或释放"
    )


def account_anchor(email: str) -> str:
    local = email.split("@", 1)[0]
    safe = "".join(ch if ch.isalnum() or ch in ("-", "_") else "-" for ch in local)
    return f"#acct-{safe or 'account'}"


def _preset_status(preset: PresetRecord, records: list[MachineRecord]) -> PresetStatus:
    non_term = [r for r in records if r.preset_id == preset.id and r.phase not in TERMINAL_PHASES]
    if not non_term:
        return PresetStatus.undeployed
    if any(
        r.phase in (MachinePhase.release_failed, MachinePhase.failed) or r.alert is not None
        for r in non_term
    ):
        return PresetStatus.attention
    if any(r.phase == MachinePhase.releasing for r in non_term):
        return PresetStatus.releasing
    if len(non_term) < len(preset.machines):
        return PresetStatus.partial
    if any(r.phase == MachinePhase.allocating for r in non_term):
        return PresetStatus.allocating
    if any(r.phase == MachinePhase.deploying for r in non_term):
        return PresetStatus.deploying
    return PresetStatus.running


class ManagerApp:
    """Single business facade connecting accounts, presets, deploy, monitor, gateway, and catalog."""

    def __init__(
        self,
        *,
        config: Config,
        catalog_store: CatalogStore,
        store: JsonStore,
        oauth: OAuthManager,
        accounts: AccountManager,
        presets: PresetManager,
        deploy: DeployManager,
        key_store: GatewayKeyStore,
        ssh: SshLink,
        gateway: GatewayServer,
        monitor: Monitor,
        lan_ip_fn: Callable[[], str | None] = netinfo.detect_lan_ip,
        test_llm_fn: Callable[..., LlmTestResult] = apitest.test_llm_via_gateway,
        test_image_fn: Callable[..., ImageTestResult] = apitest.test_image_via_gateway,
        test_video_fn: Callable[..., VideoTestResult] = apitest.test_video_via_gateway,
        unassign_fn: Callable[[Path, str], None] = colab_lib.unassign,
        list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
        self_check_fn: Callable[[], None] = colab_lib.self_check,
        export_keyring_fn: Callable[[], dict[str, Any] | None] = colab_lib.export_keyring_token,
        clock_fn: Callable[[], float] = time.time,
        async_stop: bool = True,
        resolver: Resolver | None = None,
        local_runtime: LocalRuntime | None = None,
    ) -> None:
        self.config = config
        self.catalog_store = catalog_store
        self.store = store
        self.oauth = oauth
        self.accounts = accounts
        self.presets = presets
        self.deploy = deploy
        self.key_store = key_store
        self.ssh = ssh
        self.gateway = gateway
        self.monitor = monitor
        self._lan_ip_fn = lan_ip_fn
        self._test_llm_fn = test_llm_fn
        self._test_image_fn = test_image_fn
        self._test_video_fn = test_video_fn
        self._unassign_fn = unassign_fn
        self._list_fn = list_fn
        self._self_check_fn = self_check_fn
        self._export_keyring_fn = export_keyring_fn
        self._clock = clock_fn
        self._async_stop = async_stop
        self.catalog = CatalogEditor(
            store=catalog_store,
            writer=deploy,
            presets=presets,
            resolver=resolver or Resolver(),
            project_root=config.project_root,
        )
        self.local_comfy = LocalComfy(
            store=JsonStore(config.local_comfy_path), catalog_store=catalog_store, project_root=config.project_root,
            runtime=local_runtime or LocalRuntime(config.project_root),
        )
        self.generate = GenerateService(deploy=deploy, project_root=config.project_root, local=self.local_comfy)
        self.page_access = PageAccess(store)
        # Wired here, in the app's own construction, so every way of building the app (from_config,
        # the real-test harness, the screenshot tool's live server) gets the same listeners.
        self.listeners = ComfyUiListeners(lan_enabled=self.page_access.enabled)
        self.page_access.add_cut(self.listeners.close_lan_connections)
        deploy.observe_routes(self.listeners.apply)
        self.takeovers = TakeoverService(
            config=config,
            ssh=ssh,
            account_emails=accounts.list_emails,
            refresh_account=self._refresh_account,
            listed_unmanaged=self._listed_unmanaged,
            is_being_released=deploy.is_being_released,
            log_fn=lambda msg: print(f"[takeover] {msg}", file=sys.stderr),
        )
        self.switches = SwitchService(deploy=deploy, accounts=accounts, catalog_store=catalog_store, ssh=ssh, clock_fn=clock_fn)

    @classmethod
    def from_config(
        cls,
        config: Config,
        *,
        gateway_host: str = "0.0.0.0",
        spawn_workers: bool = True,
        async_stop: bool = True,
    ) -> ManagerApp:
        catalog_store = CatalogStore(config.catalog_path, config.project_root)
        store = JsonStore(config.state_path)
        oauth = OAuthManager()
        accounts = AccountManager(config, store, oauth)
        presets = PresetManager(store)
        ssh = SshLink()
        on_notify = lambda title, body: notify.send_notification(title, body)
        deploy = DeployManager(
            config=config,
            store=store,
            catalog_store=catalog_store,
            accounts=accounts,
            presets=presets,
            ssh=ssh,
            on_notify=on_notify,
            spawn_workers=spawn_workers,
        )
        key_store = GatewayKeyStore(config.gateway_key_path)
        gateway = GatewayServer(
            host=gateway_host,
            port=config.gateway_port,
            key_store=key_store,
            routes_fn=deploy.routes,
            catalog_store=catalog_store,
            max_body=config.gateway_max_body,
            lsof_bin=config.lsof_bin,
            on_access_log=lambda mid, line: deploy.append_log(mid, LogSource.gateway, "gateway", line),
        )
        monitor = Monitor(
            config=config,
            accounts=accounts,
            deploy=deploy,
            ssh=ssh,
            notify_fn=on_notify,
            async_release=async_stop,
        )
        return cls(
            config=config,
            catalog_store=catalog_store,
            store=store,
            oauth=oauth,
            accounts=accounts,
            presets=presets,
            deploy=deploy,
            key_store=key_store,
            ssh=ssh,
            gateway=gateway,
            monitor=monitor,
            async_stop=async_stop,
        )

    def _effective_gateway_port(self) -> int:
        try:
            return self.gateway.bound_port
        except AssertionError:
            return self.config.gateway_port

    def startup(self, *, start_gateway: bool = True, start_monitor: bool = True) -> None:
        """Run startup self-check, load catalog, import keyring once, adopt state, start services."""
        self.page_access.load()
        self.local_comfy.load()
        self.accounts.load()
        self._self_check_fn()
        self.catalog_store.reload()
        self.accounts.import_keyring_once(export_fn=self._export_keyring_fn)
        self.takeovers.sweep()  # before any request: what an inspection interrupted by a crash left
        self.deploy.startup_adopt()
        self.switches.resume()  # the switches startup_adopt left to it
        self.listeners.start()
        self.deploy.refresh_routes()
        self.local_comfy.start()
        if start_gateway:
            self.gateway.start()
        if start_monitor:
            self.monitor.start()

    def shutdown(self) -> None:
        self.monitor.stop()
        self.gateway.stop()
        self.listeners.stop()
        self.local_comfy.stop()

    # ---------- Read views ----------

    def _instance_extras(
        self, rec: MachineRecord, inst: MachineInstanceRecord
    ) -> tuple[ActionView | None, ComfyUiView | None]:
        """生成 offer and native interface of one instance; both null for an llm instance."""
        if inst.kind not in GENERATE_KINDS:
            return None, None
        target = GenerateService.target(rec, inst, self.deploy.routes())
        return (
            self.generate.instance_action(rec, inst),
            self.listeners.view(target, inst.kind, inst.served_name, rec.id),
        )

    def ping(self) -> PingView:
        return PingView(ok=True, pid=os.getpid(), lan_url=self.page_access.view(self._lan_ip_fn()).lan_url)

    def state(self) -> StateView:
        catalog_view = self.catalog.catalog_view()
        records = self.deploy.list_records()
        managed_by_acct = self.deploy.managed_endpoints_by_account()
        active_counts = self.deploy.active_counts_by_account()
        active_infos = self.deploy.active_machine_infos()

        placement_facts = self.accounts.placement_facts(
            managed_endpoints_by_account=managed_by_acct,
            hidden=self.deploy.adoptable_by_waiting_allocation,
        )
        account_views = self.accounts.views(
            catalog=self.catalog_store.last_good,
            active_counts=active_counts,
            has_any_machines=self.deploy.has_non_terminal_for_account,
        )
        machine_views = self.deploy.build_machine_views(self._instance_extras, self.switches.action)

        # Index active machine IDs per (preset_id, machine_index).
        active_id_by_slot: dict[tuple[str, int], str] = {}
        for rec in records:
            if rec.phase not in TERMINAL_PHASES and rec.preset_id is not None:
                active_id_by_slot[(rec.preset_id, rec.index)] = rec.id

        preset_views: list[PresetView] = []
        for preset in self.presets.list_presets():
            starts = self.deploy.starting_indices_for_preset(preset)
            fit = self.presets.check(
                preset.to_draft(),
                catalog=self.catalog_store.last_good,
                catalog_error=self.catalog_store.error,
                accounts=placement_facts,
                active_machines=active_infos,
                starting_indices=starts,
            )
            busy = self.deploy.has_non_terminal_for_preset(preset.id)
            if not starts:
                deploy_action = PresetDeployActionView(
                    allowed=False, reason="所有机器都在运行中", starts=[]
                )
            elif not fit.ok:
                deploy_action = PresetDeployActionView(
                    allowed=False,
                    reason=fit.reasons[0].message if fit.reasons else "部署前检查未通过",
                    starts=[],
                )
            else:
                deploy_action = PresetDeployActionView(allowed=True, reason=None, starts=starts)

            if busy:
                edit_action = ActionView(allowed=False, reason="有未结束的机器，先停止")
            elif self.catalog_store.has_error:
                edit_action = ActionView(
                    allowed=False, reason="models.json 读取失败，请修复后重新加载"
                )
            else:
                edit_action = ActionView(allowed=True, reason=None)

            preset_views.append(
                PresetView(
                    id=preset.id,
                    name=preset.name,
                    idle_minutes=preset.idle_minutes,
                    status=_preset_status(preset, records),
                    machines=[
                        PresetMachineView(
                            index=idx,
                            account=pm.account,
                            gpu=pm.gpu,
                            models=list(pm.models),
                            high_mem=pm.high_mem,
                            machine_id=active_id_by_slot.get((preset.id, idx)),
                        )
                        for idx, pm in enumerate(preset.machines)
                    ],
                    fit=fit,
                    deploy=deploy_action,
                    edit=edit_action,
                )
            )

        gw_port = self._effective_gateway_port()
        lan_ip = self._lan_ip_fn()
        local_url = f"http://127.0.0.1:{gw_port}"
        lan_url = f"http://{lan_ip}:{gw_port}" if lan_ip else None
        base_host = lan_url or local_url
        gateway_view = GatewayView(
            lan_url=lan_url,
            local_url=local_url,
            key_masked=self.key_store.masked(),
            base_urls=BaseUrlsView(
                llm=f"{base_host}{ROUTE_PREFIX[ModelKind.llm]}",
                image=f"{base_host}{ROUTE_PREFIX[ModelKind.image]}",
                video=f"{base_host}{ROUTE_PREFIX[ModelKind.video]}",
            ),
            routes=list(self.deploy.routes().views),
        )

        unmanaged_views: list[UnmanagedView] = []
        for email in self.accounts.list_emails():
            managed_eps = managed_by_acct.get(email, frozenset())
            for a in self.accounts.unmanaged_assignments(
                email,
                managed_endpoints=managed_eps,
                hidden=self.deploy.adoptable_by_waiting_allocation,
            ):
                unmanaged_views.append(
                    UnmanagedView(
                        account=email,
                        accelerator=a.accelerator or "UNKNOWN",
                        endpoint=a.endpoint,
                        takeover=takeover.offered(a.accelerator),
                    )
                )

        todos = self._build_todos(catalog_view, account_views, machine_views, unmanaged_views)
        return StateView(
            catalog=catalog_view,
            accounts=account_views,
            presets=preset_views,
            machines=machine_views,
            gateway=gateway_view,
            page_access=self.page_access.view(lan_ip),
            unmanaged=unmanaged_views,
            todo=todos,
            local_comfy=self.local_comfy.view(),
        )

    def _build_todos(
        self,
        catalog_view: CatalogView,
        accounts: list[AccountView],
        machines: list[MachineView],
        unmanaged: list[UnmanagedView],
    ) -> list[TodoView]:
        todos: list[TodoView] = []

        if catalog_view.error is not None:
            todos.append(
                TodoView(
                    kind=TodoKind.catalog_error,
                    message=f"models.json 读取失败：{reasons_summary(catalog_view.error.reasons)}",
                    anchor="#catalog",
                )
            )

        for acct in accounts:
            anchor = account_anchor(acct.email)
            if acct.auth == AuthStatus.reauth_required:
                todos.append(
                    TodoView(
                        kind=TodoKind.reauth_required,
                        message=f"{acct.email_masked} 授权已过期：机器可能仍在计费，请重新授权",
                        anchor=anchor,
                    )
                )
            if acct.below_threshold and acct.balance is not None:
                act_txt = (
                    "按设置自动释放机器" if acct.action == ThresholdAction.release else "按设置只提醒"
                )
                todos.append(
                    TodoView(
                        kind=TodoKind.low_balance,
                        message=f"{acct.email_masked} 余额 {acct.balance:.2f} 低于阈值 {acct.threshold:g}：{act_txt}",
                        anchor=anchor,
                    )
                )

        for m in machines:
            label = f"机器 {m.index + 1}"
            anchor = f"#m-{m.id}"
            if m.phase == MachinePhase.release_failed:
                detail = m.release_error or "会话仍在列表中"
                todos.append(
                    TodoView(
                        kind=TodoKind.release_failed,
                        message=f"{label} 释放失败：{detail}",
                        anchor=anchor,
                    )
                )
            elif m.alert is not None and m.alert.kind == MachineAlert.task_lost:
                todos.append(
                    TodoView(
                        kind=TodoKind.task_lost,
                        message=f"{label} 部署进程已失去响应，请释放避免空转计费",
                        anchor=anchor,
                    )
                )
            elif m.phase == MachinePhase.failed and m.failure is not None and m.failure.kind == FailureKind.switch:
                todos.append(
                    TodoView(kind=TodoKind.switch_failed, message=f"{label} 更换模型失败：{m.failure.message}", anchor=anchor)
                )
            elif m.phase == MachinePhase.failed:
                reason = m.failure.message if m.failure else "部署失败"
                todos.append(
                    TodoView(
                        kind=TodoKind.deploy_failed,
                        message=f"{label} 部署失败：{reason}",
                        anchor=anchor,
                    )
                )
            elif m.phase == MachinePhase.alloc_failed:
                reason = m.failure.message if m.failure else "申请失败"
                todos.append(
                    TodoView(
                        kind=TodoKind.alloc_failed,
                        message=f"{label} 申请失败：{reason}",
                        anchor=anchor,
                    )
                )

        if unmanaged:
            counts: Counter[str] = Counter(u.account for u in unmanaged)
            accels: dict[str, list[str]] = {}
            for u in unmanaged:
                accels.setdefault(u.account, []).append(u.accelerator)
            for email, cnt in sorted(counts.items()):
                todos.append(
                    TodoView(
                        kind=TodoKind.unmanaged,
                        message=unmanaged_todo_message(email, cnt, accels[email]),
                        anchor="#unmanaged",
                    )
                )

        return todos

    def machine_log(self, machine_id: str, *, after: int = 0) -> LogView:
        rec = self.deploy.get_record(machine_id)
        if rec.endpoint and rec.phase not in TERMINAL_PHASES:
            self.deploy.sync_vm_logs(machine_id)
        return self.deploy.logbook(machine_id).read(after=after)

    # ---------- Accounts ----------

    def start_oauth(self, req: OAuthStartRequest) -> OAuthStartResponse:
        flow_id, url = self.accounts.start_oauth(reauth_email=req.reauth_email)
        return OAuthStartResponse(flow_id=flow_id, url=url)

    def add_account(self, req: AccountAddRequest) -> AccountAddResponse:
        email = self.accounts.complete_oauth(req.flow_id, req.code)
        return AccountAddResponse(email=email)

    def update_threshold(self, email: str, req: AccountThresholdRequest) -> AccountView:
        cfg = self.accounts.update_threshold(email, threshold=req.threshold, action=req.action)
        return self._account_view(cfg.email)

    def update_max_machines(self, email: str, req: AccountMaxMachinesRequest) -> AccountView:
        """同时运行台数上限 of the account (null: 不限); the next check and deploy count against it."""
        cfg = self.accounts.update_max_machines(email, req.max_machines)
        return self._account_view(cfg.email)

    def _account_view(self, email: str) -> AccountView:
        views = self.accounts.views(
            catalog=self.catalog_store.last_good,
            active_counts=self.deploy.active_counts_by_account(),
            has_any_machines=self.deploy.has_non_terminal_for_account,
        )
        for v in views:
            if v.email == email:
                return v
        raise ApiError(ErrorCode.not_found, f"账号不存在：{email}")

    def delete_account(self, email: str) -> None:
        self.accounts.delete_account(
            email, owns_machines_fn=self.deploy.has_non_terminal_for_account
        )

    # ---------- Presets ----------

    def check_preset(self, req: PresetDraft | PresetCheckRequest) -> FitView:
        pure_draft = req.to_draft() if isinstance(req, PresetCheckRequest) else req
        source_id = req.source_preset_id if isinstance(req, PresetCheckRequest) else None
        update_preset = req.update_preset if isinstance(req, PresetCheckRequest) else False

        starting_indices: list[int] | None = None
        if source_id is not None:
            source = self.presets.get(source_id)  # 404 not_found when missing
            if not update_preset and same_draft(pure_draft, source.to_draft()):
                starts = self.deploy.starting_indices_for_preset(source)
                if not starts:  # the deploy of it would start nothing: the check answers as the deploy does
                    raise preset_all_running(source)
                starting_indices = starts

        placement_facts = self.accounts.placement_facts(
            managed_endpoints_by_account=self.deploy.managed_endpoints_by_account(),
            hidden=self.deploy.adoptable_by_waiting_allocation,
        )
        return self.presets.check(
            pure_draft,
            catalog=self.catalog_store.last_good,
            catalog_error=self.catalog_store.error,
            accounts=placement_facts,
            active_machines=self.deploy.active_machine_infos(),
            starting_indices=starting_indices,
        )

    def create_preset(self, draft: PresetDraft) -> PresetCreateResponse:
        pid = self.presets.create(draft)
        return PresetCreateResponse(id=pid)

    def update_preset(self, preset_id: str, draft: PresetDraft) -> None:
        self.presets.update(
            preset_id, draft, is_busy_fn=self.deploy.has_non_terminal_for_preset
        )

    def delete_preset(self, preset_id: str) -> None:
        self.presets.delete(preset_id, is_busy_fn=self.deploy.has_non_terminal_for_preset)

    # ---------- Deploy / machines / unmanaged ----------

    def deploy_preset(self, preset_id: str) -> DeployResponse:
        mids = self.deploy.start_preset(preset_id)
        return DeployResponse(machine_ids=mids, preset_id=preset_id)

    def deploy_draft(self, req: DeployRequest) -> DeployResponse:
        mids, pid = self.deploy.start_deploy(
            req.draft,
            source_preset_id=req.source_preset_id,
            update_preset=req.update_preset,
        )
        return DeployResponse(machine_ids=mids, preset_id=pid)

    def stop_preset(self, preset_id: str) -> None:
        self.deploy.stop_preset(preset_id, async_run=self._async_stop)

    def stop_machine(self, machine_id: str) -> None:
        self.deploy.stop_machine(machine_id, reason="user_stop", async_run=self._async_stop)

    def clear_ended_machines(self) -> ClearEndedResponse:
        return ClearEndedResponse(cleared=self.deploy.clear_ended_machines())

    def update_idle(self, machine_id: str, req: IdleUpdateRequest) -> None:
        self.deploy.update_idle(machine_id, req.idle_minutes)

    def check_switch(self, machine_id: str, req: MachineSwitchRequest) -> FitView:
        """更换模型's fit on the machine's measured figure (manager/switch.py)."""
        return self.switches.check(machine_id, req)

    def switch_models(self, machine_id: str, req: MachineSwitchRequest) -> DeployResponse:
        """Start replacing the machine's models on the same VM; the page has confirmed lost jobs first."""
        return self.switches.switch(machine_id, req)

    def set_page_access(self, req: PageAccessRequest, keep: socket.socket | None = None) -> PageAccessView:
        """局域网访问管理页; `keep` is the switching request's own connection (closed after its answer)."""
        try:
            self.page_access.set(req.lan_enabled, keep)
        except SettingNotSaved as exc:
            raise ApiError(ErrorCode.internal, str(exc)) from exc
        return self.page_access.view(self._lan_ip_fn())

    def release_unmanaged(self, req: UnmanagedRef) -> UnmanagedReleaseResponse:
        """Synchronously release an unmanaged endpoint on the HTTP worker thread (M1)."""
        cfg = self.accounts.get_config(req.account)
        email = cfg.email
        facts = self.accounts.get_facts(email)
        listed = next((a for a in facts.server_assignments or () if a.endpoint == req.endpoint), None)
        with self.deploy.unmanaged_release(email, req.endpoint, listed) as (managed_or_hidden, in_unmanaged):
            res = release.unassign_endpoint(
                account=email,
                endpoint=req.endpoint,
                cred_path=self.config.account_cred_path(email),
                is_managed_or_in_window=managed_or_hidden,
                in_unmanaged_list=in_unmanaged,
                auth_expired=(facts.auth == AuthStatus.reauth_required),
                unassign_fn=self._unassign_fn,
                list_fn=self._list_fn,
            )
            if res.assignments_after is not None:
                self._record_list(email, list(res.assignments_after))

        if not res.released:
            raise ApiError(
                ErrorCode.upstream,
                res.error or f"释放未受管理机器 {req.endpoint} 失败",
            )
        return UnmanagedReleaseResponse(released=True)

    def _record_list(self, email: str, fresh: list[ServerAssignment]) -> None:
        """A fresh list of the account, written where it is read: the account's facts and the records."""
        self.accounts.record_facts(email, assignments=fresh)
        self.deploy.observe_assignments(email, fresh)

    def _refresh_account(self, email: str) -> list[ServerAssignment]:
        """List the account now and record it: the fresh look the inspection and the take-over take."""
        try:
            fresh = list(self._list_fn(self.config.account_cred_path(email)))
        except colab_lib.AuthExpiredError as exc:
            self.accounts.record_facts(email, auth=AuthStatus.reauth_required)
            self.deploy.observe_auth_expired(email)
            raise ApiError(ErrorCode.reauth_required, f"账号 {email} 授权已过期，请先重新授权（{exc}）") from exc
        except Exception as exc:  # noqa: BLE001 - any other failure to list is the account API's answer
            raise ApiError(ErrorCode.upstream, f"读取账号 {email} 的机器列表失败：{exc}") from exc
        self._record_list(email, fresh)
        return fresh

    def _listed_unmanaged(self, email: str, endpoint: str) -> ServerAssignment | None:
        """The machine as the unmanaged list shows it now (recorded facts; no request)."""
        unmanaged = self.accounts.unmanaged_assignments(
            email,
            managed_endpoints=self.deploy.managed_endpoints_by_account().get(email, set()),
            hidden=self.deploy.adoptable_by_waiting_allocation,
        )
        return next((a for a in unmanaged if a.endpoint == endpoint), None)

    @staticmethod
    def _takeover_draft(email: str, req: TakeoverRequest, accelerator: str) -> PresetDraft:
        """The one-machine deployment a take-over is judged and started as: no preset, the listed accelerator."""
        return PresetDraft(
            name=req.name,
            idle_minutes=req.idle_minutes,
            machines=[PresetMachineDraft(account=email, gpu=accelerator, models=list(req.models))],
        )

    def inspect_unmanaged(self, req: UnmanagedRef) -> InspectionView:
        """Measure an unmanaged machine (synchronously on the HTTP worker thread, as the release does)."""
        email = self.accounts.get_config(req.account).email
        return self.takeovers.inspect(email, req.endpoint).view()

    def check_takeover(self, req: TakeoverRequest) -> FitView:
        """The take-over's fit on the measured figure of the machine's kept inspection."""
        email = self.accounts.get_config(req.account).email
        assignment, figure = self.takeovers.check_figure(email, req.endpoint)
        placement_facts = self.accounts.placement_facts(
            managed_endpoints_by_account=self.deploy.managed_endpoints_by_account(),
            hidden=self.deploy.adoptable_by_waiting_allocation,
        )
        return self.presets.check(
            self._takeover_draft(email, req, assignment.accelerator),
            catalog=self.catalog_store.last_good,
            catalog_error=self.catalog_store.error,
            accounts=placement_facts,
            active_machines=self.deploy.active_machine_infos(),
            measured={0: figure},
        )

    def take_over(self, req: TakeoverRequest) -> DeployResponse:
        """Take over the inspected machine and start deploying on it; waits first for a running inspection of it."""
        email = self.accounts.get_config(req.account).email

        def claim(assignment: ServerAssignment, figure: GpuSpec, facts: TakeoverFacts) -> str:
            draft = self._takeover_draft(email, req, assignment.accelerator)
            return self.deploy.take_over(draft, Taken(assignment, figure, facts))

        return DeployResponse(machine_ids=[self.takeovers.take_over(email, req.endpoint, claim)], preset_id=None)

    # ---------- Gateway & catalog ----------

    def get_gateway_key(self) -> GatewayKeyView:
        return GatewayKeyView(key=self.key_store.current_key())

    def regenerate_gateway_key(self) -> GatewayKeyView:
        return GatewayKeyView(key=self.key_store.regenerate_key())

    def test_gateway(self, req: GatewayTestRequest) -> TestResult:
        snapshot = self.deploy.routes()
        target = None
        for kind in (ModelKind.llm, ModelKind.image, ModelKind.video):
            cand = snapshot.lookup(kind, req.served_name)
            if cand is not None and cand.forwardable:
                target = cand
                break
        if target is None or not target.forwardable:
            raise ApiError(
                ErrorCode.not_running, f"模型 {req.served_name} 当前未就绪，无法发起测试"
            )
        port = self._effective_gateway_port()
        key = self.key_store.current_key()
        if target.kind == ModelKind.llm:
            try:
                return self._test_llm_fn(
                    gateway_port=port,
                    api_key=key,
                    served_name=req.served_name,
                )
            except ApiTestError as exc:
                raise ApiError(ErrorCode.upstream, str(exc)) from exc
        if target.kind == ModelKind.image:
            prefix = f"consolesmoke_{secrets.token_hex(4)}"
            try:
                return self._test_image_fn(
                    gateway_port=port,
                    api_key=key,
                    served_name=req.served_name,
                    prefix=prefix,
                )
            except ApiTestError as exc:
                raise ApiError(ErrorCode.upstream, str(exc)) from exc
            finally:
                if target.machine_id:
                    self.deploy.cleanup_smoke_outputs(target.machine_id, req.served_name, prefix)
        if target.kind == ModelKind.video:
            prefix = f"consolesmoke_{secrets.token_hex(4)}"
            try:
                return self._test_video_fn(
                    gateway_port=port,
                    api_key=key,
                    served_name=req.served_name,
                    prefix=prefix,
                )
            except ApiTestError as exc:
                raise ApiError(ErrorCode.upstream, str(exc)) from exc
            finally:
                if target.machine_id:
                    self.deploy.cleanup_smoke_outputs(target.machine_id, req.served_name, prefix)
        raise ApiError(
            ErrorCode.invalid_request, f"暂不支持对类型 {target.kind.value} 发起自测"
        )

    def reload_catalog(self) -> CatalogView:
        self.catalog_store.reload()
        self.deploy.refresh_routes()
        return self.catalog.catalog_view()
