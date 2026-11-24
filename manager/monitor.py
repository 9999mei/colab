"""Background monitor thread (5s probe, 30s ccu, 60s list_assignments, low-balance actions)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path

from manager import colab_lib, notify, vm
from manager.accounts import AccountManager, mask_email
from manager.colab_lib import AuthExpiredError, CcuSnapshot, ServerAssignment
from manager.config import Config
from manager.contract import (
    AuthStatus,
    MachinePhase,
    ThresholdAction,
)
from manager.deploy import DeployManager
from manager.ssh_link import MachineSshTarget, MasterMissing, SshLink
from manager.vm import VmStatus

PROBE_INTERVAL_S = 5.0
CCU_INTERVAL_S = 30.0
LIST_INTERVAL_S = 60.0


class Monitor:
    """Periodic poller feeding live facts into accounts.record_facts() and deploy.observe_*()."""

    def __init__(
        self,
        *,
        config: Config,
        accounts: AccountManager,
        deploy: DeployManager,
        ssh: SshLink,
        clock_fn: Callable[[], float] = time.time,
        ccu_fn: Callable[[Path], CcuSnapshot] = colab_lib.ccu_info,
        list_fn: Callable[[Path], list[ServerAssignment]] = colab_lib.list_assignments,
        probe_fn: Callable[[SshLink, MachineSshTarget], VmStatus] = vm.probe,
        notify_fn: Callable[[str, str], None] | None = None,
        async_release: bool = True,
    ) -> None:
        self._config = config
        self._accounts = accounts
        self._deploy = deploy
        self._ssh = ssh
        self._clock = clock_fn
        self._ccu_fn = ccu_fn
        self._list_fn = list_fn
        self._probe_fn = probe_fn
        self._notify = notify_fn or (
            lambda title, body: notify.send_notification(self._config.notify_bin, title, body)
        )
        self._async_release = async_release

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_probe_at: float | None = None
        self._last_ccu_at: float | None = None
        self._last_list_at: float | None = None
        self._low_balance_latched: dict[str, ThresholdAction] = {}

    def _poll_ccu(self) -> None:
        for email in self._accounts.list_emails():
            cred_path = self._config.account_cred_path(email)
            try:
                snap = self._ccu_fn(cred_path)
            except AuthExpiredError:
                self._accounts.record_facts(email, auth=AuthStatus.reauth_required)
                self._deploy.observe_auth_expired(email)
                continue
            except Exception:  # noqa: BLE001
                continue

            self._accounts.record_facts(email, ccu=snap)
            self._deploy.observe_ccu(email, snap)
            self._check_low_balance(email, snap.balance)

    def _check_low_balance(self, email: str, balance: float) -> None:
        cfg = self._accounts.get_config(email)
        if cfg.threshold <= 0 or balance >= cfg.threshold:
            self._low_balance_latched.pop(email, None)
            return

        if self._low_balance_latched.get(email) == cfg.action:
            return
        self._low_balance_latched[email] = cfg.action
        masked = mask_email(email)
        if cfg.action == ThresholdAction.remind:
            self._notify(
                "Colab 账号余额偏低",
                f"{masked} 当前余额 {balance:.2f} 低于阈值 {cfg.threshold:g}（按设置仅提醒）",
            )
        elif cfg.action == ThresholdAction.release:
            stopped = self._deploy.stop_account_machines(email, async_run=self._async_release)
            self._notify(
                "Colab 低余额自动释放",
                f"{masked} 余额 {balance:.2f} 低于阈值 {cfg.threshold:g}，已触发释放 {len(stopped)} 台机器",
            )

    def _poll_lists(self) -> None:
        for email in self._accounts.list_emails():
            cred_path = self._config.account_cred_path(email)
            try:
                assigns = self._list_fn(cred_path)
            except AuthExpiredError:
                self._accounts.record_facts(email, auth=AuthStatus.reauth_required)
                self._deploy.observe_auth_expired(email)
                continue
            except Exception:  # noqa: BLE001
                continue

            self._accounts.record_facts(email, assignments=assigns)
            self._deploy.observe_assignments(email, assigns)

    def _poll_probes(self) -> None:
        for rec in self._deploy.list_records():
            if not rec.endpoint or rec.phase not in {
                MachinePhase.deploying,
                MachinePhase.running,
                MachinePhase.failed,
            }:
                continue
            if self._deploy.is_bootstrapping(rec.id):
                continue
            target = self._deploy.ssh_target_for(rec)
            try:
                status = self._probe_fn(self._ssh, target)
            except MasterMissing:
                self._deploy.reconnect_machine(rec.id)
                continue
            except Exception as exc:  # noqa: BLE001
                self._deploy.observe_probe_unreachable(rec.id, f"探测 VM 状态失败：{exc}")
                continue
            self._deploy.observe_probe(rec.id, status)

    def tick(self) -> None:
        """Run any due monitor cycles (5s probe, 30s ccu, 60s list_assignments)."""
        now = self._clock()
        if self._last_ccu_at is None or (now - self._last_ccu_at) >= CCU_INTERVAL_S:
            self._last_ccu_at = now
            self._poll_ccu()
        if self._last_list_at is None or (now - self._last_list_at) >= LIST_INTERVAL_S:
            self._last_list_at = now
            self._poll_lists()
        if self._last_probe_at is None or (now - self._last_probe_at) >= PROBE_INTERVAL_S:
            self._last_probe_at = now
            self._poll_probes()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.is_set():
                try:
                    self.tick()
                except Exception:  # noqa: BLE001
                    pass
                self._stop_event.wait(1.0)

        self._thread = threading.Thread(target=_loop, daemon=True, name="colab-monitor")
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
