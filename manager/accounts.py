"""Account lifecycle and single-writer live account facts store (biz layer)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Set
from dataclasses import dataclass
from typing import Any

from google.oauth2.credentials import Credentials

from manager import colab_lib
from manager.catalog import Catalog
from manager.colab_lib import CcuSnapshot, ServerAssignment
from manager.config import Config
from manager.contract import (
    AccountGpuView,
    AccountView,
    ApiError,
    AuthStatus,
    ErrorCode,
    ThresholdAction,
)
from manager.oauth import OAuthManager, write_credentials_atomic
from manager.page_access import StoredSettingError
from manager.placement import AccountFacts
from manager.store import JsonStore


def mask_email(email: str) -> str:
    if "@" not in email:
        return email[:2] + "***"
    local, domain = email.split("@", 1)
    prefix = local[:2] if len(local) > 2 else local[:1]
    return f"{prefix}***@{domain}"


class AccountSettingError(StoredSettingError):
    """state.json holds an account setting that cannot be used (it is written only through the page; a hand edit)."""


@dataclass(frozen=True)
class AccountConfig:
    email: str
    threshold: float = 0.0
    action: ThresholdAction = ThresholdAction.remind
    max_machines: int | None = None  # 同时运行台数上限; None = 不限 (Colab decides)


@dataclass(frozen=True)
class AccountRuntimeFacts:
    """Immutable snapshot of live facts for one account (written ONLY via record_facts)."""

    auth: AuthStatus = AuthStatus.unknown
    balance: float | None = None
    rate_hourly: float | None = None
    eligible_gpus: frozenset[str] | None = None
    ineligible_gpus: frozenset[str] = frozenset()
    server_assignments: tuple[ServerAssignment, ...] | None = None
    last_ccu_at: float | None = None
    last_list_at: float | None = None


def _default_fetch_email_from_token(token_dict: dict[str, Any]) -> str:
    from manager.oauth import fetch_user_email

    creds = Credentials.from_authorized_user_info(token_dict, colab_lib.oauth_scopes())
    return fetch_user_email(creds)


class AccountManager:
    """Manages persistent accounts and serves as the sole writer of live account facts."""

    def __init__(
        self,
        config: Config,
        store: JsonStore,
        oauth: OAuthManager,
        *,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self._config = config
        self._store = store
        self._oauth = oauth
        self._clock = clock_fn
        self._lock = threading.RLock()
        self._facts: dict[str, AccountRuntimeFacts] = {}

    def _persisted_accounts(self) -> dict[str, AccountConfig]:
        doc = self._store.read()
        raw = doc.get("accounts") or {}
        out: dict[str, AccountConfig] = {}
        for email, item in raw.items():
            out[email] = AccountConfig(
                email=email,
                threshold=float(item.get("threshold", 0.0)),
                action=ThresholdAction(item.get("action", ThresholdAction.remind.value)),
                max_machines=self._stored_max_machines(email, item.get("max_machines")),
            )
        return out

    def _stored_max_machines(self, email: str, raw: Any) -> int | None:
        """同时运行台数上限 as stored: null (不限) or an integer of at least 1, the values the page can write."""
        if raw is None or (isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1):
            return raw
        raise AccountSettingError(
            f"{self._store.path} 中账号 {email} 的 max_machines 必须是不小于 1 的整数或 null（不限），读到 {raw!r}"
        )

    def load(self) -> None:
        """Read the stored account settings (manager start): one that cannot be used stops the start."""
        self._persisted_accounts()

    def list_emails(self) -> list[str]:
        return sorted(self._persisted_accounts().keys())

    def get_config(self, email: str) -> AccountConfig:
        norm = email.strip().lower()
        accts = self._persisted_accounts()
        if norm not in accts:
            raise ApiError(ErrorCode.not_found, f"账号不存在：{email}")
        return accts[norm]

    def get_facts(self, email: str) -> AccountRuntimeFacts:
        norm = email.strip().lower()
        with self._lock:
            return self._facts.get(norm, AccountRuntimeFacts())

    def record_facts(
        self,
        email: str,
        *,
        auth: AuthStatus | None = None,
        ccu: CcuSnapshot | None = None,
        assignments: list[ServerAssignment] | None = None,
        at: float | None = None,
    ) -> AccountRuntimeFacts:
        """Single authoritative write path for all live account facts (ccu, list, auth)."""
        norm = email.strip().lower()
        now = float(self._clock() if at is None else at)
        with self._lock:
            prev = self._facts.get(norm, AccountRuntimeFacts())
            next_auth = auth if auth is not None else prev.auth
            next_balance = prev.balance
            next_rate = prev.rate_hourly
            next_elig = prev.eligible_gpus
            next_inelig = prev.ineligible_gpus
            next_ccu_at = prev.last_ccu_at
            next_assigns = prev.server_assignments
            next_list_at = prev.last_list_at

            if ccu is not None:
                next_balance = float(ccu.balance)
                next_rate = float(ccu.rate_hourly)
                next_elig = frozenset(ccu.eligible_gpus)
                next_inelig = frozenset(ccu.ineligible_gpus)
                next_ccu_at = now
                if auth is None:
                    next_auth = AuthStatus.ok

            if assignments is not None:
                next_assigns = tuple(assignments)
                next_list_at = now
                if auth is None:
                    next_auth = AuthStatus.ok

            updated = AccountRuntimeFacts(
                auth=next_auth,
                balance=next_balance,
                rate_hourly=next_rate,
                eligible_gpus=next_elig,
                ineligible_gpus=next_inelig,
                server_assignments=next_assigns,
                last_ccu_at=next_ccu_at,
                last_list_at=next_list_at,
            )
            self._facts[norm] = updated
            return updated

    def import_keyring_once(
        self,
        *,
        export_fn: Callable[[], dict[str, Any] | None] = colab_lib.export_keyring_token,
        fetch_email_fn: Callable[[dict[str, Any]], str] = _default_fetch_email_from_token,
    ) -> str | None:
        """Import existing colab-cli keyring credentials at most once in the store's lifetime."""
        if self._store.read().get("keyring_imported"):
            return None

        imported_email: str | None = None
        token = export_fn()
        if token is not None:
            try:
                email = fetch_email_fn(token).strip().lower()
                if "@" in email:
                    write_credentials_atomic(self._config.account_cred_path(email), token)
                    imported_email = email
            except Exception:  # noqa: BLE001
                imported_email = None

        def _mark(doc: dict[str, Any]) -> None:
            doc["keyring_imported"] = True
            if imported_email is not None:
                accts = doc.setdefault("accounts", {})
                accts.setdefault(
                    imported_email,
                    {
                        "email": imported_email,
                        "threshold": 0.0,
                        "action": ThresholdAction.remind.value,
                    },
                )

        self._store.update(_mark)
        if imported_email is not None:
            self.record_facts(imported_email, auth=AuthStatus.ok)
        return imported_email

    def start_oauth(self, *, reauth_email: str | None = None) -> tuple[str, str]:
        target: str | None = None
        if reauth_email is not None:
            target = self.get_config(reauth_email).email
        return self._oauth.start_flow(reauth_email=target)

    def complete_oauth(self, flow_id: str, code: str) -> str:
        email = self._oauth.finish_flow(
            flow_id, code, cred_path_for=self._config.account_cred_path
        )

        def _save(doc: dict[str, Any]) -> None:
            accts = doc.setdefault("accounts", {})
            accts.setdefault(
                email,
                {
                    "email": email,
                    "threshold": 0.0,
                    "action": ThresholdAction.remind.value,
                },
            )

        self._store.update(_save)
        self.record_facts(email, auth=AuthStatus.ok)
        return email

    def update_threshold(
        self, email: str, *, threshold: float, action: ThresholdAction
    ) -> AccountConfig:
        norm = self.get_config(email).email
        if isinstance(threshold, bool) or threshold < 0:
            raise ApiError(ErrorCode.invalid_request, "阈值必须为非负数")

        def _mut(doc: dict[str, Any]) -> None:
            accts = doc.setdefault("accounts", {})
            if norm not in accts:
                raise ApiError(ErrorCode.not_found, f"账号不存在：{email}")
            accts[norm]["threshold"] = float(threshold)
            accts[norm]["action"] = action.value

        self._store.update(_mut)
        return self.get_config(norm)

    def update_max_machines(self, email: str, max_machines: int | None) -> AccountConfig:
        """Set the account's 同时运行台数上限 (None: 不限); the request model has checked it (>= 1 or null)."""
        norm = self.get_config(email).email

        def _mut(doc: dict[str, Any]) -> None:
            accts = doc.setdefault("accounts", {})
            if norm not in accts:
                raise ApiError(ErrorCode.not_found, f"账号不存在：{email}")
            accts[norm]["max_machines"] = max_machines

        self._store.update(_mut)
        return self.get_config(norm)

    def delete_account(
        self, email: str, *, owns_machines_fn: Callable[[str], bool]
    ) -> None:
        norm = self.get_config(email).email
        if owns_machines_fn(norm):
            raise ApiError(ErrorCode.owns_machines, f"账号 {norm} 仍有未结束的机器，请先停止并释放")

        def _mut(doc: dict[str, Any]) -> None:
            accts = doc.get("accounts") or {}
            if norm not in accts:
                raise ApiError(ErrorCode.not_found, f"账号不存在：{email}")
            del accts[norm]

        self._store.update(_mut)
        self._config.account_cred_path(norm).unlink(missing_ok=True)
        self._config.account_sessions_path(norm).unlink(missing_ok=True)
        with self._lock:
            self._facts.pop(norm, None)

    def unmanaged_assignments(
        self,
        email: str,
        *,
        managed_endpoints: Set[str],
        hidden: Callable[[str, ServerAssignment], bool],
    ) -> list[ServerAssignment]:
        """Server assignments of `email` that no record manages and that `hidden` does not hide (one a waiting
        allocation could adopt: DeployManager.adoptable_by_waiting_allocation)."""
        norm = email.strip().lower()
        facts = self.get_facts(norm)
        if facts.server_assignments is None:
            return []
        return [
            a
            for a in facts.server_assignments
            if a.endpoint not in managed_endpoints and not hidden(norm, a)
        ]

    def placement_facts(
        self,
        *,
        managed_endpoints_by_account: Mapping[str, Set[str]],
        hidden: Callable[[str, ServerAssignment], bool],
    ) -> dict[str, AccountFacts]:
        """Build pure AccountFacts snapshots consumed by placement.fit()."""
        out: dict[str, AccountFacts] = {}
        for email, cfg in self._persisted_accounts().items():
            facts = self.get_facts(email)
            if facts.server_assignments is None:
                unmanaged_count: int | None = None
            else:
                managed_eps = managed_endpoints_by_account.get(email, frozenset())
                unmanaged_count = len(
                    self.unmanaged_assignments(
                        email,
                        managed_endpoints=managed_eps,
                        hidden=hidden,
                    )
                )
            out[email] = AccountFacts(
                email=email,
                auth=facts.auth,
                balance=facts.balance,
                threshold=cfg.threshold,
                eligible_gpus=facts.eligible_gpus,
                unmanaged_count=unmanaged_count,
                max_machines=cfg.max_machines,
            )
        return out

    def views(
        self,
        *,
        catalog: Catalog | None,
        active_counts: Mapping[str, int],
        has_any_machines: Callable[[str], bool],
    ) -> list[AccountView]:
        result: list[AccountView] = []
        for email, cfg in sorted(self._persisted_accounts().items()):
            facts = self.get_facts(email)
            count = active_counts.get(email, 0)
            owns = has_any_machines(email)
            hours_left: float | None = None
            if facts.balance is not None and facts.rate_hourly and facts.rate_hourly > 0:
                hours_left = round(facts.balance / facts.rate_hourly, 1)
            below = (
                facts.balance is not None
                and cfg.threshold > 0
                and facts.balance < cfg.threshold
            )
            gpus_view: list[AccountGpuView] = []
            if facts.eligible_gpus is not None:
                seen_ids: list[str] = []
                for gid in sorted(facts.eligible_gpus):
                    seen_ids.append(gid)
                    vram = catalog.gpus[gid].vram_gib if (catalog and gid in catalog.gpus) else None
                    gpus_view.append(AccountGpuView(id=gid, eligible=True, vram_gib=vram))
                for gid in sorted(facts.ineligible_gpus):
                    if gid not in seen_ids:
                        vram = (
                            catalog.gpus[gid].vram_gib
                            if (catalog and gid in catalog.gpus)
                            else None
                        )
                        gpus_view.append(AccountGpuView(id=gid, eligible=False, vram_gib=vram))

            result.append(
                AccountView(
                    email_masked=mask_email(email),
                    email=email,
                    auth=facts.auth,
                    balance=facts.balance,
                    rate_hourly=facts.rate_hourly,
                    hours_left=hours_left,
                    threshold=cfg.threshold,
                    action=cfg.action,
                    below_threshold=below,
                    max_machines=cfg.max_machines,
                    gpus=gpus_view,
                    machines_count=count,
                    deletable=not owns,
                    delete_reason="有未结束的机器，先释放" if owns else None,
                )
            )
        return result
