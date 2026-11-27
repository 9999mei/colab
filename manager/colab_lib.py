"""Single isolation boundary wrapping google-colab-cli (only module allowed to import colab_cli)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import keyring
from google.auth.exceptions import RefreshError, TransportError
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from pydantic import BaseModel, ConfigDict, Field

from colab_cli import auth as cc_auth
from colab_cli import client as cc_client
from colab_cli import state as cc_state


class ColabLibIncompatibleError(RuntimeError):
    """Raised on startup if the installed colab_cli breaks private APIs we rely on."""


class AuthExpiredError(RuntimeError):
    """Raised when Google OAuth/ADC credentials expire or are rejected (401/403)."""


class ColabApiError(RuntimeError):
    """Raised when a Colab HTTP request fails with a non-auth error."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class CredentialsUnreachableError(ColabApiError):
    """The credentials could not be checked: Google's token endpoint was not reached, or answered "try again"."""


class _FullCcuInfo(BaseModel):
    """Full /tun/m/ccu-info response including eligibleGpus/ineligibleGpus."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    current_balance: float = Field(..., alias="currentBalance")
    consumption_rate_hourly: float = Field(..., alias="consumptionRateHourly")
    assignments_count: int = Field(0, alias="assignmentsCount")
    eligible_gpus: list[str] = Field(default_factory=list, alias="eligibleGpus")
    ineligible_gpus: list[str] = Field(default_factory=list, alias="ineligibleGpus")


@dataclass(frozen=True)
class CcuSnapshot:
    balance: float
    rate_hourly: float
    assignments_count: int
    eligible_gpus: tuple[str, ...]
    ineligible_gpus: tuple[str, ...]


@dataclass(frozen=True)
class ServerAssignment:
    endpoint: str
    accelerator: str
    variant: str
    machine_shape: str
    token: str
    url: str
    token_expires_at: datetime | None = None


_REQUIRED_ATTRS: tuple[tuple[Any, str, str], ...] = (
    (cc_client, "Client", "colab_cli.client.Client"),
    (cc_client.Client, "_issue_request", "colab_cli.client.Client._issue_request"),
    (cc_client.Client, "list_assignments", "colab_cli.client.Client.list_assignments"),
    (cc_client.Client, "unassign", "colab_cli.client.Client.unassign"),
    (cc_client, "Prod", "colab_cli.client.Prod"),
    (cc_client, "TUN_ENDPOINT", "colab_cli.client.TUN_ENDPOINT"),
    (cc_client, "ColabRequestError", "colab_cli.client.ColabRequestError"),
    (cc_state, "StateStore", "colab_cli.state.StateStore"),
    (cc_state, "SessionState", "colab_cli.state.SessionState"),
    (cc_auth, "PUBLIC_SCOPES", "colab_cli.auth.PUBLIC_SCOPES"),
    (cc_auth, "REMOTE_REDIRECT_URI", "colab_cli.auth.REMOTE_REDIRECT_URI"),
    (cc_auth, "KEYRING_SERVICE_NAME", "colab_cli.auth.KEYRING_SERVICE_NAME"),
    (cc_auth, "KEYRING_USERNAME", "colab_cli.auth.KEYRING_USERNAME"),
)


def self_check() -> None:
    """Verify all relied-upon colab_cli attributes exist; fail loudly on version drift."""
    missing = [label for obj, attr, label in _REQUIRED_ATTRS if not hasattr(obj, attr)]
    if missing:
        raise ColabLibIncompatibleError(
            f"installed colab_cli is missing required symbols: {', '.join(missing)}"
        )


def load_oauth_client_config() -> dict[str, Any]:
    resource = resources.files("colab_cli").joinpath("oauth_config.json")
    return json.loads(resource.read_text(encoding="utf-8"))


def oauth_scopes() -> list[str]:
    return list(cc_auth.PUBLIC_SCOPES)


def remote_redirect_uri() -> str:
    return str(cc_auth.REMOTE_REDIRECT_URI)


def export_keyring_token() -> dict[str, Any] | None:
    """Read existing colab-cli OAuth token JSON from OS keyring (used once for migration)."""
    try:
        raw = keyring.get_password(cc_auth.KEYRING_SERVICE_NAME, cc_auth.KEYRING_USERNAME)
    except Exception:  # noqa: BLE001
        return None
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None
    parsed["type"] = "authorized_user"
    return parsed


def _refusal(exc: RefreshError) -> Exception:
    """A refresh google-auth reports as failed: refused for good (invalid_grant and the like) means the
    credentials are invalid; one it marks retryable (5xx, 429, temporarily_unavailable) is not evidence."""
    if exc.retryable:
        return CredentialsUnreachableError(f"暂时无法刷新 Google 凭据：{exc}")
    return AuthExpiredError(f"刷新 Google 凭据失败：{exc}")


def _load_credentials(cred_path: Path, *, refresh: bool) -> Credentials:
    """The one place that decides whether an account's stored credentials are invalid (AuthExpiredError):
    missing or unreadable, without a refresh token, or refused by Google. Not reaching Google
    (TransportError, or a refusal google-auth marks retryable) is CredentialsUnreachableError instead.
    `refresh` asks Google for a new access token even when the stored one still looks valid."""
    if not cred_path.is_file():
        raise AuthExpiredError(f"账号凭据文件不存在：{cred_path}")
    try:
        creds = Credentials.from_authorized_user_file(str(cred_path), list(cc_auth.PUBLIC_SCOPES))
    except Exception as exc:  # noqa: BLE001 - any reason the stored file cannot be used means log in again
        raise AuthExpiredError(f"读取账号凭据失败：{exc}") from exc
    if creds.valid and not refresh:
        return creds
    if not creds.refresh_token:
        raise AuthExpiredError("凭据已失效且无 refresh_token")
    try:
        creds.refresh(Request())
    except RefreshError as exc:
        raise _refusal(exc) from exc
    except TransportError as exc:
        raise CredentialsUnreachableError(f"刷新 Google 凭据时网络出错：{exc}") from exc
    return creds


def check_credentials(cred_path: Path) -> None:
    """Ask Google for a new access token now: the evidence before an account is marked as needing to log in
    again. AuthExpiredError when the credentials are invalid, CredentialsUnreachableError when Google could
    not be reached; returns when they work."""
    _load_credentials(cred_path, refresh=True)


def _build_client(cred_path: Path) -> Any:
    session = AuthorizedSession(_load_credentials(cred_path, refresh=False))
    return cc_client.Client(cc_client.Prod(), session)


def _translate_request_error(exc: Exception) -> Exception:
    if isinstance(exc, RefreshError):  # the session refreshed its token in the middle of the request
        return _refusal(exc)
    if isinstance(exc, cc_client.ColabRequestError):
        resp = getattr(exc, "response", None)
        status = getattr(resp, "status_code", None)
        if status in (401, 403):
            return AuthExpiredError(f"Colab 拒绝凭据（HTTP {status}）：{exc}")
        return ColabApiError(str(exc), status_code=status)
    return ColabApiError(str(exc))


def ccu_info(cred_path: Path, *, client: Any = None) -> CcuSnapshot:
    """Fetch full account CCU balance, burn rate, and eligible/ineligible GPU lists."""
    cli = client or _build_client(cred_path)
    url = urljoin(cli.colab_domain, f"{cc_client.TUN_ENDPOINT}/ccu-info")
    try:
        info = cli._issue_request(url, schema=_FullCcuInfo)
    except Exception as exc:  # noqa: BLE001
        raise _translate_request_error(exc) from exc
    return CcuSnapshot(
        balance=float(info.current_balance),
        rate_hourly=float(info.consumption_rate_hourly),
        assignments_count=int(info.assignments_count),
        eligible_gpus=tuple(str(g) for g in info.eligible_gpus),
        ineligible_gpus=tuple(str(g) for g in info.ineligible_gpus),
    )


def list_assignments(cred_path: Path, *, client: Any = None) -> list[ServerAssignment]:
    """Fetch current server-side active Colab assignments for an account."""
    cli = client or _build_client(cred_path)
    try:
        raw_list = cli.list_assignments()
    except Exception as exc:  # noqa: BLE001
        raise _translate_request_error(exc) from exc
    result: list[ServerAssignment] = []
    for item in raw_list:
        proxy = item.runtime_proxy_info
        acc = item.accelerator.value if hasattr(item.accelerator, "value") else str(item.accelerator)
        var = item.variant.name if hasattr(item.variant, "name") else str(item.variant)
        shape = item.machine_shape.name if hasattr(item.machine_shape, "name") else str(item.machine_shape)
        exp = proxy.expires_at() if hasattr(proxy, "expires_at") else None
        result.append(
            ServerAssignment(
                endpoint=str(item.endpoint),
                accelerator=acc,
                variant=var,
                machine_shape=shape,
                token=str(proxy.token),
                url=str(proxy.url),
                token_expires_at=exp,
            )
        )
    return result


def unassign(cred_path: Path, endpoint: str, *, client: Any = None) -> None:
    """Release a Colab assignment by endpoint via Colab tunnel API."""
    cli = client or _build_client(cred_path)
    try:
        cli.unassign(endpoint)
    except Exception as exc:  # noqa: BLE001
        raise _translate_request_error(exc) from exc


def adopt_session(
    sessions_path: Path, session_name: str, assignment: ServerAssignment
) -> None:
    """Single write path into an account's sessions.json (used for adoption and recovery)."""
    store = cc_state.StateStore(str(sessions_path))
    state = cc_state.SessionState(
        name=session_name,
        token=assignment.token,
        url=assignment.url,
        endpoint=assignment.endpoint,
        token_expires_at=assignment.token_expires_at,
        variant=assignment.variant,
        accelerator=assignment.accelerator,
        machine_shape=assignment.machine_shape,
    )
    store.add(state)
    try:
        os.chmod(sessions_path, 0o600)
    except OSError:
        pass


def get_local_session(sessions_path: Path, session_name: str) -> ServerAssignment | None:
    """Read a session record from an account's sessions.json, or None if missing."""
    if not sessions_path.is_file():
        return None
    store = cc_state.StateStore(str(sessions_path))
    s = store.get(session_name)
    if s is None:
        return None
    return ServerAssignment(
        endpoint=s.endpoint,
        accelerator=s.accelerator,
        variant=s.variant,
        machine_shape=s.machine_shape,
        token=s.token,
        url=s.url,
        token_expires_at=s.token_expires_at,
    )


def remove_local_sessions(sessions_path: Path, *, prefix: str) -> list[str]:
    """Delete every session record whose name starts with `prefix` from an account's sessions.json; the names
    removed. A blank prefix is refused (it would remove every record)."""
    if not prefix.strip():
        raise ValueError("remove_local_sessions needs a non-blank prefix")
    if not sessions_path.is_file():
        return []
    store = cc_state.StateStore(str(sessions_path))
    names = sorted(name for name in store.list() if name.startswith(prefix))
    for name in names:
        store.remove(name)
    return names


def remove_local_session(sessions_path: Path, session_name: str) -> None:
    """Delete a session record from an account's sessions.json."""
    if not sessions_path.is_file():
        return
    store = cc_state.StateStore(str(sessions_path))
    store.remove(session_name)
