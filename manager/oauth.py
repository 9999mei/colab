"""Google copy-paste OAuth2 flow manager writing 0600 per-account ADC credential files."""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from google.auth.transport.requests import AuthorizedSession
from google_auth_oauthlib.flow import InstalledAppFlow

from manager import colab_lib
from manager.contract import ApiError, ErrorCode

FLOW_TTL_S = 900.0
USERINFO_URL = "https://www.googleapis.com/oauth2/v2/userinfo"


@dataclass
class _PendingFlow:
    flow: Any
    reauth_email: str | None
    expires_at: float


def normalize_adc_credentials(payload: str | dict[str, Any]) -> dict[str, Any]:
    """Ensure credential JSON dict includes `"type": "authorized_user"` required by ADC."""
    data = json.loads(payload) if isinstance(payload, str) else dict(payload)
    if not isinstance(data, dict):
        raise ValueError("credential payload must be a JSON object")
    data["type"] = "authorized_user"
    return data


def write_credentials_atomic(path: Path, payload: str | dict[str, Any]) -> None:
    """Normalize as ADC authorized_user and write atomically with owner-only 0600 permissions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    normalized = normalize_adc_credentials(payload)
    text = json.dumps(normalized, indent=2) + "\n"
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _default_flow_factory() -> Any:
    client_cfg = colab_lib.load_oauth_client_config()
    flow = InstalledAppFlow.from_client_config(client_cfg, colab_lib.oauth_scopes())
    flow.redirect_uri = colab_lib.remote_redirect_uri()
    return flow


def _default_fetch_email(creds: Any) -> str:
    session = AuthorizedSession(creds)
    resp = session.get(USERINFO_URL, timeout=15)
    if not resp.ok:
        raise RuntimeError(f"userinfo failed: HTTP {resp.status_code}")
    data = resp.json()
    email = data.get("email")
    if not isinstance(email, str) or "@" not in email:
        raise RuntimeError("userinfo response missing valid email")
    return email.strip().lower()


class OAuthManager:
    """In-memory OAuth2 copy-paste flow tracker with expiry and reauth-email verification."""

    def __init__(
        self,
        *,
        flow_factory: Callable[[], Any] = _default_flow_factory,
        fetch_email: Callable[[Any], str] = _default_fetch_email,
        clock_fn: Callable[[], float] = time.monotonic,
        ttl_s: float = FLOW_TTL_S,
    ) -> None:
        self._flow_factory = flow_factory
        self._fetch_email = fetch_email
        self._clock = clock_fn
        self._ttl_s = float(ttl_s)
        self._lock = threading.Lock()
        self._flows: dict[str, _PendingFlow] = {}

    def _purge_expired_locked(self, now: float) -> None:
        expired = [fid for fid, item in self._flows.items() if item.expires_at <= now]
        for fid in expired:
            del self._flows[fid]

    def start_flow(self, *, reauth_email: str | None = None) -> tuple[str, str]:
        flow = self._flow_factory()
        url, _ = flow.authorization_url(prompt="consent", token_usage="remote")
        flow_id = secrets.token_urlsafe(18)
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            self._flows[flow_id] = _PendingFlow(
                flow=flow,
                reauth_email=reauth_email.strip().lower() if reauth_email else None,
                expires_at=now + self._ttl_s,
            )
        return flow_id, str(url)

    def finish_flow(
        self,
        flow_id: str,
        code: str,
        *,
        cred_path_for: Callable[[str], Path],
    ) -> str:
        clean_code = code.strip()
        if not clean_code:
            raise ApiError(ErrorCode.invalid_code, "授权码不能为空")

        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            pending = self._flows.get(flow_id)
        if pending is None:
            raise ApiError(ErrorCode.auth_flow_expired, "授权流程已过期或不存在，请重新生成授权网址")

        try:
            pending.flow.fetch_token(code=clean_code)
            creds = pending.flow.credentials
        except Exception as exc:  # noqa: BLE001
            raise ApiError(ErrorCode.invalid_code, f"授权码无效或兑换失败：{exc}") from exc

        try:
            email = self._fetch_email(creds).strip().lower()
        except Exception as exc:  # noqa: BLE001
            raise ApiError(ErrorCode.upstream, f"获取账号邮箱失败：{exc}") from exc

        if pending.reauth_email and email != pending.reauth_email:
            raise ApiError(
                ErrorCode.reauth_email_mismatch,
                f"授权账号为 {email}，与重新授权的目标账号 {pending.reauth_email} 不一致",
            )

        write_credentials_atomic(cred_path_for(email), creds.to_json())
        with self._lock:
            self._flows.pop(flow_id, None)
        return email
