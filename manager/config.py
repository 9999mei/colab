"""Frozen runtime configuration — the single module that reads HOME / XDG env vars."""

from __future__ import annotations

import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._@+-]+$")
MAX_UNIX_SOCKET_BYTES = 100


def _validate_segment(value: str, label: str) -> str:
    if not value or value in (".", "..") or "/" in value or "\\" in value or not _SAFE_SEGMENT_RE.match(value):
        raise ValueError(f"invalid {label}: {value!r}")
    return value


def _check_socket_length(path: Path, limit: int) -> Path:
    encoded = os.fsencode(str(path))
    if len(encoded) > limit:
        raise ValueError(
            f"unix socket path exceeds {limit} bytes ({len(encoded)} bytes): {path}"
        )
    return path


def _resolve_bin(name: str, fallback: str | None = None) -> Path | None:
    found = shutil.which(name)
    if found:
        return Path(found).resolve()
    if fallback:
        return Path(fallback)
    return None


@dataclass(frozen=True)
class Config:
    project_root: Path
    catalog_path: Path
    config_dir: Path
    cache_dir: Path
    colab_bin: Path
    ssh_bin: Path
    ss_bin: Path
    notify_bin: Path | None = None
    manager_port: int = 8766
    gateway_port: int = 8000
    gateway_max_body: int = 16 * 1024 * 1024
    max_unix_socket_bytes: int = MAX_UNIX_SOCKET_BYTES

    @classmethod
    def from_env(
        cls,
        *,
        project_root: Path | None = None,
        manager_port: int = 8766,
        gateway_port: int = 8000,
        gateway_max_body: int = 16 * 1024 * 1024,
    ) -> Config:
        root = (project_root or Path(__file__).resolve().parent.parent).resolve()
        home = Path(os.environ.get("HOME") or Path.home()).resolve()
        xdg_config = os.environ.get("XDG_CONFIG_HOME")
        xdg_cache = os.environ.get("XDG_CACHE_HOME")
        config_base = Path(xdg_config).resolve() if xdg_config else (home / ".config")
        cache_base = Path(xdg_cache).resolve() if xdg_cache else (home / ".cache")
        colab = _resolve_bin("colab") or (home / ".local" / "bin" / "colab")
        ssh = _resolve_bin("ssh", "/usr/bin/ssh")
        ss = _resolve_bin("ss", "/usr/sbin/ss")
        notify = _resolve_bin("notify-send")
        assert ssh is not None and ss is not None
        return cls(
            project_root=root,
            catalog_path=root / "models.json",
            config_dir=config_base / "colab-manager",
            cache_dir=cache_base / "colab-manager",
            colab_bin=colab,
            ssh_bin=ssh,
            ss_bin=ss,
            notify_bin=notify,
            manager_port=manager_port,
            gateway_port=gateway_port,
            gateway_max_body=gateway_max_body,
        )

    @property
    def accounts_dir(self) -> Path:
        return self.config_dir / "accounts"

    @property
    def state_path(self) -> Path:
        return self.config_dir / "state.json"

    @property
    def gateway_key_path(self) -> Path:
        return self.config_dir / "gateway.key"

    @property
    def pid_path(self) -> Path:
        return self.cache_dir / "manager.pid"

    @property
    def logs_dir(self) -> Path:
        return self.cache_dir / "logs"

    @property
    def ssh_dir(self) -> Path:
        return self.cache_dir / "ssh"

    @property
    def fwd_dir(self) -> Path:
        return self.cache_dir / "fwd"

    def account_cred_path(self, email: str) -> Path:
        safe = _validate_segment(email, "account email")
        return self.accounts_dir / f"{safe}.json"

    def account_sessions_path(self, email: str) -> Path:
        safe = _validate_segment(email, "account email")
        return self.accounts_dir / f"{safe}.sessions.json"

    def master_socket(self, machine_id: str) -> Path:
        safe = _validate_segment(machine_id, "machine_id")
        return _check_socket_length(self.ssh_dir / f"{safe}.sock", self.max_unix_socket_bytes)

    def forward_socket(self, machine_id: str, index: int) -> Path:
        safe = _validate_segment(machine_id, "machine_id")
        if isinstance(index, bool) or index < 0:
            raise ValueError(f"invalid forward index: {index!r}")
        return _check_socket_length(
            self.fwd_dir / f"{safe}-{index}.sock", self.max_unix_socket_bytes
        )

    def machine_log_path(self, machine_id: str) -> Path:
        safe = _validate_segment(machine_id, "machine_id")
        return self.logs_dir / f"{safe}.log"
