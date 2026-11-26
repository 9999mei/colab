"""局域网访问管理页: the one persisted setting that lets devices on a private network use the management page and the
native ComfyUI listeners (business layer). It is the only writer of state.json's `lan_access`; a state file without
the key reads as off.

The setting is stored and enforced under one lock (`_lock`, held around the state file write, so the store's own
lock nests inside it): switching off takes effect before the write, whatever the write does, and every other open
LAN connection is then closed; switching on takes effect only once it is saved. A setting that cannot be saved is
reported with the value now in force. The listeners read `enabled` on every connection and every request.
"""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable

from manager import local_access
from manager.contract import PageAccessView
from manager.store import JsonStore

KEY = "lan_access"

# Closes a listener's open LAN connections except the switching request's own socket (None: no exception).
Cut = Callable[[socket.socket | None], None]


class StoredSettingError(ValueError):
    """state.json holds a lan_access that is not true or false; the manager cannot start on it."""


class SettingNotSaved(Exception):
    """The setting could not be written; the message states the value now in force."""


class PageAccess:
    def __init__(self, store: JsonStore) -> None:
        self._store = store
        self._lock = threading.Lock()
        self._enabled = False  # in force; read without the lock, written only under it
        self._saved = False  # what state.json was last read or written as
        self._cuts: list[Cut] = []
        self._page_port: int | None = None
        self._page_cut: Cut | None = None

    def load(self) -> None:
        """Read the stored setting (manager start); until then it is off."""
        value = self._store.read().get(KEY, False)
        if not isinstance(value, bool):
            raise StoredSettingError(f"{self._store.path} 中的 {KEY} 必须是 true 或 false，读到 {value!r}")
        with self._lock:
            self._enabled = self._saved = value

    def enabled(self) -> bool:
        return self._enabled

    def add_cut(self, cut: Cut) -> None:
        self._cuts.append(cut)

    def serve(self, port: int | None, cut: Cut | None) -> None:
        """The page server's bound port and its closing while it serves; (None, None) once it stops."""
        with self._lock:
            self._page_port, self._page_cut = port, cut

    def set(self, on: bool, keep: socket.socket | None = None) -> None:
        """Switch; `keep` is the switching request's own socket, closed by its handler after the answer."""
        not_saved: SettingNotSaved | None = None
        with self._lock:
            if not on:
                self._enabled = False
            try:
                self._store.update(lambda doc: doc.__setitem__(KEY, on))
            except (OSError, ValueError) as exc:  # the file cannot be written, or cannot be read to rewrite it
                not_saved = SettingNotSaved(self._not_saved_message(on, exc))
            else:
                self._saved = on
                if on:
                    self._enabled = True
            cuts = [*self._cuts, *([self._page_cut] if self._page_cut is not None else [])]
        cut_error = self._run_cuts(cuts, keep) if not on else None
        if not_saved is not None:
            raise not_saved
        if cut_error is not None:
            raise cut_error

    def view(self, lan_ip: str | None) -> PageAccessView:
        """The one source of StateView.page_access, the switch's answer, and PingView.lan_url."""
        with self._lock:
            on, port = self._enabled, self._page_port
        served = on and port is not None and lan_ip is not None and local_access.is_lan(lan_ip)
        return PageAccessView(lan_enabled=on, lan_url=f"http://{lan_ip}:{port}" if served else None)

    def _not_saved_message(self, on: bool, cause: Exception) -> str:
        restart = "（仅本次运行有效，管理器重启后会恢复为开启）" if not on and self._saved else ""
        return f"设置未能保存，当前生效：{'开启' if self._enabled else '关闭'}{restart}。原因：{cause}"

    @staticmethod
    def _run_cuts(cuts: list[Cut], keep: socket.socket | None) -> OSError | None:
        """Run every closing, so one failure leaves no listener open; the first error is returned for raising."""
        first_error: OSError | None = None
        for cut in cuts:
            try:
                cut(keep)
            except OSError as exc:
                if first_error is None:
                    first_error = exc
        return first_error
