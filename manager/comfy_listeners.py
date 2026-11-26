"""The native ComfyUI interface's listeners (business): one per image / video instance, following the
gateway's route publication (DeployManager._republish_routes calls `apply` under its lock).

  first publication where the instance is forwardable          -> open on an OS-assigned port, forward
  same machine, forwardable again (reconnect, probe recovery)   -> forward again, same port
  same machine's route present but not forwardable              -> stay open, answer 503 with the reason
  route gone (machine ended) or now another machine's           -> close
  stop (manager shutdown)                                       -> close all
  LAN access switched off (PageAccess runs this closing)        -> every listener closes its LAN connections

A listener that cannot be opened becomes that instance's 打开 ComfyUI reason; it affects nothing else.
Building the page state only reads this (`view`); it never opens or closes a listener.
"""

from __future__ import annotations

import socket
import threading
from collections.abc import Callable
from dataclasses import dataclass

from manager.comfy_listener import ComfyListener
from manager.contract import ComfyUiView, ModelKind
from manager.routes import RoutesSnapshot, RouteTarget, not_ready_reason

LISTENED_KINDS = frozenset({ModelKind.image, ModelKind.video})


@dataclass
class _Entry:
    machine_id: str
    listener: ComfyListener | None
    error: str | None = None


class ComfyUiListeners:
    def __init__(
        self,
        *,
        lan_enabled: Callable[[], bool],
        listener_factory: Callable[..., ComfyListener] = ComfyListener,
    ) -> None:
        self._lan_enabled = lan_enabled
        self._factory = listener_factory
        self._lock = threading.Lock()
        self._started = False
        self._entries: dict[tuple[ModelKind, str], _Entry] = {}

    def start(self) -> None:
        """From now on publications open listeners (the caller publishes right after)."""
        with self._lock:
            self._started = True

    def stop(self) -> None:
        with self._lock:
            self._started = False
            entries, self._entries = list(self._entries.values()), {}
        for entry in entries:
            if entry.listener is not None:
                entry.listener.close()

    def close_lan_connections(self, keep: socket.socket | None = None) -> None:
        """LAN access went off: every open listener closes the connections that arrived on a LAN address."""
        with self._lock:
            listeners = [e.listener for e in self._entries.values() if e.listener is not None]
        first_error: OSError | None = None
        for listener in listeners:  # each one, so a failure leaves no other listener's connections open
            try:
                listener.close_lan_connections(keep)
            except OSError as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def apply(self, snap: RoutesSnapshot) -> None:
        """Follow one route publication: open, switch, or close as in the module table."""
        with self._lock:
            if not self._started:
                return
            listened = {
                key: target
                for key, target in snap.targets_by_key.items()
                if key[0] in LISTENED_KINDS and target.machine_id is not None
            }
            for key in list(self._entries):
                target = listened.get(key)
                if target is None or target.machine_id != self._entries[key].machine_id:
                    self._close_locked(key)
            for key, target in listened.items():
                self._follow_locked(key, target)

    def _close_locked(self, key: tuple[ModelKind, str]) -> None:
        entry = self._entries.pop(key)
        if entry.listener is not None:
            entry.listener.close()

    def _follow_locked(self, key: tuple[ModelKind, str], target: RouteTarget) -> None:
        entry = self._entries.get(key)
        if not target.forwardable:
            if entry is not None and entry.listener is not None:
                entry.listener.set_unavailable(not_ready_reason(target))
            return
        assert target.sock_path is not None and target.machine_id is not None
        if entry is not None and entry.listener is not None:
            if entry.listener.forwarding_to != target.sock_path:
                entry.listener.set_forwarding(target.sock_path)
            return
        listener = self._factory(lan_enabled=self._lan_enabled)
        try:
            listener.open()
        except OSError as exc:
            self._entries[key] = _Entry(target.machine_id, None, f"无法打开 ComfyUI 监听端口：{exc}")
            return
        listener.set_forwarding(target.sock_path)
        self._entries[key] = _Entry(target.machine_id, listener)

    def view(self, target: RouteTarget | None, kind: ModelKind, served_name: str, machine_id: str) -> ComfyUiView:
        """{port, allowed, reason} for one instance; `reason` is non-empty whenever not allowed."""
        with self._lock:
            entry = self._entries.get((kind, served_name))
            if entry is not None and entry.machine_id != machine_id:
                entry = None
            if entry is not None and entry.listener is not None:
                port = entry.listener.port
                if entry.listener.forwarding_to is not None:
                    return ComfyUiView(port=port, allowed=True, reason=None)
                return ComfyUiView(port=port, allowed=False, reason=not_ready_reason(target))
            if entry is not None and entry.error:
                return ComfyUiView(port=None, allowed=False, reason=entry.error)
        return ComfyUiView(port=None, allowed=False, reason=not_ready_reason(target))
