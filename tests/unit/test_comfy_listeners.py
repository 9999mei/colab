"""Business tests for manager/comfy_listeners.py: one listener per image/video instance following route
publication (each row of mapping §2.5), and a state view that never opens or closes one."""

from __future__ import annotations

import unittest
from pathlib import Path

from manager.comfy_listeners import ComfyUiListeners
from manager.contract import InstanceState, MachineAlert, MachinePhase, ModelKind, RouteState
from manager.routes import InstanceRouteInput, MachineRouteInput, RoutesSnapshot, build_routes_snapshot, not_ready_text

KEY = (ModelKind.image, "qwen-image-2.1")


class _FakeListener:
    opened: list[_FakeListener] = []
    fail_next_open = False

    def __init__(self, *, lan_enabled: object) -> None:
        self.lan_enabled = lan_enabled
        self.lan_closings: list[object] = []
        self.port: int | None = None
        self.forwarding_to: Path | None = None
        self.reason = ""
        self.closed = False

    def open(self) -> int:
        if type(self).fail_next_open:
            type(self).fail_next_open = False
            raise OSError("Address already in use")
        type(self).opened.append(self)
        self.port = 40000 + len(type(self).opened)
        return self.port

    def set_forwarding(self, sock: Path) -> None:
        self.forwarding_to = sock

    def set_unavailable(self, reason: str) -> None:
        self.forwarding_to = None
        self.reason = reason

    def close(self) -> None:
        self.closed = True

    def close_lan_connections(self, keep: object = None) -> None:
        self.lan_closings.append(keep)


def _snap(machine_id: str | None = "m1", *, phase: MachinePhase = MachinePhase.running, ready: bool = True,
          alert: MachineAlert | None = None, sock: str = "/s1.sock") -> RoutesSnapshot:
    machines = []
    if machine_id is not None:
        machines.append(
            MachineRouteInput(
                machine_id=machine_id, label="机器 1", phase=phase, alert=alert, started_at=1.0,
                instances=(
                    InstanceRouteInput(
                        entry_id="qwen-image-2.1-uc", served_name="qwen-image-2.1", kind=ModelKind.image,
                        state=InstanceState.ready, forward_ready=ready, sock_path=Path(sock),
                    ),
                    InstanceRouteInput(
                        entry_id="qwen3-8b-fp8", served_name="qwen3-8b", kind=ModelKind.llm,
                        state=InstanceState.ready, forward_ready=True, sock_path=Path("/llm.sock"),
                    ),
                ),
            )
        )
    return build_routes_snapshot(machines, None)


class TestComfyUiListeners(unittest.TestCase):
    def setUp(self) -> None:
        _FakeListener.opened = []
        _FakeListener.fail_next_open = False
        self.lan_enabled = lambda: False
        self.listeners = ComfyUiListeners(lan_enabled=self.lan_enabled, listener_factory=_FakeListener)  # type: ignore[arg-type]

    def view(self, snap: RoutesSnapshot, machine_id: str = "m1"):
        return self.listeners.view(snap.lookup(*KEY), *KEY, machine_id)

    def test_nothing_opens_before_start_and_the_view_never_opens(self) -> None:
        snap = _snap()
        self.listeners.apply(snap)
        for _ in range(3):
            view = self.view(snap)
            self.assertEqual((view.port, view.allowed), (None, False))
            self.assertTrue(view.reason)  # non-empty whenever not allowed
        self.assertEqual(_FakeListener.opened, [])

    def test_open_switch_to_503_switch_back_close_on_end(self) -> None:
        self.listeners.start()
        deploying = _snap(phase=MachinePhase.deploying, ready=False)
        self.listeners.apply(deploying)
        self.assertEqual(_FakeListener.opened, [])  # not forwardable yet: nothing to open
        self.assertEqual(self.view(deploying).reason, not_ready_text(RouteState.deploying))

        self.listeners.apply(_snap())
        (listener,) = _FakeListener.opened
        self.assertEqual(listener.forwarding_to, Path("/s1.sock"))
        view = self.view(_snap())
        self.assertEqual((view.port, view.allowed, view.reason), (listener.port, True, None))

        reconnecting = _snap(alert=MachineAlert.forward_reconnecting, ready=False)
        self.listeners.apply(reconnecting)
        self.assertIsNone(listener.forwarding_to)
        self.assertEqual(listener.reason, not_ready_text(RouteState.reconnecting))
        view = self.view(reconnecting)
        self.assertEqual((view.port, view.allowed, view.reason), (listener.port, False, listener.reason))

        self.listeners.apply(_snap(sock="/s2.sock"))  # back, on a new forward socket: same port
        self.assertEqual(_FakeListener.opened, [listener])
        self.assertEqual(listener.forwarding_to, Path("/s2.sock"))

        self.listeners.apply(_snap(phase=MachinePhase.releasing, ready=False))
        self.assertFalse(listener.closed)  # the route still exists while releasing: 503
        self.listeners.apply(_snap(machine_id=None))  # the machine ended: its route is gone
        self.assertTrue(listener.closed)

    def test_close_when_the_name_belongs_to_another_machine(self) -> None:
        self.listeners.start()
        self.listeners.apply(_snap("m1"))
        first = _FakeListener.opened[0]
        self.listeners.apply(_snap("m2", phase=MachinePhase.deploying, ready=False))
        self.assertTrue(first.closed)
        self.assertEqual(len(_FakeListener.opened), 1)
        self.assertFalse(self.view(_snap("m2"), "m1").allowed)  # m1's view no longer has a listener
        self.listeners.apply(_snap("m2"))
        self.assertEqual(len(_FakeListener.opened), 2)

    def test_bind_error_is_that_instances_reason_and_all_close_at_stop(self) -> None:
        self.listeners.start()
        _FakeListener.fail_next_open = True
        self.listeners.apply(_snap())
        view = self.view(_snap())
        self.assertEqual((view.port, view.allowed), (None, False))
        self.assertIn("Address already in use", view.reason)
        self.listeners.apply(_snap())  # opened at the next forwardable publication
        listener = _FakeListener.opened[0]
        self.assertTrue(self.view(_snap()).allowed)
        self.listeners.stop()
        self.assertTrue(listener.closed)
        self.listeners.apply(_snap())
        self.assertEqual(len(_FakeListener.opened), 1)  # stopped: publications open nothing

    def test_llm_instances_get_no_listener(self) -> None:
        self.listeners.start()
        self.listeners.apply(_snap())
        self.assertEqual(len(_FakeListener.opened), 1)  # the image instance only


    def test_switching_off_closes_lan_connections_on_every_open_listener(self) -> None:
        self.listeners.start()
        self.listeners.apply(_snap())
        (opened,) = _FakeListener.opened
        self.assertIs(opened.lan_enabled, self.lan_enabled)  # each listener reads the one setting
        caller = object()
        self.listeners.close_lan_connections(caller)  # type: ignore[arg-type]
        self.assertEqual(opened.lan_closings, [caller])
        self.listeners.apply(_snap(machine_id=None))  # route gone: listener closed and forgotten
        self.listeners.close_lan_connections()
        self.assertEqual(opened.lan_closings, [caller])

if __name__ == "__main__":
    unittest.main()
