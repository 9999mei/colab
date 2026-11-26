"""Unit tests for manager/page_access.py: the persisted setting, its view, the closings, and a failed save."""

from __future__ import annotations

import errno
import json
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any

from manager.page_access import PageAccess, SettingNotSaved, StoredSettingError
from manager.store import JsonStore

LAN_IP = "192.168.1.20"


class _UnwritableStore(JsonStore):
    """Reads the file as usual; every write fails like a full disk. Records what was in force at the write."""

    def __init__(self, path: Path) -> None:
        super().__init__(path)
        self.in_force_at_write: list[bool] = []
        self.page_access: PageAccess | None = None

    def update(self, mutator: Callable[[dict[str, Any]], Any]) -> Any:
        assert self.page_access is not None
        self.in_force_at_write.append(self.page_access.enabled())
        raise OSError(errno.ENOSPC, "No space left on device")


class TestPageAccess(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.path = Path(self._td.name) / "state.json"

    def loaded(self, store: JsonStore | None = None) -> PageAccess:
        pa = PageAccess(store or JsonStore(self.path))
        pa.load()
        return pa

    def test_a_state_file_without_the_setting_reads_as_off(self) -> None:
        self.path.write_text(json.dumps({"presets": []}), encoding="utf-8")
        pa = PageAccess(JsonStore(self.path))
        self.assertFalse(pa.enabled())  # before load as well
        pa.load()
        self.assertFalse(pa.enabled())
        self.assertFalse(self.loaded().enabled())

    def test_the_setting_survives_a_restart(self) -> None:
        self.loaded().set(True)
        self.assertTrue(json.loads(self.path.read_text(encoding="utf-8"))["lan_access"])
        restarted = self.loaded()
        self.assertTrue(restarted.enabled())
        restarted.set(False)
        self.assertFalse(self.loaded().enabled())

    def test_a_stored_value_that_is_not_a_bool_stops_the_start(self) -> None:
        self.path.write_text(json.dumps({"lan_access": "yes"}), encoding="utf-8")
        with self.assertRaises(StoredSettingError) as ctx:
            self.loaded()
        self.assertIn("lan_access", str(ctx.exception))
        self.assertIn("'yes'", str(ctx.exception))

    def test_view(self) -> None:
        pa = self.loaded()
        self.assertEqual(pa.view(LAN_IP).model_dump(), {"lan_enabled": False, "lan_url": None})
        pa.set(True)
        self.assertIsNone(pa.view(LAN_IP).lan_url)  # the page server does not serve yet
        pa.serve(8766, lambda _keep: None)
        self.assertEqual(pa.view(LAN_IP).model_dump(), {"lan_enabled": True, "lan_url": f"http://{LAN_IP}:8766"})
        for not_served in (None, "192.0.2.20", "100.64.0.1", "8.8.8.8"):
            self.assertEqual(pa.view(not_served).model_dump(), {"lan_enabled": True, "lan_url": None}, not_served)
        pa.serve(None, None)
        self.assertIsNone(pa.view(LAN_IP).lan_url)

    def test_switching_off_runs_every_closing_once_with_the_callers_socket(self) -> None:
        pa = self.loaded()
        calls: list[tuple[str, object]] = []
        pa.add_cut(lambda keep: calls.append(("listeners", keep)))
        pa.serve(8766, lambda keep: calls.append(("page", keep)))
        caller = object()
        pa.set(True)
        self.assertEqual(calls, [])
        pa.set(False, caller)  # type: ignore[arg-type]
        self.assertEqual(sorted(calls), [("listeners", caller), ("page", caller)])

    def test_a_failing_closing_does_not_keep_the_others_from_running(self) -> None:
        pa = self.loaded()
        ran: list[str] = []

        def broken(_keep: object) -> None:
            ran.append("broken")
            raise OSError(errno.EBADF, "Bad file descriptor")

        pa.add_cut(broken)
        pa.serve(8766, lambda _keep: ran.append("page"))
        with self.assertRaises(OSError):
            pa.set(False)
        self.assertEqual(ran, ["broken", "page"])
        self.assertFalse(pa.enabled())

    def test_off_that_cannot_be_saved_still_takes_effect_and_says_so(self) -> None:
        self.loaded().set(True)
        store = _UnwritableStore(self.path)
        pa = PageAccess(store)
        store.page_access = pa
        pa.load()
        ran: list[object] = []
        pa.add_cut(ran.append)
        caller = object()
        with self.assertRaises(SettingNotSaved) as ctx:
            pa.set(False, caller)  # type: ignore[arg-type]
        self.assertEqual(store.in_force_at_write, [False])  # off before the write
        self.assertFalse(pa.enabled())
        self.assertEqual(ran, [caller])  # and the closings ran although the write failed
        message = str(ctx.exception)
        self.assertIn("设置未能保存，当前生效：关闭", message)
        self.assertIn("管理器重启后会恢复为开启", message)
        self.assertIn("No space left on device", message)
        # Still not saved and already off: the restart clause holds while the file says on.
        with self.assertRaises(SettingNotSaved) as again:
            pa.set(False)
        self.assertIn("管理器重启后会恢复为开启", str(again.exception))

    def test_on_that_cannot_be_saved_does_not_take_effect(self) -> None:
        store = _UnwritableStore(self.path)
        pa = PageAccess(store)
        store.page_access = pa
        pa.load()
        ran: list[object] = []
        pa.add_cut(ran.append)
        with self.assertRaises(SettingNotSaved) as ctx:
            pa.set(True)
        self.assertFalse(pa.enabled())
        self.assertEqual(ran, [])
        self.assertIn("设置未能保存，当前生效：关闭。原因：", str(ctx.exception))
        self.assertNotIn("重启", str(ctx.exception))

    def test_an_unreadable_state_file_is_a_setting_not_saved(self) -> None:
        pa = self.loaded()
        self.path.write_text("{not json", encoding="utf-8")
        with self.assertRaises(SettingNotSaved):
            pa.set(True)
        self.assertFalse(pa.enabled())


if __name__ == "__main__":
    unittest.main()
