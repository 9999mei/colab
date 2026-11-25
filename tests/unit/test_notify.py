"""Unit tests for manager/notify.py: notify-send on Linux, osascript on macOS, best effort."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from typing import Any

from manager.notify import notification_argv, send_notification

TITLE = 'Colab 机器任务丢失'
# A user-typed preset name with AppleScript syntax in it must never reach the script text.
BODY = '预设 "x" & (do shell script "echo pwned") 已停止'


def _which(available: set[str]):
    return lambda name: f"/usr/bin/{name}" if name in available else None


class TestNotify(unittest.TestCase):
    def test_linux_uses_notify_send_with_urgency(self) -> None:
        argv = notification_argv(TITLE, BODY, urgency="critical", which_fn=_which({"notify-send", "osascript"}))
        self.assertEqual(argv, ["/usr/bin/notify-send", "-u", "critical", TITLE, BODY])

    def test_macos_passes_title_and_body_as_arguments_not_script_text(self) -> None:
        argv = notification_argv(TITLE, BODY, which_fn=_which({"osascript"}))
        assert argv is not None
        self.assertEqual(argv[0], "/usr/bin/osascript")
        self.assertEqual(argv[-2:], [TITLE, BODY])
        script_lines = [argv[i + 1] for i, tok in enumerate(argv[:-2]) if tok == "-e"]
        self.assertEqual(
            script_lines,
            [
                "on run argv",
                "display notification (item 2 of argv) with title (item 1 of argv)",
                "end run",
            ],
        )
        self.assertFalse(any(TITLE in line or "pwned" in line for line in script_lines))

    def test_best_effort_when_missing_or_failing(self) -> None:
        self.assertIsNone(notification_argv(TITLE, BODY, which_fn=_which(set())))
        self.assertFalse(send_notification(TITLE, BODY, which_fn=_which(set())))

        calls: list[list[str]] = []

        def ok(argv: list[str], **_kw: Any) -> Any:
            calls.append(argv)
            return SimpleNamespace(returncode=0)

        self.assertTrue(send_notification(TITLE, BODY, which_fn=_which({"osascript"}), run_fn=ok))
        self.assertEqual(calls[0][-2:], [TITLE, BODY])

        def boom(*_a: Any, **_kw: Any) -> Any:
            raise OSError("no display")

        self.assertFalse(send_notification(TITLE, BODY, which_fn=_which({"notify-send"}), run_fn=boom))
        failing = lambda *_a, **_k: SimpleNamespace(returncode=1)  # noqa: E731
        self.assertFalse(send_notification(TITLE, BODY, which_fn=_which({"notify-send"}), run_fn=failing))


if __name__ == "__main__":
    unittest.main()
