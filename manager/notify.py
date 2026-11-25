"""Desktop notification (best effort, never crashes callers): notify-send on Linux, osascript on macOS."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any, Callable

# Title and body arrive as `argv` items, never inside the script text: they can carry user-typed
# preset names (manager/deploy.py task-lost notice).
_OSASCRIPT_PROGRAM = (
    "on run argv",
    "display notification (item 2 of argv) with title (item 1 of argv)",
    "end run",
)


def notification_argv(
    title: str,
    body: str,
    *,
    urgency: str = "normal",
    which_fn: Callable[[str], str | None] = shutil.which,
) -> list[str] | None:
    """Command that shows a notification on this system, or None when no notifier exists."""
    notify_send = which_fn("notify-send")
    if notify_send:
        return [notify_send, "-u", urgency, title, body]
    osascript = which_fn("osascript")
    if osascript:
        script: list[str] = []
        for line in _OSASCRIPT_PROGRAM:
            script += ["-e", line]
        return [osascript, *script, title, body]
    return None


def send_notification(
    title: str,
    body: str,
    *,
    urgency: str = "normal",
    which_fn: Callable[[str], str | None] = shutil.which,
    run_fn: Callable[..., Any] = subprocess.run,
) -> bool:
    """Show a desktop notification; return False quietly when unavailable or failing."""
    argv = notification_argv(title, body, urgency=urgency, which_fn=which_fn)
    if argv is None:
        return False
    try:
        proc = run_fn(argv, capture_output=True, text=True, timeout=5, check=False)
        return getattr(proc, "returncode", 1) == 0
    except Exception:  # noqa: BLE001
        return False
