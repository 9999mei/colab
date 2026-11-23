"""Desktop notification wrapper via notify-send (best-effort, never crashes callers)."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Callable


def send_notification(
    notify_bin: Path | None,
    title: str,
    body: str,
    *,
    urgency: str = "normal",
    run_fn: Callable[..., Any] = subprocess.run,
) -> bool:
    """Send a desktop notification via notify-send; return False quietly on unavailability/failure."""
    if notify_bin is None or not notify_bin.is_file():
        return False
    try:
        proc = run_fn(
            [str(notify_bin), "-u", urgency, title, body],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return getattr(proc, "returncode", 1) == 0
    except Exception:  # noqa: BLE001
        return False
