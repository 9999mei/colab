"""JavaScript expressions the screenshot checks evaluate in the page (shared by scripts/gate/ui_shots_*.py)."""

from __future__ import annotations

import json


def q(selector: str) -> str:
    """The first element matching `selector`."""
    return f"document.querySelector({json.dumps(selector)})"


def visible(selector: str) -> str:
    """Whether the first element matching `selector` exists and is shown."""
    return f"(() => {{ const e = {q(selector)}; return Boolean(e) && !e.hidden && e.offsetParent !== null; }})()"
