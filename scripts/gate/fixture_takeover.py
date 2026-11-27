"""Take-over endpoints of the screenshot tool's fixture server.

Answers from tests/fixtures/takeover (written by scripts/gate/api_fixtures.py from the real backend code; each
fixture holds the manager's status and body). The screenshot checks (scripts/gate/ui_shots_takeover.py) script
each answer first, in process, through `script`:

  inspect: the stem the next inspections answer with (inspect_ok, inspect_refused, error_*); hold: the next
  inspection waits until a later call sends release (so the page's busy row can be seen); check / take: a stem
  the check / the take-over answers with instead of its own answer (an error), or None.

  POST /api/unmanaged/inspect           the scripted inspection answer (409 not_unmanaged when none is set)
  POST /api/unmanaged/takeover/check    the scripted error, else the fit fixture whose models are the request's
                                        (500 when no fixture has them: the check's choice is not covered)
  POST /api/unmanaged/takeover          the scripted error, else `taken`, and the state becomes
                                        `takeover_running` (the record the take-over creates)
  POST /api/unmanaged/release           404, as before this module (the fixture shots never release)

Stdlib only (runs inside the screenshot tool).
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

HOLD_LIMIT_S = 30.0  # a held inspection answers by itself after this, so a failed check cannot hang the server
TAKEN_STATE = "takeover_running"


class TakeoverAnswers:
    def __init__(self, project_root: Path, select_state: Callable[[str], None]) -> None:
        self._fixtures = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                          for p in sorted((project_root / "tests" / "fixtures" / "takeover").glob("*.json"))}
        self._select_state = select_state
        self._lock = threading.Lock()
        self._script: dict[str, Any] = {"inspect": None, "check": None, "take": None}
        self._held = threading.Event()
        self._held.set()

    def fixture(self, stem: str) -> dict[str, Any]:
        """A loaded take-over fixture ({"status", "body"}, a check's also "models"), for the checks' expected values."""
        return self._fixtures[stem]

    def script(self, body: dict[str, Any]) -> dict[str, Any]:
        """Set the next answers; release a held inspection."""
        with self._lock:
            for key in ("inspect", "check", "take"):
                if key in body:
                    stem = body[key]
                    if stem is not None and stem not in self._fixtures:
                        raise KeyError(f"no take-over fixture {stem!r}")
                    self._script[key] = stem
            if body.get("hold"):
                self._held.clear()
            if body.get("release"):
                self._held.set()
            return dict(self._script, held=not self._held.is_set())

    def answer(self, path: str, body: dict[str, Any]) -> tuple[int, Any]:
        """(status, body) of one take-over request."""
        if path == "/api/unmanaged/inspect":
            self._held.wait(HOLD_LIMIT_S)
            stem = self._script["inspect"]
            if stem is None:
                return 409, {"error": {"code": "not_unmanaged", "message": "fixture: no inspection scripted", "details": None}}
            return self._fixture(stem)
        if path == "/api/unmanaged/takeover/check":
            if self._script["check"] is not None:
                return self._fixture(self._script["check"])
            models = body.get("models")
            fit = next((f for f in self._fixtures.values() if f.get("models") == models), None)
            if fit is None:
                return 500, {"error": {"code": "internal", "message": f"fixture: no check fixture for {models}", "details": None}}
            return fit["status"], fit["body"]
        if path == "/api/unmanaged/takeover":
            if self._script["take"] is not None:
                return self._fixture(self._script["take"])
            self._select_state(TAKEN_STATE)
            return self._fixture("taken")
        return 404, {"error": {"code": "not_found", "message": f"未知接口：POST {path}", "details": None}}

    def _fixture(self, stem: str) -> tuple[int, Any]:
        fixture = self._fixtures[stem]
        return fixture["status"], fixture["body"]
