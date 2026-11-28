"""更换模型 endpoints of the screenshot tool's fixture server.

Answers from the switch fixtures in tests/fixtures/switch (written by scripts/gate/api_fixtures.py from the real backend
code; each holds the manager's status and body, a check's also the "models" it was asked for) and from the current
state fixture, with the manager's rules (manager/switch.py, manager/server.py):

  POST /api/machines/{id}/switch/check  403 when the route requires Origin and the request has none; 400 for a body
                                        the contract (MachineSwitchRequest) refuses; 409 not_running with the machine's
                                        MachineView.switch.reason when it may not switch; else the check fixture
                                        (switch_fit_*) whose models are the request's (in any order) (500 when none, or when the state has no such machine:
                                        the sweep asked for something the fixtures do not cover)
  POST /api/machines/{id}/switch        the same answers up to the fit; for a refused fit error_switch_refused (409
                                        deploy_refused, the fit as details); else DeployResponse {machine_ids: [id],
                                        preset_id: null}, and the page moves to SWITCHED_STATE (the record a switch makes)

Each switch submitted is recorded for the checks (submits()).
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from manager import server as manager_server
from manager.contract import ApiError, MachineSwitchRequest

PATH = re.compile(r"^/api/machines/(?P<id>[^/]+)/switch(?P<check>/check)?$")
SWITCHED_STATE = "switching"
CHECK_PREFIX = "switch_fit_"  # the check answers; error_switch_refused also names its models (the submit's refusal)
# The one request rule's refusal for a page request without Origin (as scripts/gate/fixture_api.py states it).
ORIGIN_MISSING = "禁止访问：缺少 Origin：此请求只接受来自页面的请求"


def _error(status: int, code: str, message: str, details: Any = None) -> tuple[int, Any]:
    return status, {"error": {"code": code, "message": message, "details": details}}


class SwitchAnswers:
    def __init__(
        self, project_root: Path, state: Callable[[], dict[str, Any]], select_state: Callable[[str], None]
    ) -> None:
        self._fixtures = {p.stem: json.loads(p.read_text(encoding="utf-8"))
                          for p in sorted((project_root / "tests" / "fixtures" / "switch").glob("*.json"))}
        self._state = state
        self._select_state = select_state
        self._lock = threading.Lock()
        self._submits: list[dict[str, Any]] = []  # {"machine", "body"} of every switch submitted, in order

    @staticmethod
    def handles(path: str) -> bool:
        return PATH.match(path) is not None

    def fixture(self, stem: str) -> dict[str, Any]:
        """A loaded switch fixture ({"status", "body"}, a check's also "models"), for the checks' expected values."""
        return self._fixtures[stem]

    def submits(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(s) for s in self._submits]

    def answer(self, path: str, headers: Any, body: dict[str, Any]) -> tuple[int, Any]:
        """(status, body) of one switch request."""
        match = PATH.match(path)
        assert match is not None, path
        # the manager's order: the request rule (Origin), the body, then the machine
        spec, _ = manager_server._match_route("POST", path)
        if spec is not None and spec.origin_required and not (headers.get("Origin") or "").strip():
            return _error(403, "forbidden_origin", ORIGIN_MISSING)
        try:
            request = manager_server._parse_model(MachineSwitchRequest, body)
        except ApiError as exc:
            return exc.status, exc.to_response().model_dump(mode="json")
        machine_id = unquote(match["id"])
        machine = next((m for m in self._state()["machines"] if m["id"] == machine_id), None)
        if machine is None:
            return _error(500, "internal", f"fixture: the state has no machine {machine_id}")
        if not machine["switch"]["allowed"]:
            return _error(409, "not_running", machine["switch"]["reason"])
        chosen = sorted(request.models)  # the manager orders the models itself (placement.order_entries)
        fit = next((f for stem, f in self._fixtures.items() if stem.startswith(CHECK_PREFIX) and sorted(f["models"]) == chosen), None)
        if fit is None:
            return _error(500, "internal", f"fixture: no switch check fixture for {request.models}")
        if match["check"] is not None:
            return fit["status"], fit["body"]
        if not fit["body"]["ok"]:
            return self._fixture("error_switch_refused")
        with self._lock:
            self._submits.append({"machine": machine_id, "body": body})
        self._select_state(SWITCHED_STATE)
        return 200, {"machine_ids": [machine_id], "preset_id": None}

    def _fixture(self, stem: str) -> tuple[int, Any]:
        fixture = self._fixtures[stem]
        return fixture["status"], fixture["body"]
