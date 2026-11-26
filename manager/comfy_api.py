"""JSON calls to one ComfyUI instance over its forwarded Unix socket (logic layer).

Node definitions, prompt submission, and the job list, as ComfyUI serves them at the pinned commit:
`GET /object_info/{class}`, `POST /prompt`, `GET /api/jobs`, `GET /api/jobs/{id}`. Requests come
from the manager itself (no browser Origin), so ComfyUI's Host/Origin check does not apply.
"""

from __future__ import annotations

import http.client
import json
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from manager.proxy import UnixHTTPConnection

DEFAULT_TIMEOUT_S = 15.0


class ComfyApiError(Exception):
    """The instance could not be reached or answered something unusable."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InstanceTimeout(ComfyApiError):
    """The instance did not answer within the call's bound (busy, not necessarily gone)."""


class PromptRejected(ComfyApiError):
    """ComfyUI refused the prompt (HTTP 400); `reasons` lists its error and every node error."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("；".join(reasons))
        self.reasons = reasons


@dataclass(frozen=True)
class SubmitResult:
    prompt_id: str
    number: int


def _request(
    sock_path: Path, method: str, path: str, body: Any = None, *, timeout: float
) -> tuple[int, Any, str]:
    conn = UnixHTTPConnection(sock_path, timeout=timeout)
    try:
        payload = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Host": "localhost"}
        if payload is not None:
            headers["Content-Type"] = "application/json"
        try:
            conn.request(method, path, body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8", errors="replace")
        except TimeoutError as exc:
            sent = "；若请求已送达，任务仍可能排队，请先看任务列表再重试" if payload is not None else ""
            raise InstanceTimeout(f"实例 {timeout:g} 秒内未应答（{method} {path}）{sent}") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise ComfyApiError(f"实例不可达（{method} {path}）：{exc}") from exc
        try:
            doc = json.loads(raw) if raw.strip() else None
        except json.JSONDecodeError:
            doc = None
        return resp.status, doc, raw
    finally:
        conn.close()


def _expect_ok(status: int, doc: Any, raw: str, what: str) -> Any:
    if status != 200 or doc is None:
        raise ComfyApiError(f"{what} 返回 HTTP {status}：{raw.strip()[:500]}")
    return doc


def object_info(sock_path: Path, class_type: str, *, timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """The instance's own definition of node `class_type` (inputs, input_order, outputs, ...)."""
    path = f"/object_info/{urllib.parse.quote(class_type, safe='')}"
    doc = _expect_ok(*_request(sock_path, "GET", path, timeout=timeout), f"GET {path}")
    info = doc.get(class_type) if isinstance(doc, dict) else None
    if not isinstance(info, dict):
        raise ComfyApiError(f"实例上没有节点 {class_type}")
    return info


def _rejection_reasons(doc: Any, raw: str) -> list[str]:
    if not isinstance(doc, dict):
        return [raw.strip()[:500] or "实例拒绝了任务"]
    reasons: list[str] = []
    err = doc.get("error")
    if isinstance(err, dict):
        message = str(err.get("message") or "").strip()
        details = str(err.get("details") or "").strip()
        reasons.append(f"{message}：{details}" if details and details != message else message or "实例拒绝了任务")
    elif err:
        reasons.append(str(err))
    node_errors = doc.get("node_errors")
    if isinstance(node_errors, dict):
        for node_id, info in node_errors.items():
            if not isinstance(info, dict):
                continue
            class_type = info.get("class_type") or "?"
            for item in info.get("errors") or []:
                if not isinstance(item, dict):
                    continue
                message = str(item.get("message") or "").strip()
                details = str(item.get("details") or "").strip()
                text = f"{message}：{details}" if details else message
                reasons.append(f"节点 {node_id}（{class_type}）：{text}")
    return reasons or ["实例拒绝了任务"]


def submit_prompt(
    sock_path: Path, graph: dict[str, Any], client_id: str, *, timeout: float = DEFAULT_TIMEOUT_S
) -> SubmitResult:
    """Queue `graph` with the caller's stream id; a refusal raises PromptRejected with every reason."""
    status, doc, raw = _request(sock_path, "POST", "/prompt", {"prompt": graph, "client_id": client_id}, timeout=timeout)
    if status == 400:
        raise PromptRejected(_rejection_reasons(doc, raw))
    doc = _expect_ok(status, doc, raw, "POST /prompt")
    prompt_id = doc.get("prompt_id") if isinstance(doc, dict) else None
    number = doc.get("number") if isinstance(doc, dict) else None
    if not isinstance(prompt_id, str) or not prompt_id or not isinstance(number, int):
        raise ComfyApiError(f"POST /prompt 未返回 prompt_id/number：{raw.strip()[:500]}")
    return SubmitResult(prompt_id=prompt_id, number=number)


def list_jobs(sock_path: Path, *, limit: int = 50, timeout: float = DEFAULT_TIMEOUT_S) -> list[dict[str, Any]]:
    """The instance's job list, newest first."""
    query = urllib.parse.urlencode({"sort_by": "created_at", "sort_order": "desc", "limit": limit})
    doc = _expect_ok(*_request(sock_path, "GET", f"/api/jobs?{query}", timeout=timeout), "GET /api/jobs")
    jobs = doc.get("jobs") if isinstance(doc, dict) else None
    if not isinstance(jobs, list):
        raise ComfyApiError("GET /api/jobs 未返回 jobs 列表")
    return [job for job in jobs if isinstance(job, dict)]
