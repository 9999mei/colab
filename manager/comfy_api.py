"""JSON calls to one ComfyUI instance over its upstream (a forwarded Unix socket, or a TCP address; logic layer).

Node definitions, prompt submission, jobs and their history, the queue, and the device, as ComfyUI serves
them at the pinned commit da8bd08e (server.py): `GET /object_info/{class}`, `POST /prompt`,
`GET /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `POST /history`, `GET /queue`,
`GET /system_stats`, `POST /free`; and the bundled colab_routers package's routes that delete records with their saved
files (comfy_assets/custom_nodes/colab_routers/history.py). Requests come from the manager itself (no browser
Origin), so ComfyUI's Host/Origin check does not apply.
"""

from __future__ import annotations

import http.client
import json
import re
import urllib.parse
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from comfy_assets.custom_nodes.colab_routers.history import CLEAR_PATH, DELETE_PATH
from manager.proxy import Upstream, UpstreamHTTPConnection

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


class NodeMissing(ComfyApiError):
    """The instance has no node of the asked class (it answered, with an empty definition)."""


class JobNotFound(ComfyApiError):
    """The instance does not know the job: never queued, or already deleted from its history."""


class RouteMissing(ComfyApiError):
    """The instance has no such route: its colab_routers package predates it. aiohttp answers 405 for a POST that
    only ComfyUI's static root (`/`, GET and HEAD) matches, and 404 where nothing matches the path."""


@dataclass(frozen=True)
class SubmitResult:
    prompt_id: str
    number: int


@dataclass(frozen=True)
class QueueItem:
    """A queued or running prompt: what ComfyUI keeps of it before it finishes (a job record has no prompt yet)."""

    id: str
    prompt: dict[str, Any]
    extra_data: dict[str, Any]


@dataclass(frozen=True)
class QueueState:
    running: tuple[QueueItem, ...]
    pending: tuple[QueueItem, ...]


@dataclass(frozen=True)
class DeletedRecord:
    """What deleting one record did on the instance; files are named "<subfolder/>filename" in its output folder."""

    id: str
    record: bool  # a record of this id was there and is deleted
    deleted: tuple[str, ...]  # saved files removed
    missing: tuple[str, ...]  # saved files already gone
    refused: tuple[tuple[str, str], ...]  # (file, reason): saved files left in place


@dataclass(frozen=True)
class DeviceInfo:
    """The first device ComfyUI reports (the one it computes on)."""

    name: str  # the GPU's own name (device_name)
    vram_total: int  # bytes
    vram_free: int  # bytes ComfyUI counts as free on it (the driver's free memory and what torch holds unused)


# ComfyUI names a device as comfy/model_management.py get_torch_device_name writes it: "<device> <GPU name> :
# <allocator>" for CUDA (the allocator may be empty), "<device> <GPU name>" for XPU and NPU, "CUDA <n>: <GPU name>"
# when torch has no device object; "cpu" / "mps" alone otherwise.
_DEVICE_NAME_RE = re.compile(r"^(?:[a-z]+:\d+ |CUDA \d+: )(?P<name>.+?)(?: :(?: \S+)?)?$")


def device_name(raw: str) -> str:
    """The GPU's own name in ComfyUI's device string (`cuda:0 NVIDIA GeForce RTX 3090 : cudaMallocAsync` ->
    `NVIDIA GeForce RTX 3090`); a string of no such form (cpu, mps) is the name itself."""
    found = _DEVICE_NAME_RE.match(raw.strip())
    return found.group("name") if found else raw.strip()


def _request(
    upstream: Upstream, method: str, path: str, body: Any = None, *, timeout: float
) -> tuple[int, Any, str]:
    conn = UpstreamHTTPConnection(upstream, timeout=timeout)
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


def _expect_done(status: int, raw: str, what: str) -> None:
    """For calls ComfyUI answers with an empty 200."""
    if status != 200:
        raise ComfyApiError(f"{what} 返回 HTTP {status}：{raw.strip()[:500]}")


def object_info(upstream: Upstream, class_type: str, *, timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """The instance's own definition of node `class_type` (inputs, input_order, outputs, ...)."""
    path = f"/object_info/{urllib.parse.quote(class_type, safe='')}"
    doc = _expect_ok(*_request(upstream, "GET", path, timeout=timeout), f"GET {path}")
    info = doc.get(class_type) if isinstance(doc, dict) else None
    if not isinstance(info, dict):
        raise NodeMissing(f"实例上没有节点 {class_type}")
    return info


def combo_options(info: dict[str, Any], input_name: str) -> list[str] | None:
    """The values of a combo input in a node definition, or None when it has no such combo input.

    A combo is `[[v, ...], {...}]` in a classic node and `["COMBO", {"options": [v, ...]}]` in a node
    defined by schema; both are read.
    """
    inputs = info.get("input")
    for group in ("required", "optional"):
        spec = inputs.get(group, {}).get(input_name) if isinstance(inputs, dict) else None
        if not isinstance(spec, list) or not spec:
            continue
        if isinstance(spec[0], list):
            return [str(v) for v in spec[0]]
        opts = spec[1] if len(spec) > 1 and isinstance(spec[1], dict) else {}
        if spec[0] == "COMBO" and isinstance(opts.get("options"), list):
            return [str(v) for v in opts["options"]]
    return None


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
    upstream: Upstream,
    graph: dict[str, Any],
    client_id: str,
    *,
    extra_data: dict[str, Any] | None = None,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> SubmitResult:
    """Queue `graph` with the caller's stream id; a refusal raises PromptRejected with every reason.

    `extra_data` is kept by ComfyUI with the job and returned by its detail (`workflow.extra_data`)."""
    body: dict[str, Any] = {"prompt": graph, "client_id": client_id}
    if extra_data is not None:
        body["extra_data"] = extra_data
    status, doc, raw = _request(upstream, "POST", "/prompt", body, timeout=timeout)
    if status == 400:
        raise PromptRejected(_rejection_reasons(doc, raw))
    doc = _expect_ok(status, doc, raw, "POST /prompt")
    prompt_id = doc.get("prompt_id") if isinstance(doc, dict) else None
    number = doc.get("number") if isinstance(doc, dict) else None
    if not isinstance(prompt_id, str) or not prompt_id or not isinstance(number, int):
        raise ComfyApiError(f"POST /prompt 未返回 prompt_id/number：{raw.strip()[:500]}")
    return SubmitResult(prompt_id=prompt_id, number=number)


def list_jobs(upstream: Upstream, *, limit: int = 50, timeout: float = DEFAULT_TIMEOUT_S) -> list[dict[str, Any]]:
    """The instance's job list, newest first."""
    query = urllib.parse.urlencode({"sort_by": "created_at", "sort_order": "desc", "limit": limit})
    doc = _expect_ok(*_request(upstream, "GET", f"/api/jobs?{query}", timeout=timeout), "GET /api/jobs")
    jobs = doc.get("jobs") if isinstance(doc, dict) else None
    if not isinstance(jobs, list):
        raise ComfyApiError("GET /api/jobs 未返回 jobs 列表")
    return [job for job in jobs if isinstance(job, dict)]


def _job_path(job_id: str) -> str:
    return f"/api/jobs/{urllib.parse.quote(job_id, safe='')}"


def get_job(upstream: Upstream, job_id: str, *, timeout: float = DEFAULT_TIMEOUT_S) -> dict[str, Any]:
    """One job. A finished one carries `workflow` ({prompt, extra_data}), `outputs`, and `execution_status`;
    a queued or running one carries neither the prompt nor its extra_data (the queue has them)."""
    status, doc, raw = _request(upstream, "GET", _job_path(job_id), timeout=timeout)
    if status == 404:
        raise JobNotFound(f"实例上没有任务 {job_id}")
    doc = _expect_ok(status, doc, raw, f"GET {_job_path(job_id)}")
    if not isinstance(doc, dict):
        raise ComfyApiError(f"GET {_job_path(job_id)} 未返回任务对象")
    return doc


def cancel_job(upstream: Upstream, job_id: str, *, timeout: float = DEFAULT_TIMEOUT_S) -> bool:
    """Interrupt a running job or dequeue a pending one; False when there was nothing to cancel."""
    path = f"{_job_path(job_id)}/cancel"
    doc = _expect_ok(*_request(upstream, "POST", path, timeout=timeout), f"POST {path}")
    cancelled = doc.get("cancelled") if isinstance(doc, dict) else None
    if not isinstance(cancelled, bool):
        raise ComfyApiError(f"POST {path} 未返回 cancelled：{json.dumps(doc, ensure_ascii=False)[:200]}")
    return cancelled


def delete_history(upstream: Upstream, ids: Sequence[str], *, timeout: float = DEFAULT_TIMEOUT_S) -> None:
    """Drop these jobs from the history (their output files stay); the queue is not touched."""
    status, _doc, raw = _request(upstream, "POST", "/history", {"delete": list(ids)}, timeout=timeout)
    _expect_done(status, raw, "POST /history")


def clear_history(upstream: Upstream, *, timeout: float = DEFAULT_TIMEOUT_S) -> None:
    """Drop the whole history (output files stay); queued and running jobs are not touched."""
    status, _doc, raw = _request(upstream, "POST", "/history", {"clear": True}, timeout=timeout)
    _expect_done(status, raw, "POST /history")


def _names(value: Any) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError(f"expected a list of file names, got {value!r}")
    return tuple(value)


def _deleted_record(item: Any) -> DeletedRecord:
    if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not isinstance(item.get("record"), bool):
        raise ValueError(f"expected {{id, record, deleted, missing, refused}}, got {item!r}")
    refused = item.get("refused")
    if not isinstance(refused, list) or not all(isinstance(r, dict) and isinstance(r.get("file"), str) and isinstance(r.get("reason"), str) for r in refused):
        raise ValueError(f"expected refused as [{{file, reason}}], got {refused!r}")
    return DeletedRecord(
        id=item["id"], record=item["record"], deleted=_names(item.get("deleted")), missing=_names(item.get("missing")),
        refused=tuple((r["file"], r["reason"]) for r in refused),
    )


def _delete_with_outputs(upstream: Upstream, path: str, body: Any, *, timeout: float) -> list[DeletedRecord]:
    status, doc, raw = _request(upstream, "POST", path, body, timeout=timeout)
    if status in (404, 405):
        raise RouteMissing(f"实例没有 POST {path}（HTTP {status}）")
    doc = _expect_ok(status, doc, raw, f"POST {path}")
    results = doc.get("results") if isinstance(doc, dict) else None
    try:
        if not isinstance(results, list):
            raise ValueError("no results list")
        return [_deleted_record(item) for item in results]
    except ValueError as exc:
        raise ComfyApiError(f"POST {path} 的应答无法识别（{exc}）：{raw.strip()[:300]}") from exc


def delete_with_outputs(upstream: Upstream, ids: Sequence[str], *, timeout: float = DEFAULT_TIMEOUT_S) -> list[DeletedRecord]:
    """Delete these records and the files they saved, one result per id; RouteMissing when the instance cannot."""
    return _delete_with_outputs(upstream, DELETE_PATH, {"ids": list(ids)}, timeout=timeout)


def clear_with_outputs(upstream: Upstream, *, timeout: float = DEFAULT_TIMEOUT_S) -> list[DeletedRecord]:
    """Delete every record and the files they saved (queued and running jobs are not touched); RouteMissing when
    the instance cannot."""
    return _delete_with_outputs(upstream, CLEAR_PATH, {}, timeout=timeout)


def free_memory(upstream: Upstream, *, timeout: float = DEFAULT_TIMEOUT_S) -> None:
    """Ask ComfyUI to unload its models and free the memory they hold; it does so once no job runs."""
    status, _doc, raw = _request(upstream, "POST", "/free", {"unload_models": True, "free_memory": True}, timeout=timeout)
    _expect_done(status, raw, "POST /free")


def _queue_items(doc: dict[str, Any], key: str) -> tuple[QueueItem, ...]:
    items = []
    for entry in doc.get(key) or []:
        # [number, prompt_id, prompt, extra_data, outputs_to_execute] (the sensitive part is already removed)
        if not isinstance(entry, list) or len(entry) < 4 or not isinstance(entry[1], str):
            raise ComfyApiError(f"GET /queue 的 {key} 里有无法识别的项：{str(entry)[:200]}")
        prompt, extra = entry[2], entry[3]
        items.append(QueueItem(id=entry[1], prompt=prompt if isinstance(prompt, dict) else {}, extra_data=extra if isinstance(extra, dict) else {}))
    return tuple(items)


def queue(upstream: Upstream, *, timeout: float = DEFAULT_TIMEOUT_S) -> QueueState:
    """The running and the pending prompts."""
    doc = _expect_ok(*_request(upstream, "GET", "/queue", timeout=timeout), "GET /queue")
    if not isinstance(doc, dict):
        raise ComfyApiError("GET /queue 未返回队列对象")
    return QueueState(running=_queue_items(doc, "queue_running"), pending=_queue_items(doc, "queue_pending"))


def queue_counts(upstream: Upstream, *, timeout: float = DEFAULT_TIMEOUT_S) -> tuple[int, int]:
    """(running, pending) prompt counts."""
    state = queue(upstream, timeout=timeout)
    return len(state.running), len(state.pending)


def system_stats(upstream: Upstream, *, timeout: float = DEFAULT_TIMEOUT_S) -> DeviceInfo:
    """The device ComfyUI computes on (the first it lists): its name, total and free memory."""
    doc = _expect_ok(*_request(upstream, "GET", "/system_stats", timeout=timeout), "GET /system_stats")
    devices = doc.get("devices") if isinstance(doc, dict) else None
    first = devices[0] if isinstance(devices, list) and devices else None
    figures = [first.get(key) for key in ("vram_total", "vram_free")] if isinstance(first, dict) else []
    if not isinstance(first, dict) or not isinstance(first.get("name"), str) or not all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in figures
    ):
        raise ComfyApiError(f"GET /system_stats 没有可用的设备信息：{json.dumps(devices, ensure_ascii=False)[:200]}")
    total, free = figures
    return DeviceInfo(name=device_name(first["name"]), vram_total=int(total), vram_free=int(free))
