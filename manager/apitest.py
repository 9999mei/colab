"""End-to-end streaming API self-test calling the local gateway with API key."""

from __future__ import annotations

import http.client
import json
import struct
import time
import urllib.parse
import uuid
from typing import Any, Callable

from manager.contract import ImageTestResult, LlmTestResult

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_LIGHT_SMOKE_WIDTH = 64
_LIGHT_SMOKE_HEIGHT = 48


class ApiTestError(RuntimeError):
    """Raised when the gateway self-test fails or returns an invalid/empty response."""


def test_llm_via_gateway(
    *,
    gateway_port: int,
    api_key: str,
    served_name: str,
    host: str = "127.0.0.1",
    timeout: float = 120.0,
    clock_fn: Callable[[], float] = time.monotonic,
) -> LlmTestResult:
    """Send one streaming /v1/chat/completions request through the local gateway with API key."""
    payload = json.dumps(
        {
            "model": served_name,
            "stream": True,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "只回复四个字：接口正常"}],
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "Accept": "text/event-stream",
    }

    t_start = clock_fn()
    t_first: float | None = None
    parts: list[str] = []
    chunk_tokens = 0
    reported_tokens: int | None = None

    conn = http.client.HTTPConnection(host, gateway_port, timeout=timeout)
    try:
        try:
            conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException) as exc:
            raise ApiTestError(f"网关请求失败：{exc}") from exc

        if resp.status != 200:
            try:
                body_text = resp.read(4096).decode("utf-8", errors="replace").strip()
            except (OSError, http.client.HTTPException) as exc:
                raise ApiTestError(f"上游返回 HTTP {resp.status} 且读取响应失败：{exc}") from exc
            raise ApiTestError(f"上游返回 HTTP {resp.status}：{body_text}")

        buf = b""
        while True:
            try:
                piece = resp.read1(8192)
            except (OSError, http.client.HTTPException) as exc:
                raise ApiTestError(f"流式读取中断：{exc}") from exc
            if not piece:
                break
            buf += piece
            while b"\n" in buf:
                raw_line, buf = buf.split(b"\n", 1)
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data: "):
                    continue
                data_str = line[6:]
                if data_str == "[DONE]":
                    continue
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                usage = event.get("usage")
                if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                    reported_tokens = usage["completion_tokens"]
                choices = event.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    text = delta.get("content") or ""
                    if text:
                        if t_first is None:
                            t_first = clock_fn()
                        parts.append(text)
                        chunk_tokens += 1
    finally:
        conn.close()

    t_end = clock_fn()
    reply = "".join(parts).strip()
    if not reply:
        raise ApiTestError("接口未返回任何回复内容")

    ttft = max(0.0, (t_first if t_first is not None else t_end) - t_start)
    gen_elapsed = max(t_end - (t_first if t_first is not None else t_start), 1e-6)
    tokens = reported_tokens if reported_tokens is not None else max(chunk_tokens, 1)
    tok_per_s = tokens / gen_elapsed
    return LlmTestResult(
        kind="llm",
        reply=reply,
        ttft_s=round(ttft, 3),
        tok_per_s=round(tok_per_s, 1),
    )


def _build_light_image_smoke_graph(prefix: str) -> dict[str, Any]:
    """Zero-weight 3-node built-in ComfyUI graph (EmptyImage -> ImageInvert -> SaveImage)."""
    return {
        "1": {
            "class_type": "EmptyImage",
            "inputs": {
                "width": _LIGHT_SMOKE_WIDTH,
                "height": _LIGHT_SMOKE_HEIGHT,
                "batch_size": 1,
                "color": 3368601,
            },
        },
        "2": {"class_type": "ImageInvert", "inputs": {"image": ["1", 0]}},
        "3": {
            "class_type": "SaveImage",
            "inputs": {"images": ["2", 0], "filename_prefix": prefix},
        },
    }


def _extract_job_image_output(job: dict[str, Any]) -> dict[str, str] | None:
    preview = job.get("preview_output")
    if isinstance(preview, dict) and isinstance(preview.get("filename"), str):
        return {
            "filename": str(preview["filename"]),
            "subfolder": str(preview.get("subfolder") or ""),
            "type": str(preview.get("type") or "output"),
        }
    outputs = job.get("outputs")
    if isinstance(outputs, dict):
        for node_out in outputs.values():
            if not isinstance(node_out, dict):
                continue
            images = node_out.get("images")
            if isinstance(images, list):
                for item in images:
                    if isinstance(item, dict) and isinstance(item.get("filename"), str):
                        return {
                            "filename": str(item["filename"]),
                            "subfolder": str(item.get("subfolder") or ""),
                            "type": str(item.get("type") or "output"),
                        }
    return None


def _parse_png_dimensions(data: bytes) -> tuple[int, int]:
    if len(data) < 24 or not data.startswith(_PNG_MAGIC) or data[12:16] != b"IHDR":
        raise ApiTestError(f"上游返回内容不是有效 PNG（{len(data)} B）")
    width, height = struct.unpack(">II", data[16:24])
    if width <= 0 or height <= 0:
        raise ApiTestError(f"PNG 尺寸无效：{width}x{height}")
    return width, height


def _gateway_http_request(
    host: str,
    gateway_port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str],
    body: bytes | None = None,
    timeout: float = 15.0,
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection(host, gateway_port, timeout=timeout)
    try:
        try:
            conn.request(method, path, body=body, headers=headers)
            resp = conn.getresponse()
            data = resp.read()
            return resp.status, data
        except (OSError, http.client.HTTPException) as exc:
            raise ApiTestError(f"网关请求失败（{method} {path}）：{exc}") from exc
    finally:
        conn.close()


def test_image_via_gateway(
    *,
    gateway_port: int,
    api_key: str,
    served_name: str,
    host: str = "127.0.0.1",
    timeout: float = 30.0,
    prefix: str | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ImageTestResult:
    """Run lightweight 64x48 ComfyUI smoke through local gateway with API key and parse PNG IHDR."""
    eff_prefix = prefix or f"consolesmoke_{uuid.uuid4().hex[:8]}"
    base_prefix = f"/image/{urllib.parse.quote(served_name, safe='')}"
    auth_headers = {"Authorization": f"Bearer {api_key}"}

    t_start = clock_fn()
    deadline = t_start + max(1.0, timeout)

    payload = json.dumps({"prompt": _build_light_image_smoke_graph(eff_prefix)}).encode("utf-8")
    status, body = _gateway_http_request(
        host,
        gateway_port,
        "POST",
        f"{base_prefix}/prompt",
        headers={**auth_headers, "Content-Type": "application/json"},
        body=payload,
        timeout=min(timeout, 15.0),
    )
    if status != 200:
        detail = body[:4096].decode("utf-8", errors="replace").strip()
        raise ApiTestError(f"上游 /prompt 返回 HTTP {status}：{detail}")
    try:
        prompt_doc = json.loads(body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise ApiTestError(f"上游 /prompt 返回非 JSON：{exc}") from exc
    prompt_id = prompt_doc.get("prompt_id") if isinstance(prompt_doc, dict) else None
    if not isinstance(prompt_id, str) or not prompt_id:
        raise ApiTestError(f"上游 /prompt 缺少 prompt_id：{prompt_doc!r}")

    job_doc: dict[str, Any] | None = None
    while True:
        remaining = max(1.0, deadline - clock_fn())
        j_status, j_body = _gateway_http_request(
            host,
            gateway_port,
            "GET",
            f"{base_prefix}/api/jobs/{urllib.parse.quote(prompt_id, safe='')}",
            headers=auth_headers,
            timeout=min(remaining, 10.0),
        )
        if j_status != 200:
            detail = j_body[:4096].decode("utf-8", errors="replace").strip()
            raise ApiTestError(f"查询任务状态返回 HTTP {j_status}：{detail}")
        try:
            job = json.loads(j_body.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise ApiTestError(f"任务状态响应非 JSON：{exc}") from exc
        state = job.get("status") if isinstance(job, dict) else None
        if state == "completed":
            job_doc = job
            break
        if state in ("failed", "cancelled"):
            err = job.get("execution_error") or state
            raise ApiTestError(f"生图自测任务执行失败：{err}")
        if clock_fn() >= deadline:
            raise ApiTestError(f"生图自测超时（>{timeout:g}s，job_id={prompt_id}）")
        sleep_fn(0.25)

    out_info = _extract_job_image_output(job_doc or {})
    if out_info is None:
        raise ApiTestError("生图自测任务完成但未返回图像输出")

    qs = urllib.parse.urlencode(out_info)
    v_status, img_bytes = _gateway_http_request(
        host,
        gateway_port,
        "GET",
        f"{base_prefix}/view?{qs}",
        headers=auth_headers,
        timeout=min(max(1.0, deadline - clock_fn()), 15.0),
    )
    if v_status != 200:
        detail = img_bytes[:4096].decode("utf-8", errors="replace").strip()
        raise ApiTestError(f"拉取输出图返回 HTTP {v_status}：{detail}")

    width, height = _parse_png_dimensions(img_bytes)
    elapsed = max(0.0, clock_fn() - t_start)
    return ImageTestResult(
        kind="image",
        width=width,
        height=height,
        elapsed_s=round(elapsed, 3),
    )
