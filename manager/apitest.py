"""End-to-end streaming API self-test calling the local gateway with API key."""

from __future__ import annotations

import http.client
import json
import struct
import time
import urllib.parse
import uuid
from collections.abc import Iterator
from typing import Any, Callable

from manager.contract import ImageTestResult, LlmTestResult, VideoTestResult

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_LIGHT_SMOKE_WIDTH = 64
_LIGHT_SMOKE_HEIGHT = 48
_LIGHT_VIDEO_FRAMES = 4
_LIGHT_VIDEO_FPS = 8.0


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


def _build_light_video_smoke_graph(prefix: str) -> dict[str, Any]:
    """Zero-weight 3-node built-in ComfyUI graph (EmptyImage -> CreateVideo -> SaveVideo MP4)."""
    return {
        "1": {
            "class_type": "EmptyImage",
            "inputs": {
                "width": _LIGHT_SMOKE_WIDTH,
                "height": _LIGHT_SMOKE_HEIGHT,
                "batch_size": _LIGHT_VIDEO_FRAMES,
                "color": 3368601,
            },
        },
        "2": {
            "class_type": "CreateVideo",
            "inputs": {"images": ["1", 0], "fps": _LIGHT_VIDEO_FPS},
        },
        "3": {
            "class_type": "SaveVideo",
            "inputs": {
                "video": ["2", 0],
                "filename_prefix": prefix,
                "format": "mp4",
                "format.codec": "h264",
            },
        },
    }


def _extract_job_media_output(job: dict[str, Any]) -> dict[str, str] | None:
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
            for key in ("images", "videos", "gifs"):
                items = node_out.get(key)
                if isinstance(items, list):
                    for item in items:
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


def _iter_mp4_boxes(data: bytes, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """Iterate ISO BMFF boxes within data[start:end], supporting 32-bit, 64-bit, and size==0."""
    pos = start
    while pos < end:
        if end - pos < 8:
            raise ApiTestError(f"MP4 box 头截断（剩余 {end - pos} B）")
        raw_size, box_type = struct.unpack(">I4s", data[pos : pos + 8])
        if raw_size == 0:
            box_size = end - pos
            hdr_len = 8
        elif raw_size == 1:
            if end - pos < 16:
                raise ApiTestError(f"MP4 64 位 box {box_type!r} 头截断")
            box_size = struct.unpack(">Q", data[pos + 8 : pos + 16])[0]
            if box_size < 16:
                raise ApiTestError(f"MP4 64 位 box {box_type!r} 长度非法：{box_size}")
            hdr_len = 16
        elif raw_size < 8:
            raise ApiTestError(f"MP4 box {box_type!r} 长度非法：{raw_size}")
        else:
            box_size = raw_size
            hdr_len = 8

        box_end = pos + box_size
        if box_end > end:
            raise ApiTestError(
                f"MP4 box {box_type!r} 越界截断（需要至 {box_end}，容器末尾 {end}）"
            )
        yield box_type, pos + hdr_len, box_end
        pos = box_end


def _parse_tkhd_dimensions(payload: bytes) -> tuple[int, int]:
    """Parse ISO/IEC 14496-12 tkhd v0/v1 width, height & 90/270-degree rotation matrix."""
    if len(payload) < 4:
        raise ApiTestError("MP4 tkhd box 过短")
    version = payload[0]
    if version == 0:
        if len(payload) < 84:
            raise ApiTestError(f"MP4 tkhd v0 长度不足：{len(payload)} B")
        matrix_off, w_off, h_off = 40, 76, 80
    elif version == 1:
        if len(payload) < 96:
            raise ApiTestError(f"MP4 tkhd v1 长度不足：{len(payload)} B")
        matrix_off, w_off, h_off = 52, 88, 92
    else:
        raise ApiTestError(f"不支持的 MP4 tkhd 版本：{version}")

    width = struct.unpack(">I", payload[w_off : w_off + 4])[0] >> 16
    height = struct.unpack(">I", payload[h_off : h_off + 4])[0] >> 16
    if width == 0 or height == 0:
        return 0, 0
    a, b, _u, c, d = struct.unpack(">iiiii", payload[matrix_off : matrix_off + 20])
    if a == 0 and d == 0 and b != 0 and c != 0:
        return height, width
    return width, height


def _parse_mp4_dimensions(data: bytes) -> tuple[int, int]:
    """Validate ISO BMFF MP4 (leading ftyp box + valid box framing) and extract video dimensions."""
    if len(data) < 16:
        raise ApiTestError(f"上游返回内容不是有效 MP4（仅 {len(data)} B）")

    top_boxes = list(_iter_mp4_boxes(data, 0, len(data)))
    if not top_boxes:
        raise ApiTestError("MP4 缺少顶层 box")
    first_type, first_start, first_end = top_boxes[0]
    if first_type != b"ftyp" or (first_end - first_start) < 8:
        raise ApiTestError(
            f"MP4 首个顶层 box 必须为合法 ftyp（实际 {first_type!r}, payload={first_end - first_start} B）"
        )

    for box_type, m_start, m_end in top_boxes:
        if box_type != b"moov":
            continue
        for child_type, t_start, t_end in _iter_mp4_boxes(data, m_start, m_end):
            if child_type != b"trak":
                continue
            for trak_type, k_start, k_end in _iter_mp4_boxes(data, t_start, t_end):
                if trak_type != b"tkhd":
                    continue
                w, h = _parse_tkhd_dimensions(data[k_start:k_end])
                if w > 0 and h > 0:
                    return w, h
    raise ApiTestError("MP4 中未找到有效正宽高视频轨（moov/trak/tkhd）")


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


def _run_comfy_smoke_via_gateway(
    *,
    route_prefix: str,
    served_name: str,
    graph: dict[str, Any],
    label: str,
    gateway_port: int,
    api_key: str,
    host: str = "127.0.0.1",
    timeout: float = 30.0,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[bytes, float]:
    """Shared ComfyUI gateway self-test runner: /prompt -> /api/jobs/{id} -> /view."""
    base_prefix = f"{route_prefix.rstrip('/')}/{urllib.parse.quote(served_name, safe='')}"
    auth_headers = {"Authorization": f"Bearer {api_key}"}

    t_start = clock_fn()
    deadline = t_start + max(1.0, timeout)

    payload = json.dumps({"prompt": graph}).encode("utf-8")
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
            raise ApiTestError(f"{label}自测任务执行失败：{err}")
        if clock_fn() >= deadline:
            raise ApiTestError(f"{label}自测超时（>{timeout:g}s，job_id={prompt_id}）")
        sleep_fn(0.25)

    out_info = _extract_job_media_output(job_doc or {})
    if out_info is None:
        raise ApiTestError(f"{label}自测任务完成但未返回媒体输出")

    qs = urllib.parse.urlencode(out_info)
    v_status, media_bytes = _gateway_http_request(
        host,
        gateway_port,
        "GET",
        f"{base_prefix}/view?{qs}",
        headers=auth_headers,
        timeout=min(max(1.0, deadline - clock_fn()), 15.0),
    )
    if v_status != 200:
        detail = media_bytes[:4096].decode("utf-8", errors="replace").strip()
        raise ApiTestError(f"拉取输出文件返回 HTTP {v_status}：{detail}")

    elapsed = max(0.0, clock_fn() - t_start)
    return media_bytes, elapsed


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
    img_bytes, elapsed = _run_comfy_smoke_via_gateway(
        route_prefix="/image",
        served_name=served_name,
        graph=_build_light_image_smoke_graph(eff_prefix),
        label="生图",
        gateway_port=gateway_port,
        api_key=api_key,
        host=host,
        timeout=timeout,
        clock_fn=clock_fn,
        sleep_fn=sleep_fn,
    )
    width, height = _parse_png_dimensions(img_bytes)
    return ImageTestResult(
        kind="image",
        width=width,
        height=height,
        elapsed_s=round(elapsed, 3),
    )


def test_video_via_gateway(
    *,
    gateway_port: int,
    api_key: str,
    served_name: str,
    host: str = "127.0.0.1",
    timeout: float = 30.0,
    prefix: str | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> VideoTestResult:
    """Run lightweight 64x48 MP4 ComfyUI smoke through local /video gateway and parse MP4 tkhd."""
    eff_prefix = prefix or f"consolesmoke_{uuid.uuid4().hex[:8]}"
    mp4_bytes, elapsed = _run_comfy_smoke_via_gateway(
        route_prefix="/video",
        served_name=served_name,
        graph=_build_light_video_smoke_graph(eff_prefix),
        label="视频",
        gateway_port=gateway_port,
        api_key=api_key,
        host=host,
        timeout=timeout,
        clock_fn=clock_fn,
        sleep_fn=sleep_fn,
    )
    width, height = _parse_mp4_dimensions(mp4_bytes)
    return VideoTestResult(
        kind="video",
        width=width,
        height=height,
        bytes_size=len(mp4_bytes),
        elapsed_s=round(elapsed, 3),
    )
