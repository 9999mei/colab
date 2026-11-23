"""End-to-end streaming API self-test calling the local gateway with API key."""

from __future__ import annotations

import http.client
import json
import time
from typing import Callable

from manager.contract import LlmTestResult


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
