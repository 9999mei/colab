"""Answers in the shapes vLLM returns, for the requests of the language-model run (test_real_llm_gpu): one
definition, used by its unit test (tests/unit/test_real_llm_answers.py) and served by the zero-unit run's
stand-in instance (test_real_paid_steps_cpu), which sits on the machine's instance socket behind the real
gateway (tests/fixtures/fakes.py start_unix_http_server, as tests/unit/test_gateway.py uses it).

The stand-in answers each request kind with a fixed answer that holds what the run's own check expects for
its prompt, so the request functions, the gateway, and the answer checks run end to end; whether a model
gives such an answer, and how fast, only the real machine shows.
"""

from __future__ import annotations

import http.server
import json
from typing import Any

from tests.real import test_real_llm_gpu as llm


def chat(content: str | None, *, finish: str = "stop", **message: Any) -> dict[str, Any]:
    """An OpenAI-shape chat completion with one assistant message."""
    return {
        "object": "chat.completion",
        "model": llm.SERVED,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content, "reasoning_content": None, **message},
                     "finish_reason": finish}],
        "usage": {"prompt_tokens": 18, "completion_tokens": 2, "total_tokens": 20},
    }


def tool_call(name: str, arguments: str, *, finish: str = "tool_calls") -> dict[str, Any]:
    """A chat completion that ends in one call of `name` with these JSON `arguments`."""
    calls = [{"id": "chatcmpl-tool-1", "type": "function", "function": {"name": name, "arguments": arguments}}]
    return chat(None, finish=finish, tool_calls=calls)


def message(*blocks: dict[str, Any]) -> dict[str, Any]:
    """An Anthropic-shape message from the assistant with these content blocks."""
    return {"type": "message", "role": "assistant", "model": llm.SERVED, "content": list(blocks), "stop_reason": "end_turn",
            "usage": {"input_tokens": 18, "output_tokens": 2}}


def sse(*deltas: dict[str, Any]) -> bytes:
    """An OpenAI-shape event stream of these deltas, then the finishing chunk and [DONE]."""
    events = [{"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    events.append({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    return "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"


# The run's answers, each holding what its check expects for its prompt (llm.CHAT, MESSAGE, STREAM, TOOL_PROMPT).
CHAT_ANSWER = chat(llm.CHAT[1])
MESSAGE_ANSWER = message({"type": "thinking", "thinking": ""}, {"type": "text", "text": llm.MESSAGE[1]})
STREAM_ANSWER = sse({"role": "assistant", "content": ""}, *({"content": part} for part in (llm.STREAM[1][:2], llm.STREAM[1][2:])))
TOOL_ANSWER = tool_call(llm.TOOL["function"]["name"], json.dumps({"city": llm.TOOL_PROMPT[1]}, ensure_ascii=False))


class Instance(http.server.BaseHTTPRequestHandler):
    """The stand-in instance: every streamed request (the run's stream step and the page's self-test, which ask
    for the same four characters) gets STREAM_ANSWER, a request offering tools TOOL_ANSWER, any other chat
    CHAT_ANSWER, and /v1/messages MESSAGE_ANSWER. `seen` records each request as "<path> <kind>"."""

    protocol_version = "HTTP/1.1"
    seen: list[str] = []

    def log_message(self, *_args: Any) -> None:
        return

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/v1/messages":
            self._send("message", "application/json", json.dumps(MESSAGE_ANSWER, ensure_ascii=False).encode())
        elif self.path == "/v1/chat/completions" and body.get("stream"):
            self._send("stream", "text/event-stream", STREAM_ANSWER)
        elif self.path == "/v1/chat/completions" and body.get("tools"):
            self._send("tools", "application/json", json.dumps(TOOL_ANSWER, ensure_ascii=False).encode())
        elif self.path == "/v1/chat/completions":
            self._send("chat", "application/json", json.dumps(CHAT_ANSWER, ensure_ascii=False).encode())
        else:
            self._send("unknown", "application/json", b'{"error": "not found"}', status=404)

    def _send(self, kind: str, ctype: str, raw: bytes, status: int = 200) -> None:
        type(self).seen.append(f"{self.path} {kind}")
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)
