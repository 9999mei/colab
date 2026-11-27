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

from manager.catalog import load_catalog
from tests.real import PROJECT_ROOT
from tests.real import test_real_llm_gpu as llm

# The model's context length as the catalog plans it: the manager's identity check compares it with /v1/models.
MAX_MODEL_LEN = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT).models[llm.MODEL].engine_args["max_model_len"]
MODELS_ANSWER = {"object": "list", "data": [{"id": llm.SERVED, "object": "model", "owned_by": "vllm",
                                             "max_model_len": MAX_MODEL_LEN}]}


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


def anthropic_events(*blocks: tuple[str, str]) -> list[dict[str, Any]]:
    """The events of an Anthropic-shape stream (vLLM's /v1/messages with stream): message_start; each (type, text)
    block started, given its text in two deltas, and stopped; then message_delta and message_stop."""
    events: list[dict[str, Any]] = [{"type": "message_start", "message": {**message(), "stop_reason": None,
                                                                          "usage": {"input_tokens": 18, "output_tokens": 0}}}]
    for index, (kind, text) in enumerate(blocks):
        delta_type, field_name = ("text_delta", "text") if kind == "text" else ("thinking_delta", "thinking")
        events.append({"type": "content_block_start", "index": index, "content_block": {"type": kind, field_name: ""}})
        for part in (text[: len(text) // 2], text[len(text) // 2 :]):
            events.append({"type": "content_block_delta", "index": index, "delta": {"type": delta_type, field_name: part}})
        events.append({"type": "content_block_stop", "index": index})
    events.append({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 12}})
    events.append({"type": "message_stop"})
    return events


def anthropic_sse(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode()


def sse(*deltas: dict[str, Any]) -> bytes:
    """An OpenAI-shape event stream of these deltas, then the finishing chunk and [DONE]."""
    events = [{"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    events.append({"object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    return "".join(f"data: {json.dumps(e, ensure_ascii=False)}\n\n" for e in events).encode() + b"data: [DONE]\n\n"


# The run's answers, each holding what its check expects for its prompt (llm.CHAT, MESSAGE, MESSAGE_STREAM,
# STREAM, TOOL_PROMPT). Some carry thinking, as a model that thinks anyway would, so its parsing runs too.
CHAT_ANSWER = chat(llm.CHAT[1], reasoning_content="1 加 1 等于 2。")
MESSAGE_ANSWER = message({"type": "thinking", "thinking": "法国的首都是巴黎。", "signature": ""}, {"type": "text", "text": llm.MESSAGE[1]})
MESSAGE_STREAM_ANSWER = anthropic_sse(anthropic_events(("thinking", "德国的首都是柏林。"), ("text", llm.MESSAGE_STREAM[1])))
STREAM_ANSWER = sse({"role": "assistant", "content": ""}, {"reasoning_content": "要回复四个字。"},
                    *({"content": part} for part in (llm.STREAM[1][:2], llm.STREAM[1][2:])))
TOOL_ANSWER = tool_call(llm.TOOL["function"]["name"], json.dumps({"city": llm.TOOL_PROMPT[1]}, ensure_ascii=False))


class Instance(http.server.BaseHTTPRequestHandler):
    """The stand-in instance: every streamed chat request (the run's stream step and the page's self-test, which
    ask for the same four characters) gets STREAM_ANSWER, a request offering tools TOOL_ANSWER, any other chat
    CHAT_ANSWER; /v1/messages gets MESSAGE_STREAM_ANSWER when streamed, else MESSAGE_ANSWER; GET /v1/models (what
    the manager's identity check reads through a new forward) gets MODELS_ANSWER. `seen` records each request
    as "<path> <kind>"."""

    protocol_version = "HTTP/1.1"
    seen: list[str] = []

    def log_message(self, *_args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path == "/v1/models":
            self._send("models", "application/json", json.dumps(MODELS_ANSWER).encode())
        else:
            self._send("unknown", "application/json", b'{"error": "not found"}', status=404)

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
        if self.path == "/v1/messages" and body.get("stream"):
            self._send("message-stream", "text/event-stream", MESSAGE_STREAM_ANSWER)
        elif self.path == "/v1/messages":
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
