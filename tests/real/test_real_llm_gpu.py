"""RT-a: qwen3-8b-fp8 on a real GPU (L4 by default) with the real weights, through the gateway (paid; the
language-model deployment; NOT run by the gate). The one paid real test of the vLLM engine.

Before a paid run, the zero-unit tests for the same paths must pass, and a Colab account must be logged
in with the colab CLI (the run takes the account from the CLI's keyring, `seed_keyring_account`):

    TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 -m unittest -v \\
        tests.real.test_real_paid_steps_cpu tests.real.test_real_image_cpu tests.real.test_real_native_ui_cpu \\
        tests.real.test_real_video_cpu
    PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 scripts/gate.py --pattern test_real_llm_answers.py

test_real_paid_steps_cpu executes this test's whole post-deployment code (after_deploy) at no cost through
the real manager, gateway, and page API: a stand-in instance on the machine's socket answering in vLLM's
shapes (llm_answers, the same answers test_real_llm_answers checks), scripted SSH answers for the VM, and a
stand-in account; the restart and the offline self-release run there too.

Run (spends compute units; hard ceiling 5, approved for this run):

    ALLOW_REAL_LLM_GPU=1 TMPDIR="$PWD/.pp/tmp/rt-tmp" PATH="$PWD/.pp/tmp/venv/bin:$PATH" \\
        python3 -m tests.real.test_real_llm_gpu

    ALLOW_REAL_LLM_GPU=1  required: without it the run refuses (exit 2) and touches nothing
    LLM_MAX_UNITS=<n>     optional: a lower ceiling (above 0, at most 5)
    LLM_GPU=<id>          optional: the GPU (default L4; one of the catalog's GPUs). The product's own catalog
                          entry fits the L4 (18 of 22 GB); a GPU with less VRAM gets a run-only figure, said at
                          the start and in the final line (paid.GpuChoice)

What it does, in order (the manager started as production starts it, its gateway on the LAN address):
  1. Refuses unless the account has no assignment; one deployment on the chosen GPU of qwen3-8b-fp8 through the
     page's API, followed until running (the time to running is logged); the manager's own allocation retry
     runs (every 180 s), and out of stock on paid.MAX_ALLOC_ATTEMPTS of its attempts stops the run at no cost.
  2. The machine's whole log (whole_log: not only the last 300 lines the page reads first) shows the agent
     launch confirmed and the agent's READY, with the time to READY.
  3. On the LAN address, the gateway refuses without a key and lists the model with it.
  4. A chat completion in the OpenAI shape, its answer checked for content; its tokens per second logged.
  5. A message in the Anthropic shape, its answer checked for content.
  6. A streamed message in the Anthropic shape (what ./qwen.sh claude sends): a well-formed event sequence
     whose text carries the answer.
  7. A streamed chat completion: several chunks, the assembled answer checked for content.
  8. A tool call (the entry enables --enable-auto-tool-choice): a well-formed call of the offered tool.
  9. The page's own model self-test (POST /api/gateway/test): a reply, first-token time, tokens per second.
     Steps 4-8 allow ANSWER_TOKENS (2048), room for a model that thinks before it answers (the entry runs
     --reasoning-parser qwen3); each reads only the answer, never the thinking, and logs whether there was
     any thinking and how many tokens it used.
 10. Manager restart (moved from the replaced test_real_gpu.py): the manager closes without stopping the
     machine and a second one starts on the same configuration; it takes the machine over as running, with
     the same deployment and gateway key, without a second upload or launch (the agent's pid in agent.lock
     unchanged), and its gateway answers again with the key on the LAN address.
 11. The machine's figures (GPU, RAM, disk) and the hourly rate.
 12. Offline idle self-release (paid.offline_self_release, moved from the image run; the same agent watchdog
     for both engines): the VM agent's idle limit set to 1 minute, the second manager closed, its SSH master
     closed, and the account must list no assignment within 210 s.
On every exit (tests/real/paid.py, PaidSession): the machine is stopped through the manager (the second one
after step 10: the session is attached to it as soon as it runs; after step 12 there is nothing left to stop),
its `colab new` must have ended, and the account is emptied and must stay empty for a settle window (300 s)
before the PROOF line. Outputs stay in .pp/tmp/real-llm-gpu/.
Steps 2-12 are after_deploy, which the zero-unit run (test_real_paid_steps_cpu) executes whole at no cost: a
stand-in instance answering in vLLM's shapes (some answers with thinking), scripted SSH answers for the VM, a
stand-in account, a machine log longer than the page's first read, and the offline second manager. Only this
run shows the model's own answers and their speed, a real deployment's launch and READY lines, the real agent
pid and takeover over SSH, the machine's real figures and rate, and the VM really releasing itself.

Every check of the replaced test_real_gpu.py, and where it is now:
  - deploy through the page's API until running: step 1 (deploy_and_wait);
  - hardware figures (GPU, VRAM, disk) and the agent's install and download timings: steps 11 and 2;
  - the gateway's 401 without a key, and /v1/models with it, on the LAN address: step 3; the 401 for a wrong
    key: tests/unit/test_gateway.py test_auth_bearer_and_x_api_key_and_missing_or_wrong_401;
  - 503 for a model not deployed and 404 for an unknown one: tests/unit/test_gateway.py;
  - the OpenAI-shape stream: step 7; the Anthropic-shape stream: step 6;
  - the page's self-test (/api/gateway/test): step 9;
  - the manager-restart adoption (same agent pid, the gateway answering again): step 10;
  - the offline idle self-release: step 12;
  - the restart after the self-release (the machine ended, its spend final, its routes gone, no new machine):
    tests/unit/test_deploy.py test_reconnect_fresh_list_missing_marks_ended_never_calls_open_master (a session
    gone from the account's list is marked ended, nothing reopened) and test_spend_balance_diff_freeze_and_
    includes_others (the spend frozen), and on the real account the PROOF line;
  - the stop while deploying (session B): the stop path every exit uses (PaidSession, through the manager);
  - the assignments gone and the route not running after the stop: the video run's _stop_through_manager and
    the PROOF line; the rate back to 0 after the stop: replaced by the PROOF line (the account empty through
    the settle window) and the final balance line;
  - R3_FAST_FAIL_503 (stop on the first out-of-stock answer): replaced by paid.MAX_ALLOC_ATTEMPTS (exit 3);
  - the G4 two-model and T4 throwaway-model setups: not kept (this run deploys one model; LLM_GPU picks
    another GPU, with a run-only figure when it has less VRAM);
  - `./qwen.sh claude -p`: not kept: it runs the user's own `claude` with the user's own HOME (only ANTHROPIC_*
    variables are set, qwen.sh cmd_claude), so it reads and writes the user's Claude configuration; step 6
    sends the same kind of request.

The one path that cannot release: an abrupt kill of the run (SIGKILL, power loss) while the machine is
allocating or being uploaded to, before its agent runs. That VM has no idle release and stays billed
until Colab reclaims it: run ./qwen.sh and release it under 账号 -> 未受管理机器, or end it in Colab's
session list. If the run ends saying "A VM MAY STILL BE ASSIGNED", do the same.

Exit codes: 0 passed; 1 a check failed (what failed first is printed); 2 refused; 3 the GPU out of stock
(on every one of the manager's attempts the run allows, paid.MAX_ALLOC_ATTEMPTS); 4 stopped at the budget
ceiling; 5 the account already had an assignment; 130 / 143 / 129 interrupted (Ctrl-C, SIGTERM, SIGHUP).
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from manager import netinfo
from manager.contract import LlmTestResult, MachinePhase, ModelKind, PresetDraft, PresetMachineDraft, RouteState
from tests.real import say, seed_keyring_account
from tests.real.paid import (
    IDLE_MINUTES,
    PaidSession,
    RunStopped,
    approved_ceiling,
    choose_gpu,
    deploy_and_wait,
    fresh_run_dir,
    http_req,
    mask_account,
    offline_self_release,
    page_headers,
    report_machine,
    run_config,
    start_manager,
    stop_manager,
)

APPROVED_UNITS = 5.0
MODEL, SERVED = "qwen3-8b-fp8", "qwen3-8b"
STEPS_MINUTES = 15  # what steps 3-12 should take (the self-release up to 3.5 min); checked before step 3
ADOPT_FORWARD_S = 120.0  # after a restart, until the instance is forwarded again (the monitor probes every 5 s)
NO_THINKING = {"chat_template_kwargs": {"enable_thinking": False}}  # vLLM's switch for the qwen3 template
# Room for a model that thinks before it answers anyway (the entry runs --reasoning-parser qwen3): each check
# reads the answer only (content, text blocks), never the thinking, and logs whether there was any.
ANSWER_TOKENS = 2048
CHAT = ("1+1 等于几？只回答一个阿拉伯数字。", "2")  # (prompt, what the answer must contain)
MESSAGE = ("法国的首都是哪座城市？只回答城市名。 /no_think", "巴黎")  # Qwen3's own switch in the text
MESSAGE_STREAM = ("德国的首都是哪座城市？只回答城市名。 /no_think", "柏林")
STREAM = ("只回复四个字：接口正常", "接口正常")
TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "查询一个城市现在的天气",
        "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "城市名"}}, "required": ["city"]},
    },
}
TOOL_PROMPT = ("北京现在天气怎么样？请调用工具查询。", "北京")


# ---------------------------------------------------------------- answer checks (unit-tested at no cost)

def check_chat(doc: dict[str, Any], expected: str) -> str:
    """An OpenAI-shape chat completion: one assistant message whose content contains `expected`."""
    message = doc["choices"][0]["message"]
    content = (message.get("content") or "").strip()
    assert message.get("role") == "assistant" and content, f"no answer: {doc}"
    assert expected in content, f"the answer {content!r} does not contain {expected!r}"
    return content


def check_message(doc: dict[str, Any], expected: str) -> tuple[str, bool]:
    """An Anthropic-shape message: an assistant message whose text blocks contain `expected`; returns the text
    and whether a thinking block came before it."""
    assert doc.get("type") == "message" and doc.get("role") == "assistant", f"not an assistant message: {doc}"
    blocks = doc.get("content") or []
    text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text").strip()
    assert text, f"no text block: {doc}"
    assert expected in text, f"the answer {text!r} does not contain {expected!r}"
    return text, any(block.get("type") == "thinking" for block in blocks)


# The delta types each Anthropic content block may carry.
BLOCK_DELTAS = {"text": {"text_delta"}, "thinking": {"thinking_delta", "signature_delta"}}


def anthropic_stream(raw: bytes) -> tuple[str, bool, int]:
    """The text of an Anthropic-shape event stream, whether it carried a thinking block, and its output tokens.
    The sequence must be well formed: message_start first and message_stop last; each content block started,
    given only deltas of its own kind, and stopped before the next one starts."""
    events = [json.loads(line[6:]) for line in raw.decode("utf-8", errors="replace").splitlines() if line.startswith("data: ")]
    kinds = [e.get("type") for e in events]
    assert kinds[:1] == ["message_start"] and kinds[-1:] == ["message_stop"], f"stream events: {kinds}"
    block: tuple[int, str] | None = None  # (index, type) of the open content block
    texts, thinking, tokens = [], False, 0
    for event in events[1:-1]:
        kind = event.get("type")
        if kind == "content_block_start":
            assert block is None, f"block {event.get('index')} started inside block {block}"
            block = (event["index"], event["content_block"]["type"])
            assert block[1] in BLOCK_DELTAS, f"unexpected content block {block[1]!r}"
            thinking = thinking or block[1] == "thinking"
        elif kind == "content_block_delta":
            assert block is not None and event["index"] == block[0], f"delta for block {event.get('index')} while {block} is open"
            delta = event["delta"]
            assert delta.get("type") in BLOCK_DELTAS[block[1]], f"a {delta.get('type')} in a {block[1]} block"
            if delta["type"] == "text_delta":
                texts.append(delta["text"])
        elif kind == "content_block_stop":
            assert block is not None and event["index"] == block[0], f"stop for block {event.get('index')} while {block} is open"
            block = None
        elif kind == "message_delta":
            tokens = int((event.get("usage") or {}).get("output_tokens", tokens))
        else:
            assert kind == "ping", f"unexpected stream event {kind!r}"
    assert block is None, f"block {block} never stopped"
    return "".join(texts).strip(), thinking, tokens


def stream_text(raw: bytes) -> tuple[str, int, bool]:
    """The answer assembled from an OpenAI-shape event stream, how many chunks carried content, and whether any
    chunk carried reasoning (vLLM's reasoning parser puts thinking there, apart from the content)."""
    parts, reasoning = [], False
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        choices = json.loads(line[6:]).get("choices") or []
        delta = (choices[0].get("delta") or {}) if choices else {}
        reasoning = reasoning or bool(delta.get("reasoning_content"))
        if delta.get("content"):
            parts.append(delta["content"])
    return "".join(parts).strip(), len(parts), reasoning


def check_tool_call(doc: dict[str, Any], name: str, argument: str, expected: str) -> dict[str, Any]:
    """A chat completion that ends in one well-formed call of `name` whose JSON arguments hold `argument`
    containing `expected`; returns the arguments."""
    choice = doc["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    assert choice.get("finish_reason") == "tool_calls" and len(calls) == 1, f"not one tool call: {doc}"
    call = calls[0]
    assert call.get("type") == "function" and call["function"].get("name") == name, f"not a call of {name}: {call}"
    args = json.loads(call["function"]["arguments"])
    assert isinstance(args, dict) and expected in str(args.get(argument, "")), f"arguments {args}, expected {argument} with {expected!r}"
    return args


# ---------------------------------------------------------------- steps

def _post(lan_ip: str, gport: int, key: str, path: str, body: dict[str, Any], auth: dict[str, str] | None = None) -> tuple[int, bytes]:
    headers = auth or {"Authorization": f"Bearer {key}"}
    return http_req(lan_ip, gport, "POST", path, headers=headers, body=body, timeout=180.0)


def _gateway_refuses_without_key(session: PaidSession, lan_ip: str, gport: int) -> None:
    st, raw = http_req(lan_ip, gport, "GET", "/v1/models")
    assert st == 401 and json.loads(raw)["error"]["code"] == "invalid_api_key", f"without a key: HTTP {st} {raw[:200]!r}"
    session.log(f"gateway: 401 without a key on {lan_ip}")


def _gateway_lists_the_model(session: PaidSession, lan_ip: str, gport: int, key: str) -> None:
    st, raw = http_req(lan_ip, gport, "GET", "/v1/models", headers={"Authorization": f"Bearer {key}"})
    assert st == 200, f"/v1/models with the key: HTTP {st} {raw[:200]!r}"
    ids = sorted(item["id"] for item in json.loads(raw)["data"])
    assert ids == [SERVED], f"/v1/models lists {ids}, expected {[SERVED]}"
    session.log(f"gateway: lists {ids} with the key on {lan_ip}")


def _chat(session: PaidSession, lan_ip: str, gport: int, key: str) -> None:
    prompt, expected = CHAT
    t0 = time.monotonic()
    st, raw = _post(lan_ip, gport, key, "/v1/chat/completions",
                    {"model": SERVED, "temperature": 0, "max_tokens": ANSWER_TOKENS, "messages": [{"role": "user", "content": prompt}], **NO_THINKING})
    elapsed = time.monotonic() - t0
    assert st == 200, f"chat completion: HTTP {st} {raw[:300]!r}"
    doc = json.loads(raw)
    answer = check_chat(doc, expected)
    tokens = int(doc["usage"]["completion_tokens"])
    thought = bool(doc["choices"][0]["message"].get("reasoning_content"))
    session.log(f"OpenAI chat: {answer!r}; thinking {'yes' if thought else 'no'}; {tokens} tokens in {elapsed:.2f}s "
                f"({tokens / elapsed:.1f} tokens/s, first token included)")


def _message(session: PaidSession, lan_ip: str, gport: int, key: str) -> None:
    prompt, expected = MESSAGE
    st, raw = _post(lan_ip, gport, key, "/v1/messages",
                    {"model": SERVED, "max_tokens": ANSWER_TOKENS, "messages": [{"role": "user", "content": prompt}]},
                    auth={"x-api-key": key, "anthropic-version": "2023-06-01"})
    assert st == 200, f"Anthropic message: HTTP {st} {raw[:300]!r}"
    doc = json.loads(raw)
    text, thought = check_message(doc, expected)
    session.log(f"Anthropic message: {text!r}; thinking {'yes' if thought else 'no'}; {(doc.get('usage') or {}).get('output_tokens')} tokens")


def _message_stream(session: PaidSession, lan_ip: str, gport: int, key: str) -> None:
    """The Anthropic-shape stream (what ./qwen.sh claude sends): a well-formed event sequence whose text arrives."""
    prompt, expected = MESSAGE_STREAM
    st, raw = _post(lan_ip, gport, key, "/v1/messages",
                    {"model": SERVED, "max_tokens": ANSWER_TOKENS, "stream": True, "messages": [{"role": "user", "content": prompt}]},
                    auth={"x-api-key": key, "anthropic-version": "2023-06-01"})
    assert st == 200, f"Anthropic stream: HTTP {st} {raw[:300]!r}"
    text, thought, tokens = anthropic_stream(raw)
    assert expected in text, f"Anthropic stream: the answer {text!r} does not contain {expected!r}"
    session.log(f"Anthropic stream: {text!r}; thinking {'yes' if thought else 'no'}; {tokens} tokens")


def _stream(session: PaidSession, lan_ip: str, gport: int, key: str) -> None:
    prompt, expected = STREAM
    st, raw = _post(lan_ip, gport, key, "/v1/chat/completions",
                    {"model": SERVED, "stream": True, "max_tokens": ANSWER_TOKENS, "messages": [{"role": "user", "content": prompt}], **NO_THINKING})
    assert st == 200, f"streamed chat: HTTP {st} {raw[:300]!r}"
    text, chunks, thought = stream_text(raw)
    assert chunks >= 2 and expected in text, f"stream: {chunks} chunks, {text!r}; expected several chunks containing {expected!r}"
    session.log(f"stream: {text!r} in {chunks} chunks; thinking {'yes' if thought else 'no'}")


def _tool_call(session: PaidSession, lan_ip: str, gport: int, key: str) -> None:
    prompt, expected = TOOL_PROMPT
    st, raw = _post(lan_ip, gport, key, "/v1/chat/completions",
                    {"model": SERVED, "temperature": 0, "max_tokens": ANSWER_TOKENS, "tools": [TOOL], "tool_choice": "auto",
                     "messages": [{"role": "user", "content": prompt}], **NO_THINKING})
    assert st == 200, f"tool call: HTTP {st} {raw[:300]!r}"
    args = check_tool_call(json.loads(raw), TOOL["function"]["name"], "city", expected)
    session.log(f"tool call: get_weather({json.dumps(args, ensure_ascii=False)})")


def _page_self_test(session: PaidSession, mport: int) -> None:
    st, raw = http_req("127.0.0.1", mport, "POST", "/api/gateway/test", headers=page_headers(mport), body={"served_name": SERVED}, timeout=180.0)
    assert st == 200, f"/api/gateway/test: HTTP {st} {raw[:300]!r}"
    res = LlmTestResult.model_validate_json(raw)
    assert "接口正常" in res.reply and res.tok_per_s > 0, res
    session.log(f"page self-test: {res.reply!r}, first token {res.ttft_s}s, {res.tok_per_s} tokens/s")


def llm_steps(session: PaidSession, mport: int, gport: int, key: str, lan_ip: str) -> None:
    """Every check of the deployed model after the deployment, in order (steps 3-9)."""
    _gateway_refuses_without_key(session, lan_ip, gport)
    _gateway_lists_the_model(session, lan_ip, gport, key)
    _chat(session, lan_ip, gport, key)
    _message(session, lan_ip, gport, key)
    _message_stream(session, lan_ip, gport, key)
    _stream(session, lan_ip, gport, key)
    _tool_call(session, lan_ip, gport, key)
    _page_self_test(session, mport)


BOOTSTRAP_MARKS = ("已上传代理包", "次启动远端 agent")  # the machine log's lines for an upload and a launch


@dataclass(frozen=True)
class Handover:
    """What the first manager had, to compare with what the second one takes over."""

    deployment_id: str
    key: str
    bootstraps: int  # upload and launch lines in the machine's log
    holder: str  # the agent's pid in agent.lock


def agent_lock_holder(app: Any, mid: str) -> str:
    """The pid in the VM agent's agent.lock (read over SSH: a real machine only)."""
    target = app.deploy.ssh_target_for(app.deploy.get_record(mid))
    return app.ssh.run(target, "cat /content/colab-agent/agent.lock", timeout=15.0).strip()


def whole_log(app: Any, mid: str) -> list[Any]:
    """Every line of the machine's log from its first. app.machine_log copies the VM's agent log in, as the
    page's read does, but from the start it returns only the last DEFAULT_INITIAL_LINES (300) lines
    (manager/logbook.py read); the logbook's own tail of as many lines as were ever written gives them all."""
    newest = app.machine_log(mid, after=0).next  # the seq of the last line written
    return app.deploy.logbook(mid).tail(newest)


def _bootstraps(app: Any, mid: str) -> int:
    return sum(1 for ln in whole_log(app, mid) if any(mark in ln.text for mark in BOOTSTRAP_MARKS))


def restart_manager(
    session: PaidSession, cfg: Any, app: Any, srv: Any, mid: str, *, holder: Callable[[Any, str], str], start: Callable[[Any], tuple[Any, Any]]
) -> tuple[Any, Any, Handover]:
    """Closes the manager without stopping the machine and starts a second one on the same configuration with
    `start`, the way this run started the first (moved from the replaced test_real_gpu.py). The paid session is
    attached to the second manager as soon as it runs, so any exit stops the machine through the manager that
    now owns it; the session's own budget watch and release proof ask the account, so the restart does not
    touch them."""
    seen = Handover(app.deploy.get_record(mid).deployment_id, app.key_store.current_key(), _bootstraps(app, mid), holder(app, mid))
    stop_manager(app, srv)  # only the manager closes; the machine keeps running
    app2, srv2 = start(cfg)
    session.attach(app2)
    return app2, srv2, seen


def check_adoption(session: PaidSession, app: Any, mid: str, seen: Handover, lan_ip: str, *, holder: Callable[[Any, str], str]) -> None:
    """The second manager took the machine over as running with the same deployment and the same gateway key,
    without uploading or launching the agent again (no new upload or launch line, the same agent pid), and its
    gateway answers again with the key on the LAN address once the instance is forwarded again (a slow
    identity check is retried at the next probe)."""
    rec = app.deploy.get_record(mid)
    assert (rec.phase, rec.deployment_id) == (MachinePhase.running, seen.deployment_id), f"after the restart: {rec.phase}, {rec.deployment_id}"
    assert app.key_store.current_key() == seen.key, "the gateway key changed across the restart"
    assert _bootstraps(app, mid) == seen.bootstraps, "the second manager uploaded or launched the agent again"
    pid = holder(app, mid)
    assert pid == seen.holder, f"the agent's pid changed across the restart ({seen.holder} -> {pid})"
    deadline = time.monotonic() + ADOPT_FORWARD_S
    while getattr(app.deploy.routes().lookup(ModelKind.llm, SERVED), "state", None) != RouteState.available:
        assert time.monotonic() < deadline, f"not forwarded again {ADOPT_FORWARD_S:.0f} s after the restart"
        time.sleep(1.0)  # polling the manager until the instance is forwarded again
    _chat(session, lan_ip, app.gateway.bound_port, seen.key)
    session.log(f"restart: the second manager runs the machine, same deployment {seen.deployment_id}, no new upload or launch, "
                f"agent pid {seen.holder} unchanged")


def _launch_and_ready_logged(session: PaidSession, app: Any, mid: str) -> None:
    """The machine's whole log: the agent launch confirmed (manager/agent_launch.py, early in a deployment)
    and the agent's READY (hundreds of install and download lines later)."""
    lines = whole_log(app, mid)
    first = lines[0].time if lines else "?"
    launched = next((ln for ln in lines if ln.text.startswith("远端 agent 已运行（第")), None)
    ready = next((ln for ln in lines if ln.src.value == "agent" and ln.text.endswith("READY")), None)
    assert launched is not None and ready is not None, f"launch confirmed: {launched}; READY: {ready}"
    session.log(f"log: deploy {first}, {launched.text} at {launched.time}, READY at {ready.time}")


def after_deploy(
    session: PaidSession, app: Any, srv: Any, cfg: Any, mid: str, *, start: Callable[[Any], tuple[Any, Any]], holder: Callable[[Any, str], str]
) -> None:
    """Everything this run does once its machine is running (steps 2-12), ending with the offline self-release;
    test_real_paid_steps_cpu calls it at no cost with a stand-in instance, scripted SSH answers, a stand-in
    account, and the offline `start` its second manager needs."""
    _launch_and_ready_logged(session, app, mid)
    session.require_room(STEPS_MINUTES, "the model checks")
    lan_ip = netinfo.detect_lan_ip() or "127.0.0.1"
    llm_steps(session, srv.bound_port, app.gateway.bound_port, app.key_store.current_key(), lan_ip)
    app2, srv2, seen = restart_manager(session, cfg, app, srv, mid, holder=holder, start=start)
    try:
        check_adoption(session, app2, mid, seen, lan_ip, holder=holder)
        report_machine(session, app2, mid)
        offline_self_release(session, app2, srv2, mid)
    finally:
        stop_manager(app2, srv2)  # already closed by the self-release when it got that far


def _run(session: PaidSession, cfg: Any, email: str, gpu: str) -> None:
    app, srv = start_manager(cfg)
    session.attach(app)  # on any exit its machine is stopped through the manager's own stop path
    try:
        draft = PresetDraft(name="RT-a 语言模型", idle_minutes=IDLE_MINUTES, machines=[PresetMachineDraft(account=email, gpu=gpu, models=[MODEL])])
        mid = deploy_and_wait(session, app, srv.bound_port, draft)
        after_deploy(session, app, srv, cfg, mid, start=start_manager, holder=agent_lock_holder)
    finally:
        stop_manager(app, srv)  # the first manager; after_deploy closes the second


def main() -> int:
    if os.environ.get("ALLOW_REAL_LLM_GPU") != "1":
        print("Refusing to spend compute units: set ALLOW_REAL_LLM_GPU=1 (see the module docstring).", file=sys.stderr)
        return 2
    try:  # an unknown GPU or a ceiling above the approved one is refused here, before anything starts
        ceiling = approved_ceiling("LLM_MAX_UNITS", APPROVED_UNITS)
        run_dir = fresh_run_dir("real-llm-gpu")
        gpu = choose_gpu("LLM_GPU", [MODEL], run_dir, default="L4")
    except ValueError as exc:
        print(f"Refusing: {exc}", file=sys.stderr)
        return 2
    cfg = run_config(run_dir, gpu)
    say(f"[RT-a] {gpu.notice()}")
    email, cred_path = seed_keyring_account(cfg)
    try:
        with PaidSession("RT-a", cred_path, ceiling, account=email) as session:
            _run(session, cfg, email, gpu.gpu)
    except RunStopped as stop:
        say(mask_account(f"[RT-a] STOPPED: {stop.reason} || {gpu.notice()}", email))
        return stop.code
    except KeyboardInterrupt:
        say(f"[RT-a] STOPPED: interrupted (Ctrl-C) || {gpu.notice()}")
        return 130
    except Exception as exc:  # noqa: BLE001 - reported as the first failure, after the release above
        say(mask_account("".join(traceback.format_exception(exc)), email))
        say(mask_account(f"[RT-a] FAILED FIRST: {gpu.failure(exc)} || {gpu.notice()}", email))
        return 1
    say(f"[RT-a] PASSED; outputs in {run_dir} || {gpu.notice()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
