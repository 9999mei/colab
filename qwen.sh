#!/usr/bin/env bash
# 本机一条命令管理 Colab G4 上的 Qwen3.8-27B，API 在 http://127.0.0.1:8000/v1（说明见 README.md）
#   ./qwen.sh up              申请 G4（没货自动重试）→ 部署启动 → 打通 SSH 转发；断线后再运行一次即可重连
#   ./qwen.sh check           真实调用一次 API
#   ./qwen.sh logs            查看 Colab 上 vLLM 的日志末尾
#   eval "$(./qwen.sh env)"   在当前终端设置 OPENAI_BASE_URL / OPENAI_API_KEY
#   ./qwen.sh claude [参数…]  用这个模型启动 Claude Code（只作用于这次启动）
#   ./qwen.sh down            断开转发并释放 G4（停止计费）
set -euo pipefail

SESSION="qwen"   # Colab 会话名
GPU="G4"
CONTEXT="1M"     # "1M" 或 "512K"（512K 短文本质量更好），改后需 down 再 up
PORT=8000        # Colab 上 vLLM 的端口，本机转发到同一端口

HERE=$(cd "$(dirname "$0")" && pwd)
STATE="$HOME/.cache/qwen38"
SOCK="$STATE/ssh.sock"
LOG="$STATE/serve.log"
API="http://127.0.0.1:$PORT/v1"
COLAB=$(command -v colab) || { echo "缺少 colab 命令：uv tool install google-colab-cli，再运行 colab usage 登录" >&2; exit 1; }
mkdir -p "$STATE"

usage() { sed -n '3,9p' "$0" | sed 's/^# //' >&2; exit 1; }

SSH_OPTS=(-o BatchMode=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=3
  -o ProxyCommand="$COLAB ssh --proxy-mode -s $SESSION"
  -o User=root -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR)

# Colab 每台机器只允许一条 SSH 连接：开一条主连接并在上面做端口转发，远程命令都复用它。
open_master() {
  if ssh -S "$SOCK" -O check "colab-$SESSION" 2>/dev/null; then return; fi
  rm -f "$SOCK"
  ssh -M -S "$SOCK" -f -N -o ExitOnForwardFailure=yes "${SSH_OPTS[@]}" \
    -L "127.0.0.1:$PORT:127.0.0.1:$PORT" "colab-$SESSION"
}

remote() { open_master; ssh -S "$SOCK" "${SSH_OPTS[@]}" "colab-$SESSION" "$@"; }

session_exists() { "$COLAB" sessions 2>&1 | grep -q "^\[$SESSION\] "; }

ensure_session() {
  session_exists && return
  echo "申请 $GPU（没货时每 3 分钟重试，最多 2 小时，Ctrl+C 放弃）"
  local out i
  for i in $(seq 1 40); do
    if out=$(COLAB_CLI_ASSIGN_RETRIES=0 "$COLAB" new -s "$SESSION" --gpu "$GPU" 2>&1); then
      echo "已申请到 $GPU"; return
    fi
    grep -q "Service Unavailable" <<<"$out" || { tail -5 <<<"$out" >&2; exit 1; }
    echo "$(date +%H:%M) $GPU 暂时没货，3 分钟后重试（第 $i 次）"
    sleep 180
  done
  echo "2 小时内没申请到 $GPU，稍后再试" >&2; exit 1
}

# ready：监控任务在跑且 API 正常；starting：监控任务在跑、API 还没好；stopped：监控任务不在（需要启动）
remote_state() {
  remote bash -s -- "$PORT" <<'EOF'
hb=/content/qwen-heartbeat
if [ -f "$hb" ] && python3 -c "import sys, time; sys.exit(time.time() - float(open('$hb').read()) > 60)"; then
  curl -sf -o /dev/null --max-time 3 "http://127.0.0.1:$1/health" && echo ready || echo starting
else
  echo stopped
fi
EOF
}

start_task() {
  echo "在 Colab 上启动服务（新机器实测约 6 分钟：安装、下载 31 GB、加载）"
  { printf 'PORT = %d\nCONTEXT = "%s"\n' "$PORT" "$CONTEXT"; cat "$HERE/serve.py"; } >"$STATE/serve.run.py"
  nohup "$COLAB" exec -s "$SESSION" --timeout 0 -f "$STATE/serve.run.py" >"$LOG" 2>&1 </dev/null &
  echo $! >"$STATE/exec.pid"
}

# 轮询远端状态直到 ready，期间打印监控任务的新输出。
wait_ready() {
  local shown=0 started_at=$SECONDS n state
  while true; do
    n=$(wc -l <"$LOG" 2>/dev/null || echo 0)
    if (( n > shown )); then sed -n "$((shown + 1)),${n}p" "$LOG"; shown=$n; fi
    state=$(remote_state)
    [[ $state == ready ]] && return
    if [[ $state == stopped ]] && (( SECONDS - started_at > 90 )); then
      echo "服务没有起来，日志末尾：" >&2; tail -n 30 "$LOG" >&2; exit 1
    fi
    sleep 20
  done
}

# 输出「模型名 上下文长度」，从服务器读取。
server_info() {
  local json
  json=$(curl -fsS --noproxy '*' --max-time 10 "$API/models") \
    || { echo "本机 $API 不通：先运行 $0 up" >&2; exit 1; }
  python3 -c 'import json, sys; m = json.load(sys.stdin)["data"][0]; print(m["id"], m["max_model_len"])' <<<"$json"
}

# 流式调用一次 /v1/chat/completions（不开思考），打印回答。
chat_once() {
  local body
  body=$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "stream": True, "max_tokens": 64,
    "messages": [{"role": "user", "content": "只回复四个字：接口正常"}],
    "chat_template_kwargs": {"enable_thinking": False}}))' "$1")
  curl -fsS -N --noproxy '*' --max-time 120 "$API/chat/completions" -H "Content-Type: application/json" -d "$body" \
    | python3 -c '
import json, sys
parts = [json.loads(l[6:])["choices"][0]["delta"].get("content") or ""
         for l in map(str.strip, sys.stdin) if l.startswith("data: ") and l != "data: [DONE]"]
text = "".join(parts).strip()
sys.exit("API 没有返回内容") if not text else print("回复：" + text)'
}

check() {
  local info model ctx
  info=$(server_info)
  read -r model ctx <<<"$info"
  echo "在线：$API，模型 $model，上下文 $ctx"
  chat_once "$model"
}

case "${1:-}" in
  up)
    ensure_session
    case $(remote_state) in
      ready) echo "服务已在运行" ;;
      starting) echo "服务正在启动"; wait_ready ;;
      stopped) start_task; wait_ready ;;
    esac
    open_master
    echo "SSH 转发已打通：$API"
    check
    ;;
  check) check ;;
  logs) remote tail -n 60 /content/vllm.log ;;
  env) printf 'export OPENAI_BASE_URL=%q OPENAI_API_KEY=local\n' "$API" ;;
  claude)
    shift
    info=$(server_info)
    read -r model ctx <<<"$info"
    export ANTHROPIC_BASE_URL="http://127.0.0.1:$PORT" ANTHROPIC_AUTH_TOKEN="local" \
      ANTHROPIC_MODEL="$model" ANTHROPIC_DEFAULT_FABLE_MODEL="$model" \
      ANTHROPIC_DEFAULT_OPUS_MODEL="$model" ANTHROPIC_DEFAULT_SONNET_MODEL="$model" \
      ANTHROPIC_DEFAULT_HAIKU_MODEL="$model" CLAUDE_CODE_SUBAGENT_MODEL="$model" \
      CLAUDE_CODE_MAX_CONTEXT_TOKENS="$ctx"
    exec claude "$@"
    ;;
  down)
    if ssh -S "$SOCK" -O check "colab-$SESSION" 2>/dev/null; then ssh -S "$SOCK" -O exit "colab-$SESSION" 2>/dev/null; fi
    if [[ -f "$STATE/exec.pid" ]] && kill -0 "$(cat "$STATE/exec.pid")" 2>/dev/null; then kill "$(cat "$STATE/exec.pid")"; fi
    rm -f "$STATE/exec.pid"
    if session_exists; then "$COLAB" stop -s "$SESSION"; fi
    echo "已断开并释放 $GPU，停止计费"
    ;;
  *) usage ;;
esac
