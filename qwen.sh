#!/usr/bin/env bash
# 本机一条命令启动 Colab 通用 GPU 管理器与统一 API 网关（说明见 README.md）
#   ./qwen.sh                               启动管理器（若已在运行则复用）并打开管理页
#   ./qwen.sh claude [--model <名>] [参数…]  经本机统一网关（自动带 API Key）启动 Claude Code
#   ./qwen.sh quit                          退出后台管理器与网关进程
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
CACHE_BASE="${XDG_CACHE_HOME:-$HOME/.cache}"
MGR_CACHE="$CACHE_BASE/colab-manager"
PID_FILE="$MGR_CACHE/manager.pid"
URL_FILE="$MGR_CACHE/manager.url"

usage() {
  sed -n '2,5p' "$0" | sed 's/^# //' >&2
  exit 1
}

resolve_python() {
  if [[ -n "${COLAB_MANAGER_PYTHON:-}" ]]; then
    printf '%s\n' "$COLAB_MANAGER_PYTHON"
    return
  fi
  local colab_bin shebang py
  colab_bin=$(command -v colab 2>/dev/null || true)
  if [[ -z "$colab_bin" ]]; then
    echo "缺少 colab 命令：请先执行 uv tool install google-colab-cli" >&2
    exit 1
  fi
  shebang=$(head -n 1 "$colab_bin" 2>/dev/null || true)
  if [[ "$shebang" == "#!"* ]]; then
    py="${shebang#\#!}"
    py="${py#/usr/bin/env }"
    py="${py## }"
    py="${py%% *}"
    if [[ -x "$py" ]]; then
      printf '%s\n' "$py"
      return
    fi
  fi
  echo "无法从 $colab_bin 解析 Python 解释器" >&2
  exit 1
}

_START_URL_FILE=""
_START_ERR_FILE=""

_cleanup_start_files() {
  if [[ -n "$_START_URL_FILE" ]]; then rm -f "${_START_URL_FILE:?}"; fi
  if [[ -n "$_START_ERR_FILE" ]]; then rm -f "${_START_ERR_FILE:?}"; fi
}

_is_live_manager_pid() {
  local pid="$1"
  [[ "$pid" =~ ^[0-9]+$ ]] && (( pid > 0 )) || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  [[ -r "/proc/$pid/cmdline" ]] || return 1
  local prev="" tok=""
  while IFS= read -r -d '' tok || [[ -n "$tok" ]]; do
    if [[ "$prev" == "-m" && "$tok" == "manager" ]]; then
      return 0
    fi
    prev="$tok"
  done < "/proc/$pid/cmdline"
  return 1
}

cmd_start() {
  local py bg_pid url rc i ping_ok existing_pid saved_url

  # Decision #13: reuse already-running healthy manager without forking a new Python process.
  if [[ -f "$PID_FILE" && -f "$URL_FILE" ]]; then
    existing_pid=$(head -n 1 "$PID_FILE" 2>/dev/null | tr -d '[:space:]')
    saved_url=$(head -n 1 "$URL_FILE" 2>/dev/null | tr -d '\r\n')
    if [[ -n "$saved_url" ]] && _is_live_manager_pid "$existing_pid" \
      && curl -fsS --noproxy '*' --max-time 2 "${saved_url}/api/ping" >/dev/null 2>&1; then
      echo "管理页已就绪（复用运行中实例）：${saved_url}"
      if [[ -z "${COLAB_MANAGER_NO_OPEN:-}" ]] && command -v xdg-open >/dev/null 2>&1; then
        xdg-open "$saved_url" >/dev/null 2>&1 &
      fi
      return 0
    fi
  fi

  py=$(resolve_python)
  mkdir -p "$MGR_CACHE"
  _START_URL_FILE="$MGR_CACHE/.start-url.$$"
  _START_ERR_FILE="$MGR_CACHE/.start-err.$$"
  trap _cleanup_start_files EXIT

  nohup env PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" \
    "$py" -m manager --print-url >"$_START_URL_FILE" 2>"$_START_ERR_FILE" </dev/null &
  bg_pid=$!

  url=""
  for i in $(seq 1 150); do
    if [[ -s "$_START_URL_FILE" ]]; then
      url=$(head -n 1 "$_START_URL_FILE" | tr -d '\r\n')
      [[ -n "$url" ]] && break
    fi
    if ! kill -0 "$bg_pid" 2>/dev/null; then
      rc=0
      wait "$bg_pid" || rc=$?
      if [[ -s "$_START_URL_FILE" ]]; then
        url=$(head -n 1 "$_START_URL_FILE" | tr -d '\r\n')
      fi
      if [[ "$rc" -ne 0 || -z "$url" ]]; then
        if [[ -s "$_START_ERR_FILE" ]]; then
          cat "$_START_ERR_FILE" >&2
        else
          echo "管理器启动失败（退出码 $rc）" >&2
        fi
        exit 1
      fi
      break
    fi
    sleep 0.1
  done

  if [[ -z "$url" ]]; then
    if [[ -s "$_START_ERR_FILE" ]]; then
      cat "$_START_ERR_FILE" >&2
    else
      echo "管理器启动超时，未输出管理页地址" >&2
    fi
    exit 1
  fi

  ping_ok=0
  for i in $(seq 1 50); do
    if curl -fsS --noproxy '*' --max-time 2 "${url}/api/ping" >/dev/null 2>&1; then
      ping_ok=1
      break
    fi
    sleep 0.1
  done

  if [[ "$ping_ok" -ne 1 ]]; then
    if [[ -s "$_START_ERR_FILE" ]]; then
      cat "$_START_ERR_FILE" >&2
    else
      echo "管理器地址 ${url}/api/ping 无响应" >&2
    fi
    exit 1
  fi

  printf '%s\n' "$url" > "${URL_FILE}.tmp" && mv -f "${URL_FILE}.tmp" "$URL_FILE"
  echo "管理页已就绪：${url}"
  if [[ -z "${COLAB_MANAGER_NO_OPEN:-}" ]] && command -v xdg-open >/dev/null 2>&1; then
    xdg-open "$url" >/dev/null 2>&1 &
  fi
}

cmd_claude() {
  local py key gw_base models_json wanted_model=""
  local -a claude_args=()

  while (( $# > 0 )); do
    case "$1" in
      --model)
        if (( $# < 2 )) || [[ -z "$2" ]]; then
          echo "--model 需要提供模型名" >&2
          exit 1
        fi
        wanted_model="$2"
        shift 2
        ;;
      --model=*)
        wanted_model="${1#--model=}"
        if [[ -z "$wanted_model" ]]; then
          echo "--model 需要提供模型名" >&2
          exit 1
        fi
        shift
        ;;
      *)
        claude_args+=("$1")
        shift
        ;;
    esac
  done

  py=$(resolve_python)
  key=$(PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" "$py" -m manager key) || {
    echo "读取网关 API Key 失败" >&2
    exit 1
  }
  if [[ -z "$key" ]]; then
    echo "网关 API Key 为空" >&2
    exit 1
  fi

  if [[ -n "${COLAB_GATEWAY_URL:-}" ]]; then
    gw_base="${COLAB_GATEWAY_URL%/}"
  else
    local gw_port
    gw_port=$(PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" "$py" -c \
      'from manager.config import Config; print(Config.from_env().gateway_port)')
    gw_base="http://127.0.0.1:${gw_port}"
  fi

  models_json=$(curl -fsS --noproxy '*' --max-time 10 \
    -H "Authorization: Bearer $key" "${gw_base}/v1/models") || {
    echo "本机网关 ${gw_base} 不通或鉴权失败：请先运行 $0 启动管理器并部署模型" >&2
    exit 1
  }

  local selected model ctx
  selected=$(PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" "$py" -c '
import json, sys

wanted = sys.argv[1].strip()
try:
    payload = json.load(sys.stdin)
except json.JSONDecodeError as exc:
    print(f"网关 /v1/models 返回非 JSON：{exc}", file=sys.stderr)
    sys.exit(1)

data = payload.get("data") or []
if not data:
    print("当前没有运行中的 LLM 模型，请先在管理页部署模型", file=sys.stderr)
    sys.exit(1)

by_id = {item["id"]: item for item in data if isinstance(item, dict) and item.get("id")}
names = sorted(by_id.keys())
joined = ", ".join(names)

if wanted:
    if wanted not in by_id:
        print(f"模型 {wanted!r} 当前未运行；可用模型：{joined}", file=sys.stderr)
        sys.exit(1)
    chosen = by_id[wanted]
elif len(names) == 1:
    chosen = by_id[names[0]]
else:
    print(f"当前有 {len(names)} 个运行中的 LLM 模型，请用 --model 指定：{joined}", file=sys.stderr)
    sys.exit(1)

mid = chosen["id"]
ctx = chosen.get("max_model_len") or 131072
print(f"{mid}\t{ctx}")
' "$wanted_model" <<<"$models_json") || exit 1

  IFS=$'\t' read -r model ctx <<<"$selected"
  export ANTHROPIC_BASE_URL="$gw_base" \
    ANTHROPIC_AUTH_TOKEN="$key" \
    ANTHROPIC_MODEL="$model" \
    ANTHROPIC_DEFAULT_FABLE_MODEL="$model" \
    ANTHROPIC_DEFAULT_OPUS_MODEL="$model" \
    ANTHROPIC_DEFAULT_SONNET_MODEL="$model" \
    ANTHROPIC_DEFAULT_HAIKU_MODEL="$model" \
    CLAUDE_CODE_SUBAGENT_MODEL="$model" \
    CLAUDE_CODE_MAX_CONTEXT_TOKENS="$ctx"
  exec "${CLAUDE_BIN:-claude}" ${claude_args[@]+"${claude_args[@]}"}
}

cmd_quit() {
  local py pid rc
  if [[ ! -f "$PID_FILE" ]]; then
    echo "管理器未在运行"
    return 0
  fi
  pid=$(head -n 1 "$PID_FILE" 2>/dev/null | tr -d '[:space:]')
  if [[ ! "$pid" =~ ^[0-9]+$ ]] || (( pid <= 0 )); then
    echo "PID 文件内容无效：$PID_FILE" >&2
    exit 1
  fi
  py=$(resolve_python)

  rc=0
  PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}" "$py" - "$pid" <<'PY' || rc=$?
import os, sys, time
from manager.procs import is_matching_process, read_cmdline, terminate_verified

pid = int(sys.argv[1])
cmdline = read_cmdline(pid)
if cmdline is None:
    sys.exit(2)  # stale pid
if not is_matching_process(pid, ["-m", "manager"]):
    print(f"拒绝停止：PID {pid}（{' '.join(cmdline)}）不是 Colab 管理器进程", file=sys.stderr)
    sys.exit(3)

if not terminate_verified(pid, ["-m", "manager"]):
    sys.exit(2)

deadline = time.monotonic() + 8.0
while time.monotonic() < deadline:
    if read_cmdline(pid) is None:
        sys.exit(0)
    time.sleep(0.1)

print(f"管理器进程 {pid} 在 8 秒内未退出", file=sys.stderr)
sys.exit(1)
PY

  case "$rc" in
    0)
      rm -f "${PID_FILE:?}" "${URL_FILE:?}"
      echo "管理器已退出"
      ;;
    2)
      rm -f "${PID_FILE:?}" "${URL_FILE:?}"
      echo "管理器未在运行（已清理过期 PID 文件）"
      ;;
    3)
      exit 1
      ;;
    *)
      exit "$rc"
      ;;
  esac
}

if (( $# == 0 )); then
  cmd_start
  exit 0
fi

case "$1" in
  claude)
    shift
    cmd_claude "$@"
    ;;
  quit)
    shift
    if (( $# > 0 )); then usage; fi
    cmd_quit
    ;;
  *)
    usage
    ;;
esac
