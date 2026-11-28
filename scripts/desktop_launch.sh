#!/usr/bin/env bash
# Desktop launcher (double-click): starts this PC's ComfyUI for 生成 in the background when the page's 「本机」
# switch is on (local_comfy.json of the manager's config folder: enabled, on this PC's address), it is set up, the
# GPU is present, and it is not already running; then starts the manager and gateway (./qwen.sh reuses a running
# one and opens the management page). With 「本机」 off nothing local is started, so no VRAM is held.
# Progress and failures go to desktop notifications and .pp/tmp/desktop_launch.log.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT/.pp/tmp"
LOG="$LOG_DIR/desktop_launch.log"
COMFY_LOG="$LOG_DIR/local_comfy_run.log"
LOCAL_SETTINGS="${XDG_CONFIG_HOME:-$HOME/.config}/colab-manager/local_comfy.json"
mkdir -p "$LOG_DIR"
exec >>"$LOG" 2>&1
echo "==== $(date '+%F %T') desktop launch"

note() {
  echo "$1"
  notify-send -a "Colab 生成" "Colab 生成" "$1" 2>/dev/null || true
}

port_open() {
  (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null
}

# The port of the 「本机」 address when the switch is on and the address is this PC's; empty otherwise.
local_port() {
  python3 - "$LOCAL_SETTINGS" <<'PY' 2>/dev/null
import json, sys, urllib.parse
try:
    doc = json.load(open(sys.argv[1], encoding="utf-8"))
except (OSError, ValueError):
    sys.exit(0)
url = urllib.parse.urlsplit(str(doc.get("url") or ""))
if doc.get("enabled") is True and url.hostname in ("localhost", "127.0.0.1"):
    print(url.port or 80)
PY
}

COMFY_PORT="$(local_port)"
if [ -z "$COMFY_PORT" ]; then
  echo "「本机」开关未开启（或地址不是这台电脑），不启动本机 ComfyUI；需要时在生成页打开「本机」"
elif [ -x "$ROOT/.pp/comfy-local/venv/bin/python" ]; then
  if port_open "$COMFY_PORT"; then
    echo "本机 ComfyUI 已在运行（127.0.0.1:$COMFY_PORT）"
  elif nvidia-smi -L >/dev/null 2>&1; then
    setsid nohup python3 "$ROOT/scripts/local_comfy.py" start --port "$COMFY_PORT" >"$COMFY_LOG" 2>&1 </dev/null &
    echo "已在后台启动本机 ComfyUI（日志：$COMFY_LOG）"
  else
    note "本机显卡不可用，只启动管理器；「本机」连接会显示不可达"
  fi
else
  echo "本机 ComfyUI 未安装（python3 scripts/local_comfy.py setup），只启动管理器"
fi

cd "$ROOT" || exit 1
if ./qwen.sh; then
  note "已启动，管理页：http://127.0.0.1:8766"
else
  note "管理器启动失败，详见 $LOG"
  exit 1
fi
