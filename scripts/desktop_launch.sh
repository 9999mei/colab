#!/usr/bin/env bash
# Desktop launcher (double-click): starts this PC's ComfyUI for 生成 in the background when it is set up, the GPU is
# present, and it is not already running; then starts the manager and gateway (./qwen.sh reuses a running one and
# opens the management page). Progress and failures go to desktop notifications and .pp/tmp/desktop_launch.log.
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT/.pp/tmp"
LOG="$LOG_DIR/desktop_launch.log"
COMFY_LOG="$LOG_DIR/local_comfy_run.log"
COMFY_PORT=8188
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

if [ -x "$ROOT/.pp/comfy-local/venv/bin/python" ]; then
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
