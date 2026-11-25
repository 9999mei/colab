#!/usr/bin/env bash
# Prerequisite step of `./qwen.sh` (start only): uv, the colab CLI, and an Ed25519 SSH key.
# Sourced by qwen.sh after scripts/colab_env.sh. Must run on bash 3.2 (macOS /bin/bash).
# Every tool and path comes from the environment (PATH, HOME), so tests run it against stand-ins.

PREREQ_UV_INSTALL_CMD='curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh'
_PREREQ_LOCK=""
_PREREQ_TOKEN=""
_PREREQ_CHILD=""
_PREREQ_OUT=""

# A process's identity: its id plus the start time the OS reports for it (`ps -o lstart`, on both
# systems), so an id that now belongs to another process never looks like the old owner.
# Prints "<pid>.<start>"; fails when no such live (non-zombie) process exists.
_prereq_identity() {
  local pid="$1" line stat start
  [[ "$pid" =~ ^[0-9]+$ ]] || return 1
  line=$(LC_ALL=C ps -o stat= -o lstart= -p "$pid" 2>/dev/null) || return 1
  read -r stat start <<< "$line"
  [[ -n "$start" && "$stat" != Z* ]] || return 1
  printf '%s.%s' "$pid" "$(printf '%s' "$start" | tr -d ' :')"
}

# A lock or guard token is "<identity>.<random>"; its owner runs while that identity is still live.
_prereq_owner_alive() {
  local token="$1"
  [[ "$(_prereq_identity "${token%%.*}" || true)" == "${token%.*}" ]]
}

# The start lock is a symlink whose target is the owner's token. Creating a symlink is atomic and
# names the owner in the same step, so the lock never exists without an owner that can be checked.
# Portable: no Linux-only lock tool. While a start holds it, an interrupt or termination releases
# it (traps below); a lock whose owner is gone otherwise (killed outright) is removed by the next start.
prereq_lock_acquire() {
  local lock="$1" me holder err waited=0 absent=0
  mkdir -p "$(dirname "$lock")"
  if ! me=$(_prereq_identity "$$"); then
    echo "无法读取本进程的启动时间（ps -o lstart= -p $$），不能创建启动锁：$lock" >&2
    return 1
  fi
  _PREREQ_TOKEN="$me.$RANDOM"
  trap '_prereq_on_exit' EXIT
  trap '_prereq_on_signal 130' INT
  trap '_prereq_on_signal 143' TERM
  trap '_prereq_on_signal 129' HUP
  while :; do
    # `ln -s` onto an existing directory would create the link inside it, so a non-link is refused first.
    if [[ -e "$lock" && ! -L "$lock" ]]; then
      echo "启动锁位置被其他文件占用，请检查后删除：$lock" >&2
      return 1
    fi
    err=$(ln -s "$_PREREQ_TOKEN" "$lock" 2>&1) && break
    if [[ -L "$lock" ]]; then
      absent=0
      holder=$(readlink "$lock" 2>/dev/null) || continue
      if ! _prereq_owner_alive "$holder"; then
        _prereq_remove_if "$lock" "$holder" || sleep 0.2
        continue
      fi
      if [[ "$waited" -eq 0 ]]; then
        echo "另一个启动正在检查/安装依赖，等待其完成…（启动锁：$lock，持有者进程 ${holder%%.*}）" >&2
        waited=1
      fi
      sleep 0.2
    elif [[ ! -e "$lock" ]] && (( ++absent > 1 )); then
      echo "无法创建启动锁 $lock：$err" >&2
      return 1
    fi
  done
  _PREREQ_LOCK="$lock"
}

_prereq_on_exit() {
  prereq_lock_release
}

# Interrupted or terminated: stop the running install and everything it started, then exit (the EXIT
# trap releases the lock, so only once nothing of the install is left).
_prereq_on_signal() {
  if [[ -n "$_PREREQ_CHILD" ]]; then
    _prereq_stop_install "$_PREREQ_CHILD"
  fi
  if [[ -n "$_PREREQ_OUT" ]]; then
    rm -f "$_PREREQ_OUT"
  fi
  exit "$1"
}

# True while a process of `group` is alive. Zombies do not count: an orphaned one may wait for a reaper
# that never comes (a container whose first process does not reap).
_prereq_group_alive() {
  LC_ALL=C ps -A -o pgid= -o stat= 2>/dev/null | awk -v g="$1" '$1 == g && $2 !~ /^Z/ { found = 1 } END { exit !found }'
}

# The install runs as its own process group (see _prereq_install): signal the whole group, then wait
# until none of it is left, sending SIGKILL if anything is still there after 5 s.
_prereq_stop_install() {
  local group="$1" polls=0
  kill -TERM -- "-$group" 2>/dev/null || true
  wait "$group" 2>/dev/null || true
  while _prereq_group_alive "$group"; do
    polls=$((polls + 1))
    if [[ "$polls" -eq 50 ]]; then
      kill -KILL -- "-$group" 2>/dev/null || true
    fi
    sleep 0.1
  done
}

# Remove `path` only while it still names `token`. Tokens are unique per lock taken, so a lock taken
# again after the stale one went away is never removed. One remover at a time: it holds
# "<path>.clear" (same symlink form); a remover that died is removed the same way.
# Returns 1 only while another live start is removing it (the caller waits, then looks again).
_prereq_remove_if() {
  local path="$1" token="$2" guard="$1.clear" holder
  if ln -s "$_PREREQ_TOKEN" "$guard" 2>/dev/null; then
    if [[ "$(readlink "$path" 2>/dev/null || true)" == "$token" ]]; then
      rm -f "$path"
    fi
    rm -f "$guard"
    return 0
  fi
  holder=$(readlink "$guard" 2>/dev/null) || return 0
  if _prereq_owner_alive "$holder"; then
    return 1
  fi
  _prereq_remove_if "$guard" "$holder"
}

# Releases the lock if this start still holds it, and hands the traps back to the caller
# (qwen.sh sets its own only after the prerequisite step).
prereq_lock_release() {
  if [[ -n "$_PREREQ_LOCK" ]]; then
    if [[ "$(readlink "$_PREREQ_LOCK" 2>/dev/null || true)" == "$_PREREQ_TOKEN" ]]; then
      rm -f "$_PREREQ_LOCK"
    fi
    _PREREQ_LOCK=""
  fi
  trap - EXIT INT TERM HUP
}

# Run one printed install command; afterwards `check_fn` decides whether it worked. The command
# runs in the background and is waited for, so an interrupt or termination is handled at once. It is
# started with job control on, which puts it in its own process group: `sh -c` runs the command as its
# child on dash (Debian's sh) rather than in its place as bash does, so stopping only `sh` would leave
# the install running; the group is stopped as a whole (_prereq_stop_install).
_prereq_install() {
  local what="$1" cmd="$2" check_fn="$3" out rc=0 job_control=0
  echo "缺少 ${what}，将执行：" >&2
  echo "  $cmd" >&2
  _PREREQ_OUT="${_PREREQ_LOCK}.out.$$"
  [[ "$-" == *m* ]] && job_control=1
  set -m
  sh -c "$cmd" >"$_PREREQ_OUT" 2>&1 </dev/null &
  _PREREQ_CHILD=$!
  [[ "$job_control" -eq 1 ]] || set +m
  wait "$_PREREQ_CHILD" || rc=$?
  _PREREQ_CHILD=""
  out=$(cat "$_PREREQ_OUT" 2>/dev/null || true)
  rm -f "$_PREREQ_OUT"
  _PREREQ_OUT=""
  if "$check_fn" >/dev/null 2>&1; then
    echo "已安装 ${what}" >&2
    return 0
  fi
  echo "安装失败（${what}，退出码 $rc）。命令：" >&2
  echo "  $cmd" >&2
  if [[ -n "$out" ]]; then
    echo "输出：" >&2
    printf '%s\n' "$out" >&2
  fi
  return 1
}

_prereq_have_key() {
  [[ -e "$HOME/.ssh/id_ed25519" ]]
}

prereq_ensure_uv() {
  colab_env_find_uv >/dev/null && return 0
  _prereq_install "uv" "$PREREQ_UV_INSTALL_CMD" colab_env_find_uv
}

prereq_ensure_colab() {
  local uv_bin cmd
  colab_env_find_colab >/dev/null && return 0
  uv_bin=$(colab_env_find_uv) || return 1
  printf -v cmd '%q tool install google-colab-cli' "$uv_bin"
  _prereq_install "colab 命令 google-colab-cli" "$cmd" colab_env_find_colab
}

# An existing key is never overwritten or modified: the step only runs when the file is absent.
prereq_ensure_ssh_key() {
  local key="$HOME/.ssh/id_ed25519" cmd
  _prereq_have_key && return 0
  if [[ ! -d "$HOME/.ssh" ]]; then
    mkdir -p "$HOME/.ssh" && chmod 700 "$HOME/.ssh"
  fi
  printf -v cmd 'ssh-keygen -q -t ed25519 -N "" -f %q' "$key"
  _prereq_install "Ed25519 SSH 密钥" "$cmd" _prereq_have_key
}

# lock: the start lock path (one per user cache dir). Returns non-zero after printing the reason.
ensure_prerequisites() {
  local lock="$1" rc=0
  if ! prereq_lock_acquire "$lock"; then
    prereq_lock_release
    return 1
  fi
  prereq_ensure_uv && prereq_ensure_colab && prereq_ensure_ssh_key || rc=$?
  prereq_lock_release
  return "$rc"
}
