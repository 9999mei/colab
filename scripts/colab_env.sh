#!/usr/bin/env bash
# The one place that decides where `uv`, the `colab` CLI, and the CLI's Python interpreter are.
#
# Sourced by qwen.sh / scripts/prereqs.sh (functions below), or run directly by Python callers:
#   bash scripts/colab_env.sh uv          print the uv executable
#   bash scripts/colab_env.sh colab-bin   print the colab executable
#   bash scripts/colab_env.sh python      print the interpreter the colab CLI runs on
# Each prints one absolute path on success, or a reason on stderr and exits 1.
# Lookup order: PATH first, then the directory uv installs into (a fresh install is found in the
# same run even when that directory is not on PATH). Must run on bash 3.2 (macOS /bin/bash).

colab_env_bin_home() {
  printf '%s\n' "${XDG_BIN_HOME:-$HOME/.local/bin}"
}

# uv's official installer puts uv in UV_INSTALL_DIR, else XDG_BIN_HOME, else ~/.local/bin.
colab_env_find_uv() {
  local found candidate
  found=$(command -v uv 2>/dev/null || true)
  if [[ -n "$found" ]]; then
    printf '%s\n' "$found"
    return 0
  fi
  for candidate in "${UV_INSTALL_DIR:+$UV_INSTALL_DIR/uv}" "$(colab_env_bin_home)/uv"; do
    if [[ -n "$candidate" && -x "$candidate" ]]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  return 1
}

# uv installs tool executables into the directory `uv tool dir --bin` reports.
colab_env_find_colab() {
  local found uv_bin tool_bin
  found=$(command -v colab 2>/dev/null || true)
  if [[ -n "$found" ]]; then
    printf '%s\n' "$found"
    return 0
  fi
  uv_bin=$(colab_env_find_uv) || return 1
  tool_bin=$("$uv_bin" tool dir --bin 2>/dev/null) || return 1
  if [[ -n "$tool_bin" && -x "$tool_bin/colab" ]]; then
    printf '%s\n' "$tool_bin/colab"
    return 0
  fi
  return 1
}

# The interpreter named by the colab script's shebang (absolute, or `/usr/bin/env <name>`).
# The path is kept as is (not resolved through symlinks) so the venv finds its pyvenv.cfg.
colab_env_python() {
  local colab_bin shebang interp first rest
  if [[ -n "${COLAB_MANAGER_PYTHON:-}" ]]; then
    printf '%s\n' "$COLAB_MANAGER_PYTHON"
    return 0
  fi
  colab_bin=$(colab_env_find_colab) || {
    echo "缺少 colab 命令（已查找 PATH 与 uv 工具目录）：请先执行 uv tool install google-colab-cli" >&2
    return 1
  }
  shebang=$(head -n 1 "$colab_bin" 2>/dev/null || true)
  if [[ "$shebang" != "#!"* ]]; then
    echo "无法从 $colab_bin 解析 Python 解释器：首行不是 shebang" >&2
    return 1
  fi
  interp="${shebang#\#!}"
  interp="${interp#"${interp%%[![:space:]]*}"}"
  first="${interp%% *}"
  rest="${interp#"$first"}"
  rest="${rest#"${rest%%[![:space:]]*}"}"
  if [[ "${first##*/}" == "env" ]]; then
    first="${rest%% *}"
    first=$(command -v "$first" 2>/dev/null || true)
  fi
  if [[ -n "$first" && -x "$first" ]]; then
    printf '%s\n' "$first"
    return 0
  fi
  echo "无法从 $colab_bin 解析 Python 解释器（shebang：$shebang）" >&2
  return 1
}

colab_env_main() {
  case "${1:-}" in
    uv)
      colab_env_find_uv || {
        echo "缺少 uv（已查找 PATH 与 uv 安装目录）" >&2
        return 1
      }
      ;;
    colab-bin)
      colab_env_find_colab || {
        echo "缺少 colab 命令（已查找 PATH 与 uv 工具目录）：请先执行 uv tool install google-colab-cli" >&2
        return 1
      }
      ;;
    python)
      colab_env_python
      ;;
    *)
      echo "用法：bash scripts/colab_env.sh uv|colab-bin|python" >&2
      return 1
      ;;
  esac
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  colab_env_main "$@"
  exit $?
fi
