"""Interpreter of the colab CLI for gate tools, as decided by scripts/colab_env.sh (stdlib only)."""

from __future__ import annotations

import subprocess
from pathlib import Path


def colab_python(project_root: Path) -> Path:
    """Ask the one locator for the colab CLI's Python; raise with its reason when it has none.

    The path is kept as returned (not resolved) so a venv interpreter finds its pyvenv.cfg.
    """
    script = project_root / "scripts" / "colab_env.sh"
    proc = subprocess.run(
        ["bash", str(script), "python"], capture_output=True, text=True, timeout=30, check=False
    )
    found = proc.stdout.strip()
    if proc.returncode != 0 or not found:
        raise RuntimeError((proc.stderr or proc.stdout).strip() or f"{script} 未返回解释器路径")
    exe = Path(found)
    if not exe.is_file():
        raise RuntimeError(f"colab 的解释器不存在：{exe}")
    return exe
