"""Isolated unittest runner executed inside a child process with audit hooks installed."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any


def _child_main(start_dir: str, top_level: str, pattern: str) -> int:
    """Entry point inside the isolated test subprocess."""
    from scripts.gate.isolation import install_isolation_hook

    real_home = Path(os.environ["COLAB_GATE_REAL_HOME"])
    tmp_root = Path(os.environ["COLAB_GATE_TMP_ROOT"])
    install_isolation_hook(real_home=real_home, allowed_tmp_dir=tmp_root)

    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=start_dir, pattern=pattern, top_level_dir=top_level)
    runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=2)
    result = runner.run(suite)

    summary = {
        "ran": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "ok": result.wasSuccessful(),
    }
    print(f"__GATE_UNIT_SUMMARY__={json.dumps(summary)}")
    return 0 if result.wasSuccessful() else 1


# What a real prerequisite install would leave in HOME: the SSH key, uv's tool directory, and
# anything in ~/.local/bin (where the uv installer puts `uv` and uv puts tool executables).
INSTALL_TRACES: tuple[str, ...] = (".ssh/id_ed25519", ".local/share/uv/tools")
INSTALL_BIN_DIR = ".local/bin"


def check_gate_home(home_dir: Path) -> dict[str, Any]:
    """After the unit run: nothing in the gate's HOME may look like a real install or a new key."""
    found = [rel for rel in INSTALL_TRACES if (home_dir / rel).exists()]
    bin_dir = home_dir / INSTALL_BIN_DIR
    if bin_dir.is_dir():
        found += [f"{INSTALL_BIN_DIR}/{child.name}" for child in sorted(bin_dir.iterdir())]
    watched = ", ".join([*INSTALL_TRACES, f"{INSTALL_BIN_DIR}/*"])
    if found:
        return {"ok": False, "detail": f"unit run left install traces in {home_dir}: {', '.join(found)}"}
    return {"ok": True, "detail": f"no {watched} under {home_dir}"}


def run_unit_tests(
    project_root: Path,
    *,
    python_exe: Path,
    start_dir: Path | None = None,
    pattern: str = "test_*.py",
) -> dict[str, Any]:
    """Run unit tests in a clean isolated subprocess with audit hooks enabled."""
    tests_dir = start_dir or (project_root / "tests" / "unit")
    tmp_root = project_root / ".pp" / "gate" / "tmp"
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    home_dir = tmp_root / "home"
    xdg_cfg = tmp_root / "config"
    xdg_cache = tmp_root / "cache"
    work_tmp = tmp_root / "tmp"
    for d in (home_dir, xdg_cfg, xdg_cache, work_tmp):
        d.mkdir(parents=True, exist_ok=True)

    real_home = os.environ.get("HOME") or str(Path.home())
    env = dict(os.environ)
    env.update(
        {
            "HOME": str(home_dir),
            "XDG_CONFIG_HOME": str(xdg_cfg),
            "XDG_CACHE_HOME": str(xdg_cache),
            "TMPDIR": str(work_tmp),
            "COLAB_GATE_REAL_HOME": real_home,
            "COLAB_GATE_TMP_ROOT": str(tmp_root),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(project_root),
        }
    )

    proc = subprocess.run(
        [
            str(python_exe),
            "-m",
            "scripts.gate.runner",
            str(tests_dir),
            str(project_root),
            pattern,
        ],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    summary: dict[str, Any] = {
        "ran": 0,
        "failures": 0,
        "errors": 0,
        "skipped": 0,
        "ok": False,
        "returncode": proc.returncode,
        "output": (proc.stderr or "") + (proc.stdout or ""),
    }
    for line in proc.stdout.splitlines():
        if line.startswith("__GATE_UNIT_SUMMARY__="):
            parsed = json.loads(line.split("=", 1)[1])
            summary.update(parsed)
            break
    summary["gate_home"] = check_gate_home(home_dir)
    summary["ok"] = bool(summary["ok"] and proc.returncode == 0 and summary["gate_home"]["ok"])
    return summary


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("usage: python -m scripts.gate.runner <start_dir> <top_level> <pattern>")
    raise SystemExit(_child_main(sys.argv[1], sys.argv[2], sys.argv[3]))
