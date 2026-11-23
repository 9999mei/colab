"""Gate report generator (.pp/gate/report.json) with git HEAD and file content hashes."""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any

HASH_ROOTS: tuple[str, ...] = ("manager", "agent", "scripts", "tests")
HASH_FILES: tuple[str, ...] = ("models.json", "qwen.sh")
EXCLUDE_PARTS: frozenset[str] = frozenset({"__pycache__", ".git", ".pp"})


def _git_output(project_root: Path, args: list[str]) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout.strip() if proc.returncode == 0 else ""


def collect_file_hashes(project_root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    candidates: list[Path] = []
    for name in HASH_FILES:
        p = project_root / name
        if p.is_file():
            candidates.append(p)
    for root_name in HASH_ROOTS:
        root = project_root / root_name
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel_parts = p.relative_to(project_root).parts
            if any(part in EXCLUDE_PARTS for part in rel_parts):
                continue
            if p.suffix == ".pyc":
                continue
            candidates.append(p)
    for path in sorted(set(candidates)):
        rel = path.relative_to(project_root).as_posix()
        hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def write_report(
    project_root: Path,
    *,
    python_exe: Path,
    static_results: list[dict[str, Any]],
    unit_result: dict[str, Any],
) -> Path:
    all_static_ok = all(item["ok"] for item in static_results)
    ok = bool(all_static_ok and unit_result.get("ok"))
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "git_head": _git_output(project_root, ["rev-parse", "HEAD"]),
        "git_dirty": bool(_git_output(project_root, ["status", "--porcelain"])),
        "python": str(python_exe),
        "ok": ok,
        "static": static_results,
        "tests": {
            "ran": unit_result.get("ran", 0),
            "failures": unit_result.get("failures", 0),
            "errors": unit_result.get("errors", 0),
            "skipped": unit_result.get("skipped", 0),
            "ok": unit_result.get("ok", False),
        },
        "file_hashes": collect_file_hashes(project_root),
    }
    out_path = project_root / ".pp" / "gate" / "report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out_path
