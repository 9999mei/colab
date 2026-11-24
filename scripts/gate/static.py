"""Static checks and AST guards for the verification gate."""

from __future__ import annotations

import ast
import compileall
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scripts.gate import ui_fixtures

COLAB_CLI_ALLOWED: frozenset[str] = frozenset({"manager/colab_lib.py"})
SCAN_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {".git", ".pp", "__pycache__", ".venv", "venv", "node_modules"}
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def check_compileall(project_root: Path, dirs: list[str]) -> CheckResult:
    """Compile all Python files in the given directories; missing dir fails loudly."""
    if not dirs:
        return CheckResult("compileall", False, "no target directories provided")
    missing = [d for d in dirs if not (project_root / d).is_dir()]
    if missing:
        return CheckResult("compileall", False, f"missing directories: {missing}")
    failed: list[str] = []
    for rel in dirs:
        ok = compileall.compile_dir(
            str(project_root / rel), quiet=2, force=False, legacy=False
        )
        if not ok:
            failed.append(rel)
    if failed:
        return CheckResult("compileall", False, f"syntax error in: {failed}")
    return CheckResult("compileall", True, f"compiled: {', '.join(dirs)}")


def check_node_js(project_root: Path) -> CheckResult:
    """Run `node --check` on every `.js` file under `manager/web/` when present."""
    web_dir = project_root / "manager" / "web"
    js_files = sorted(web_dir.rglob("*.js")) if web_dir.is_dir() else []
    if not js_files:
        return CheckResult("node_check", True, "skipped (no manager/web/*.js yet)")
    errors: list[str] = []
    for path in js_files:
        proc = subprocess.run(
            ["node", "--check", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            rel = path.relative_to(project_root).as_posix()
            msg = (proc.stderr or proc.stdout).strip()
            errors.append(f"{rel}: {msg}")
    if errors:
        return CheckResult("node_check", False, "; ".join(errors))
    checked = [p.relative_to(project_root).as_posix() for p in js_files]
    return CheckResult("node_check", True, f"ok: {', '.join(checked)}")


def check_bash_qwen(project_root: Path) -> CheckResult:
    """Run `bash -n qwen.sh`."""
    script = project_root / "qwen.sh"
    if not script.is_file():
        return CheckResult("bash_n", False, "qwen.sh not found")
    proc = subprocess.run(
        ["bash", "-n", str(script)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return CheckResult("bash_n", False, (proc.stderr or proc.stdout).strip())
    return CheckResult("bash_n", True, "qwen.sh syntax ok")


def _is_colab_cli_name(name: str | None) -> bool:
    return bool(name and (name == "colab_cli" or name.startswith("colab_cli.")))


def _find_colab_cli_imports(tree: ast.AST) -> list[tuple[int, str]]:
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _is_colab_cli_name(alias.name):
                    hits.append((node.lineno, f"import {alias.name}"))
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and _is_colab_cli_name(node.module):
                hits.append((node.lineno, f"from {node.module} import ..."))
        elif isinstance(node, ast.Call):
            # Catch importlib.import_module("colab_cli...") and __import__("colab_cli...")
            func = node.func
            fn_name = (
                func.id
                if isinstance(func, ast.Name)
                else (func.attr if isinstance(func, ast.Attribute) else None)
            )
            if fn_name in {"import_module", "__import__"} and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if _is_colab_cli_name(arg0.value):
                        hits.append((node.lineno, f"{fn_name}({arg0.value!r})"))
    return hits


def check_colab_cli_boundary(
    project_root: Path, *, allowed: frozenset[str] = COLAB_CLI_ALLOWED
) -> CheckResult:
    """AST guard: only `manager/colab_lib.py` may import `colab_cli` across the repo."""
    if not project_root.is_dir():
        return CheckResult("colab_cli_ast", False, f"root does not exist: {project_root}")
    violations: list[str] = []
    scanned = 0
    for path in sorted(project_root.rglob("*.py")):
        rel_parts = path.relative_to(project_root).parts
        if any(part in SCAN_EXCLUDE_DIRS for part in rel_parts):
            continue
        rel = path.relative_to(project_root).as_posix()
        scanned += 1
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            violations.append(f"{rel}:{exc.lineno}: SyntaxError: {exc.msg}")
            continue
        if rel in allowed:
            continue
        for lineno, desc in _find_colab_cli_imports(tree):
            violations.append(f"{rel}:{lineno}: forbidden {desc}")
    if scanned == 0:
        return CheckResult("colab_cli_ast", False, "no python files scanned")
    if violations:
        return CheckResult("colab_cli_ast", False, "; ".join(violations))
    return CheckResult("colab_cli_ast", True, f"scanned {scanned} files, 0 violations")


def check_ui_fixtures(project_root: Path) -> CheckResult:
    """Verify tests/fixtures/states/*.json match freshly generated contract fixtures."""
    errors = ui_fixtures.verify_fixtures(project_root)
    if errors:
        return CheckResult("ui_fixtures", False, "; ".join(errors))
    count = len(ui_fixtures.build_all_fixtures())
    return CheckResult("ui_fixtures", True, f"{count} fixtures match StateView contract")


def run_static_checks(project_root: Path) -> list[dict[str, Any]]:
    """Run all static checks and return JSON-serializable results."""
    compile_dirs = ["manager", "scripts"]
    for optional_dir in ("agent", "comfy_assets", "clients"):
        if (project_root / optional_dir).is_dir():
            compile_dirs.append(optional_dir)
    results = [
        check_compileall(project_root, compile_dirs),
        check_node_js(project_root),
        check_bash_qwen(project_root),
        check_colab_cli_boundary(project_root),
        check_ui_fixtures(project_root),
    ]
    return [{"name": r.name, "ok": r.ok, "detail": r.detail} for r in results]
