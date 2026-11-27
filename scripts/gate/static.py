"""Static checks and AST guards for the verification gate."""

from __future__ import annotations

import ast
import compileall
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from manager.colab_cmd import classify_new_error, new_error_evidence, ssh_slot_busy
from scripts.gate import colab_new_outputs, ui_fixtures

COLAB_CLI_ALLOWED: frozenset[str] = frozenset({"manager/colab_lib.py"})
SCAN_EXCLUDE_DIRS: frozenset[str] = frozenset(
    {".git", ".pp", "__pycache__", ".venv", "venv", "node_modules"}
)


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    detail: str


def project_files(project_root: Path, suffix: str) -> list[Path]:
    """Project files with `suffix`, sorted; excluded directories are never entered (`.pp` holds venvs
    and the local ComfyUI checkout)."""
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(project_root):
        dirnames[:] = [d for d in dirnames if d not in SCAN_EXCLUDE_DIRS]
        found.extend(Path(dirpath) / name for name in filenames if name.endswith(suffix))
    return sorted(found)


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


# The shell scripts run on the user's machine, where macOS ships bash 3.2 as /bin/bash; parse them
# with the system bash, never a newer one found on PATH.
SYSTEM_BASH = "/bin/bash"


def check_bash_syntax(project_root: Path) -> CheckResult:
    """Run `/bin/bash -n` on every shell script in the project."""
    scripts = project_files(project_root, ".sh")
    if not scripts:
        return CheckResult("bash_n", False, "no *.sh found (qwen.sh is expected)")
    errors: list[str] = []
    for path in scripts:
        proc = subprocess.run(
            [SYSTEM_BASH, "-n", str(path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            errors.append((proc.stderr or proc.stdout).strip())
    if errors:
        return CheckResult("bash_n", False, "; ".join(errors))
    checked = [p.relative_to(project_root).as_posix() for p in scripts]
    return CheckResult("bash_n", True, f"{SYSTEM_BASH} -n ok: {', '.join(checked)}")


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
    for path in project_files(project_root, ".py"):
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
    """Verify tests/fixtures/{states,catalog,generate}/*.json match freshly generated contract fixtures."""
    errors, counts = ui_fixtures.verify_fixtures(project_root)
    if errors:
        return CheckResult("ui_fixtures", False, "; ".join(errors))
    summary = ", ".join(f"{n} {folder}" for folder, n in counts.items())
    return CheckResult("ui_fixtures", True, f"fixtures match the contract ({summary})")


def _decided(recording: str) -> tuple[int, str, str]:
    """What manager/colab_cmd.py decides from one recording: (exit code, kind, evidence)."""
    rc, output = colab_new_outputs.split_recording(recording)
    return rc, classify_new_error(rc, output).value, new_error_evidence(output) if rc else ""


def _ssh_decided(recording: str) -> tuple[int, bool]:
    """What manager/colab_cmd.py decides from one SSH recording: (exit code, whether the session is taken)."""
    rc, output = colab_new_outputs.split_recording(recording)
    return rc, ssh_slot_busy(output)


def check_colab_new_recordings(project_root: Path) -> CheckResult:
    """Re-record every `colab new` case and every SSH case with the installed CLI and compare what the readers
    decide from (`colab new`: exit code, kind, evidence; SSH: exit code, session taken) with tests/fixtures/colab_new,
    so a CLI upgrade cannot leave the readers and their tests on outputs the CLI no longer prints. The full texts
    are not compared: they differ between runs and platforms (local ports, object addresses, errno numbers,
    library line numbers)."""
    out_dir = colab_new_outputs.OUT_DIR
    expected = sorted([*colab_new_outputs.CASES, colab_new_outputs.RICH_PREFIX_CASE, *colab_new_outputs.SSH_CASES])
    stored = sorted(p.stem for p in out_dir.glob("*.txt"))
    regenerate = f"regenerate: {colab_new_outputs.REGENERATE}"
    if stored != expected:
        return CheckResult("colab_new_outputs", False, f"recorded cases {stored} are not the recorder's {expected}; {regenerate}")
    tmp_root = project_root / ".pp" / "gate" / "colab_new"
    with ThreadPoolExecutor(max_workers=8) as pool:
        fresh = dict(zip(colab_new_outputs.CASES, pool.map(
            lambda case: colab_new_outputs.record(case, tmp_root=tmp_root), colab_new_outputs.CASES
        )))
        fresh_ssh = dict(zip(colab_new_outputs.SSH_CASES, pool.map(
            lambda case: colab_new_outputs.record_ssh(case, tmp_root=tmp_root), colab_new_outputs.SSH_CASES
        )))
    differ = []
    for case, text in fresh.items():
        was, now = _decided((out_dir / f"{case}.txt").read_text(encoding="utf-8")), _decided(text)
        if was != now:
            differ.append(f"{case}: recorded {was}, installed CLI {now}")
    for case, text in fresh_ssh.items():
        was_ssh, now_ssh = _ssh_decided((out_dir / f"{case}.txt").read_text(encoding="utf-8")), _ssh_decided(text)
        if was_ssh != now_ssh:
            differ.append(f"{case}: recorded {was_ssh}, installed CLI {now_ssh}")
    if differ:
        return CheckResult("colab_new_outputs", False, "; ".join(differ) + f"; {regenerate}")
    return CheckResult(
        "colab_new_outputs", True,
        f"{len(fresh)} cases and {len(fresh_ssh)} SSH cases re-recorded; what the readers decide from matches",
    )


def run_static_checks(project_root: Path) -> list[dict[str, Any]]:
    """Run all static checks and return JSON-serializable results."""
    compile_dirs = ["manager", "scripts"]
    for optional_dir in ("agent", "comfy_assets", "clients"):
        if (project_root / optional_dir).is_dir():
            compile_dirs.append(optional_dir)
    results = [
        check_compileall(project_root, compile_dirs),
        check_node_js(project_root),
        check_bash_syntax(project_root),
        check_colab_cli_boundary(project_root),
        check_ui_fixtures(project_root),
        check_colab_new_recordings(project_root),
    ]
    return [{"name": r.name, "ok": r.ok, "detail": r.detail} for r in results]
