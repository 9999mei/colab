#!/usr/bin/env python3
"""Single verification gate entry for the Colab GPU manager project.

Usage:
    python3 scripts/gate.py
    python3 scripts/gate.py --write-fixtures
    python3 scripts/gate.py --pattern test_catalog.py
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _find_colab_python() -> Path:
    colab_bin = shutil.which("colab")
    if not colab_bin:
        raise RuntimeError("`colab` executable not found on PATH; cannot locate colab venv Python")
    first_line = Path(colab_bin).read_text(encoding="utf-8", errors="replace").splitlines()[0]
    if not first_line.startswith("#!"):
        raise RuntimeError(f"`colab` ({colab_bin}) does not start with a shebang")
    shebang = first_line[2:].strip().split()
    exe = Path(shebang[0])
    if exe.name == "env" and len(shebang) >= 2:
        resolved = shutil.which(shebang[1])
        if not resolved:
            raise RuntimeError(f"cannot resolve env python from shebang: {first_line!r}")
        exe = Path(resolved)
    if not exe.is_file():
        raise RuntimeError(f"colab venv Python does not exist: {exe}")
    # Keep symlink path intact so Python locates the venv's pyvenv.cfg and site-packages.
    return exe


def _ensure_colab_venv(argv: list[str]) -> Path:
    venv_py = _find_colab_python()
    if "--_in-venv" not in argv:
        if Path(sys.executable) != venv_py:
            os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve()), "--_in-venv", *argv])
    return venv_py


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    venv_py = _ensure_colab_venv(raw_argv)

    parser = argparse.ArgumentParser(description="Project verification gate")
    parser.add_argument("--_in-venv", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--write-fixtures", action="store_true", help="Regenerate UI state fixtures")
    parser.add_argument("--pattern", default="test_*.py", help="Unit test filename pattern")
    args = parser.parse_args(raw_argv)

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    # Prevent scripts/ from shadowing scripts.gate package.
    scripts_dir = str(PROJECT_ROOT / "scripts")
    sys.path = [p for p in sys.path if p != scripts_dir]

    from scripts.gate import report, runner, static, ui_fixtures

    if args.write_fixtures:
        written = ui_fixtures.write_fixtures(PROJECT_ROOT)
        print(f"wrote {len(written)} fixtures under tests/fixtures/states/")
        return 0

    static_results = static.run_static_checks(PROJECT_ROOT)
    for item in static_results:
        status = "PASS" if item["ok"] else "FAIL"
        print(f"[static:{item['name']}] {status} - {item['detail']}")

    unit_result = runner.run_unit_tests(
        PROJECT_ROOT, python_exe=venv_py, pattern=args.pattern
    )
    if unit_result["output"]:
        for line in unit_result["output"].rstrip().splitlines():
            if not line.startswith("__GATE_UNIT_SUMMARY__="):
                print(line)
    print(
        f"[unit] {'PASS' if unit_result['ok'] else 'FAIL'} - "
        f"ran={unit_result['ran']} failures={unit_result['failures']} "
        f"errors={unit_result['errors']} skipped={unit_result['skipped']}"
    )

    report_path = report.write_report(
        PROJECT_ROOT,
        python_exe=venv_py,
        static_results=static_results,
        unit_result=unit_result,
    )
    all_ok = all(item["ok"] for item in static_results) and bool(unit_result["ok"])
    print(f"[gate] {'PASS' if all_ok else 'FAIL'} - report: {report_path}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
