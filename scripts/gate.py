#!/usr/bin/env python3
"""Single verification gate entry for the Colab GPU manager project.

Usage:
    python3 scripts/gate.py
    python3 scripts/gate.py --write-fixtures
    python3 scripts/gate.py --pattern test_catalog.py
    python3 scripts/gate.py --linux [--pattern ...]   run the same gate inside a Linux container
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Make `scripts.gate` importable and keep scripts/ itself from shadowing that package.
_SCRIPTS_DIR = str(PROJECT_ROOT / "scripts")
sys.path = [p for p in sys.path if p != _SCRIPTS_DIR]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.gate.colab_python import colab_python  # noqa: E402

LINUX_IMAGE = "colab-manager-gate:latest"
LINUX_DOCKERFILE = PROJECT_ROOT / "scripts" / "gate" / "linux.Dockerfile"


def run_in_linux_container(argv: list[str]) -> int:
    """Build the Linux gate image and run this gate in it with the repository mounted."""
    build = subprocess.run(
        ["docker", "build", "-t", LINUX_IMAGE, "-f", str(LINUX_DOCKERFILE), str(LINUX_DOCKERFILE.parent)],
        check=False,
    )
    if build.returncode != 0:
        print(f"[gate:linux] FAIL - docker build exited {build.returncode}", flush=True)
        return build.returncode or 1
    inner = [a for a in argv if a != "--linux"]
    # The gate's own directory (.pp/gate: temp dirs, HOME, report) lives on a container tmpfs:
    # Docker Desktop bind mounts do not enforce flock(2) across descriptors, which the lock tests
    # need, and the Linux run must not overwrite the host run's .pp/gate. The output above is the record.
    run = subprocess.run(
        ["docker", "run", "--rm", "-v", f"{PROJECT_ROOT}:/src", "--tmpfs", "/src/.pp/gate:rw,exec,size=2g",
         "-w", "/src", LINUX_IMAGE, "python3", "scripts/gate.py", *inner],
        check=False,
    )
    return run.returncode


def _ensure_colab_venv(argv: list[str]) -> Path:
    venv_py = colab_python(PROJECT_ROOT)
    if "--_in-venv" not in argv:
        if Path(sys.executable) != venv_py:
            os.execv(str(venv_py), [str(venv_py), str(Path(__file__).resolve()), "--_in-venv", *argv])
    return venv_py


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--linux" in raw_argv:
        return run_in_linux_container(raw_argv)
    venv_py = _ensure_colab_venv(raw_argv)

    parser = argparse.ArgumentParser(description="Project verification gate")
    parser.add_argument("--_in-venv", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--write-fixtures", action="store_true", help="Regenerate UI state fixtures")
    parser.add_argument("--pattern", default="test_*.py", help="Unit test filename pattern")
    parser.add_argument("--linux", action="store_true", help="Run the gate inside a Linux container")
    args = parser.parse_args(raw_argv)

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
    home_check = unit_result["gate_home"]
    print(f"[post:gate_home] {'PASS' if home_check['ok'] else 'FAIL'} - {home_check['detail']}")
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
