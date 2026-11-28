"""The one definition of the local CPU ComfyUI used by zero-unit real tests, and its setup.

Location (inside the ignored .pp/): `.pp/comfy-cpu/ComfyUI` is a checkout of the catalog runtime's
pinned commit, `.pp/comfy-cpu/venv` its Python environment. `setup` builds both from the runtime in
models.json, the one source of repo, commit, Python version, and packages (the steps it shares with the GPU
environment of scripts/local_comfy.py are in scripts/gate/comfy_env.py):

    PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 scripts/gate/comfy_cpu.py setup

Every step prints what it runs; a failing step stops setup with its command and output. uv's cache,
any Python it downloads, and temporary files stay under .pp/ as well.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.gate import comfy_env  # noqa: E402
from scripts.gate.comfy_env import SetupError  # noqa: E402

COMFY_CPU_ROOT = PROJECT_ROOT / ".pp" / "comfy-cpu"
PLACE = comfy_env.Place(COMFY_CPU_ROOT, "comfy_cpu")
SETUP_COMMAND = 'PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 scripts/gate/comfy_cpu.py setup'


def comfy_dir() -> Path:
    return PLACE.comfy_dir


def python() -> Path:
    return PLACE.python


def missing() -> str | None:
    """Why the local CPU ComfyUI cannot be used, with the command that builds it; None when ready."""
    if python().is_file() and (comfy_dir() / "main.py").is_file():
        return None
    return f"本地 CPU ComfyUI 不存在（{COMFY_CPU_ROOT}）：先在项目根目录运行 {SETUP_COMMAND}"


def setup(runtime_name: str | None) -> None:
    runtime = comfy_env.runtime(runtime_name)
    comfy_env.say(PLACE, f"runtime {runtime.name}: {runtime.repo} @ {runtime.ref}, Python {runtime.python}")
    uv = comfy_env.locate_uv(PLACE)
    comfy_env.checkout(PLACE, runtime.repo, runtime.ref)
    comfy_env.ensure_venv(PLACE, uv, runtime.python)
    py = str(python())
    # PyPI carries the CPU-capable wheels for this machine; the runtime's CUDA index is for the VM.
    comfy_env.run(PLACE, "install torch packages", [uv, "pip", "install", "-q", "--python", py, *runtime.torch_packages])
    comfy_env.run(
        PLACE,
        "install ComfyUI requirements",
        [uv, "pip", "install", "-q", "--python", py, "-r", str(comfy_dir() / "requirements.txt")],
    )
    if runtime.extra_packages:
        comfy_env.run(PLACE, "install extra packages", [uv, "pip", "install", "-q", "--python", py, *runtime.extra_packages])
    work = COMFY_CPU_ROOT / "check"
    for sub in ("user", "input", "output", "temp"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    comfy_env.run(
        PLACE,
        "start ComfyUI --cpu once",
        [
            py,
            "main.py",
            "--cpu",
            "--quick-test-for-ci",
            "--disable-auto-launch",
            "--user-directory",
            str(work / "user"),
            "--input-directory",
            str(work / "input"),
            "--output-directory",
            str(work / "output"),
            "--temp-directory",
            str(work / "temp"),
        ],
        cwd=comfy_dir(),
    )
    comfy_env.say(PLACE, f"ready: {comfy_dir()} with {python()}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local CPU ComfyUI for zero-unit real tests.")
    sub = parser.add_subparsers(dest="command", required=True)
    setup_cmd = sub.add_parser("setup", help="check out the runtime's ComfyUI and build its venv under .pp/comfy-cpu")
    setup_cmd.add_argument("--runtime", help="runtime name in models.json (default: the only one)")
    args = parser.parse_args(argv)
    try:
        setup(args.runtime)
    except SetupError as exc:
        print(f"[comfy_cpu] FAIL - {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
