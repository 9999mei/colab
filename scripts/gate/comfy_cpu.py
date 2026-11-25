"""The one definition of the local CPU ComfyUI used by zero-unit real tests, and its setup.

Location (inside the ignored .pp/): `.pp/comfy-cpu/ComfyUI` is a checkout of the catalog runtime's
pinned commit, `.pp/comfy-cpu/venv` its Python environment. `setup` builds both from the runtime in
models.json, the one source of repo, commit, Python version, and packages:

    PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 scripts/gate/comfy_cpu.py setup

Every step prints what it runs; a failing step stops setup with its command and output. uv's cache,
any Python it downloads, and temporary files stay under .pp/ as well.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

COMFY_CPU_ROOT = PROJECT_ROOT / ".pp" / "comfy-cpu"
SETUP_COMMAND = 'PATH="$PWD/.pp/tmp/venv/bin:$PATH" python3 scripts/gate/comfy_cpu.py setup'
_OUTPUT_TAIL_LINES = 40


def comfy_dir() -> Path:
    return COMFY_CPU_ROOT / "ComfyUI"


def python() -> Path:
    return COMFY_CPU_ROOT / "venv" / "bin" / "python"


def missing() -> str | None:
    """Why the local CPU ComfyUI cannot be used, with the command that builds it; None when ready."""
    if python().is_file() and (comfy_dir() / "main.py").is_file():
        return None
    return f"本地 CPU ComfyUI 不存在（{COMFY_CPU_ROOT}）：先在项目根目录运行 {SETUP_COMMAND}"


class SetupError(Exception):
    pass


def _env() -> dict[str, str]:
    tmp = PROJECT_ROOT / ".pp" / "tmp" / "comfy-cpu-tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    return {
        **os.environ,
        "TMPDIR": str(tmp),
        "UV_CACHE_DIR": str(PROJECT_ROOT / ".pp" / "tmp" / "uv-cache"),
        "UV_PYTHON_INSTALL_DIR": str(COMFY_CPU_ROOT / "python"),
    }


def _run(step: str, argv: list[str], *, cwd: Path | None = None) -> str:
    print(f"[comfy_cpu] {step}: {' '.join(argv)}", flush=True)
    proc = subprocess.run(argv, cwd=cwd, env=_env(), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        output = (proc.stdout + proc.stderr).strip().splitlines()[-_OUTPUT_TAIL_LINES:]
        raise SetupError(
            f"步骤失败：{step}（退出码 {proc.returncode}）\n命令：{' '.join(argv)}\n输出：\n" + "\n".join(output)
        )
    return proc.stdout


def _uv() -> str:
    script = PROJECT_ROOT / "scripts" / "colab_env.sh"
    found = _run("locate uv", ["bash", str(script), "uv"]).strip()
    if not found:
        raise SetupError(f"{script} uv 没有返回 uv 的路径")
    return found


def _runtime(name: str | None):
    from manager.catalog import load_catalog

    runtimes = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT).runtimes
    if name is not None:
        if name not in runtimes:
            raise SetupError(f"models.json 中没有运行时 {name!r}（现有：{', '.join(runtimes)}）")
        return runtimes[name]
    if len(runtimes) != 1:
        raise SetupError(f"models.json 有 {len(runtimes)} 个运行时（{', '.join(runtimes)}），请用 --runtime 指定")
    return next(iter(runtimes.values()))


def _checkout(repo: str, ref: str) -> None:
    target = comfy_dir()
    target.mkdir(parents=True, exist_ok=True)
    if not (target / ".git").is_dir():
        _run("git init", ["git", "-c", "init.defaultBranch=main", "init", "-q", str(target)])
    head = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()
    if head == ref:
        print(f"[comfy_cpu] checkout: already at {ref}", flush=True)
        return
    _run("git fetch", ["git", "-C", str(target), "fetch", "-q", "--depth", "1", repo, ref])
    _run("git checkout", ["git", "-C", str(target), "checkout", "-q", "--detach", "FETCH_HEAD"])


def _venv(uv: str, version: str) -> None:
    if python().is_file():
        have = _run(
            "venv python version",
            [str(python()), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
        ).strip()
        if have == version:
            print(f"[comfy_cpu] venv: Python {have} present", flush=True)
            return
        raise SetupError(f"{python().parent.parent} 是 Python {have}，运行时要求 {version}：删除该目录后重试")
    _run("create venv", [uv, "venv", "-q", "--python", version, str(python().parent.parent)])


def setup(runtime_name: str | None) -> None:
    runtime = _runtime(runtime_name)
    print(f"[comfy_cpu] runtime {runtime.name}: {runtime.repo} @ {runtime.ref}, Python {runtime.python}", flush=True)
    uv = _uv()
    _checkout(runtime.repo, runtime.ref)
    _venv(uv, runtime.python)
    py = str(python())
    # PyPI carries the CPU-capable wheels for this machine; the runtime's CUDA index is for the VM.
    _run("install torch packages", [uv, "pip", "install", "-q", "--python", py, *runtime.torch_packages])
    _run(
        "install ComfyUI requirements",
        [uv, "pip", "install", "-q", "--python", py, "-r", str(comfy_dir() / "requirements.txt")],
    )
    if runtime.extra_packages:
        _run("install extra packages", [uv, "pip", "install", "-q", "--python", py, *runtime.extra_packages])
    work = COMFY_CPU_ROOT / "check"
    for sub in ("user", "input", "output", "temp"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    _run(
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
    print(f"[comfy_cpu] ready: {comfy_dir()} with {python()}", flush=True)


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
