"""The steps both local ComfyUI environments share: the zero-unit CPU one (scripts/gate/comfy_cpu.py) and the GPU one
generation runs on (scripts/local_comfy.py). Each lives in its own folder of the ignored .pp/ (a `Place`): a checkout
of the catalog runtime's pinned commit and a Python environment of the runtime's version. models.json is the one
source of the repo, commit, Python version, and packages.

Every step prints what it runs; a failing step stops with its command and the tail of its output. uv's cache, any
Python it downloads, and temporary files stay under .pp/ as well.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_OUTPUT_TAIL_LINES = 40


class SetupError(Exception):
    pass


@dataclass(frozen=True)
class Place:
    """One ComfyUI environment: its folder, and the name its printed steps carry."""

    root: Path
    tag: str

    @property
    def comfy_dir(self) -> Path:
        return self.root / "ComfyUI"

    @property
    def python(self) -> Path:
        return self.root / "venv" / "bin" / "python"


def _env(place: Place) -> dict[str, str]:
    tmp = PROJECT_ROOT / ".pp" / "tmp" / f"{place.root.name}-tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    return {
        **os.environ,
        "TMPDIR": str(tmp),
        "UV_CACHE_DIR": str(PROJECT_ROOT / ".pp" / "tmp" / "uv-cache"),
        "UV_PYTHON_INSTALL_DIR": str(place.root / "python"),
    }


def say(place: Place, text: str) -> None:
    print(f"[{place.tag}] {text}", flush=True)


def run(place: Place, step: str, argv: list[str], *, cwd: Path | None = None) -> str:
    """Run one step, printing its command first; its output when it succeeds, its tail and command when it fails."""
    say(place, f"{step}: {' '.join(argv)}")
    proc = subprocess.run(argv, cwd=cwd, env=_env(place), capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        output = (proc.stdout + proc.stderr).strip().splitlines()[-_OUTPUT_TAIL_LINES:]
        raise SetupError(
            f"步骤失败：{step}（退出码 {proc.returncode}）\n命令：{' '.join(argv)}\n输出：\n" + "\n".join(output)
        )
    return proc.stdout


def locate_uv(place: Place) -> str:
    script = PROJECT_ROOT / "scripts" / "colab_env.sh"
    found = run(place, "locate uv", ["bash", str(script), "uv"]).strip()
    if not found:
        raise SetupError(f"{script} uv 没有返回 uv 的路径")
    return found


def runtime(name: str | None):
    """The catalog's runtime `name`, or its only one."""
    from manager.catalog import load_catalog

    runtimes = load_catalog(PROJECT_ROOT / "models.json", PROJECT_ROOT).runtimes
    if name is not None:
        if name not in runtimes:
            raise SetupError(f"models.json 中没有运行时 {name!r}（现有：{', '.join(runtimes)}）")
        return runtimes[name]
    if len(runtimes) != 1:
        raise SetupError(f"models.json 有 {len(runtimes)} 个运行时（{', '.join(runtimes)}），请用 --runtime 指定")
    return next(iter(runtimes.values()))


def head(place: Place) -> str:
    """The commit the place's checkout is at (empty when it has none)."""
    return subprocess.run(
        ["git", "-C", str(place.comfy_dir), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    ).stdout.strip()


def checkout(place: Place, repo: str, ref: str) -> None:
    """The place's ComfyUI at the pinned commit; nothing is fetched when it already is."""
    target = place.comfy_dir
    target.mkdir(parents=True, exist_ok=True)
    if not (target / ".git").is_dir():
        run(place, "git init", ["git", "-c", "init.defaultBranch=main", "init", "-q", str(target)])
    if head(place) == ref:
        say(place, f"checkout: already at {ref}")
        return
    run(place, "git fetch", ["git", "-C", str(target), "fetch", "-q", "--depth", "1", repo, ref])
    run(place, "git checkout", ["git", "-C", str(target), "checkout", "-q", "--detach", "FETCH_HEAD"])


def ensure_venv(place: Place, uv: str, version: str) -> None:
    """The place's Python environment, of the runtime's Python version; one of another version is not replaced."""
    if place.python.is_file():
        have = run(
            place, "venv python version", [str(place.python), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"]
        ).strip()
        if have == version:
            say(place, f"venv: Python {have} present")
            return
        raise SetupError(f"{place.python.parent.parent} 是 Python {have}，运行时要求 {version}：删除该目录后重试")
    run(place, "create venv", [uv, "venv", "-q", "--python", version, str(place.python.parent.parent)])
