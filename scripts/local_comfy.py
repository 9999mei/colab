#!/usr/bin/env python3
"""The ComfyUI that 生成 runs on when it generates on this PC (the "本机" connection of the manager page).

It lives in the ignored .pp/comfy-local/ of the project, never in another ComfyUI install: a checkout of the commit
of the catalog's runtime, its own venv with that runtime's Python and its torch from the runtime's CUDA index (all
pinned in models.json), the bundled `colab_routers` custom nodes linked from this repository, and the model folders
of another ComfyUI (default ~/ComfyUI/models) shared read-only through an extra_model_paths.yaml. The bundled
workflows are not copied there: 生成 submits the graph itself.

    python3 scripts/local_comfy.py setup [--models DIR] [--runtime NAME]
    python3 scripts/local_comfy.py start [--port 8188]

`setup` can be run again at any time: it does only what is not done yet, and prints each command it runs. It never
writes into DIR; the yaml only points at it. `start` runs ComfyUI on 127.0.0.1 with its user, input, output, and temp
folders under .pp/comfy-local/ (the manager page reaches it at the address of its "本机" settings, and can start and
stop it: the layout, and how its process is recognised, are manager/local_runtime.py's).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from manager import local_runtime  # noqa: E402
from scripts.gate import comfy_env  # noqa: E402
from scripts.gate.comfy_env import SetupError  # noqa: E402

LOCAL_ROOT = local_runtime.layout(PROJECT_ROOT).root
PLACE = comfy_env.Place(LOCAL_ROOT, "local_comfy")
DEFAULT_MODELS = "~/ComfyUI/models"
DEFAULT_PORT = 8188
ROUTERS_SOURCE = PROJECT_ROOT / "comfy_assets" / "custom_nodes" / "colab_routers"
EXTRA_PATHS = local_runtime.Layout(LOCAL_ROOT).extra_paths
# What the venv was last built for: setup skips the installs while it still holds. It lives in the venv, so a
# venv that is removed or made again is installed again.
INSTALLED = LOCAL_ROOT / "venv" / ".colab-installed.json"
WORK_FOLDERS = local_runtime.WORK_FOLDERS
CUDA_CHECK = (
    "import sys, torch; ok = torch.cuda.is_available() and torch.cuda.device_count() >= 1; "
    "print('cuda_available=%s device=%s' % (torch.cuda.is_available(), torch.cuda.get_device_name(0) if ok else '-')); "
    "sys.exit(0 if ok else 1)"
)


def routers_link() -> Path:
    return PLACE.comfy_dir / "custom_nodes" / ROUTERS_SOURCE.name


def extra_model_paths_text(models_dir: Path) -> str:
    """ComfyUI's extra_model_paths.yaml for the model folders loaders read from (the catalog's TARGET_FOLDERS)."""
    from manager.catalog_comfy import TARGET_FOLDERS

    lines = [
        "# Written by scripts/local_comfy.py setup: the model folders of another ComfyUI, shared and never written to.",
        "colab_local:",
        f"    base_path: {json.dumps(str(models_dir), ensure_ascii=False)}",
        *[f"    {folder}: {folder}/" for folder in TARGET_FOLDERS],
    ]
    return "\n".join(lines) + "\n"


def start_command(port: int) -> list[str]:
    """What `start` runs (in the checkout): ComfyUI on this PC only, its folders under .pp/comfy-local/."""
    argv = [
        str(PLACE.python),
        "main.py",
        "--listen",
        "127.0.0.1",
        "--port",
        str(port),
        "--disable-auto-launch",
        "--extra-model-paths-config",
        str(EXTRA_PATHS),
    ]
    for folder in WORK_FOLDERS:
        argv += [f"--{folder}-directory", str(LOCAL_ROOT / folder)]
    return argv


def _link_routers() -> None:
    """custom_nodes/colab_routers -> the bundled package; a link elsewhere is corrected, anything else is left alone."""
    link = routers_link()
    link.parent.mkdir(parents=True, exist_ok=True)
    if link.is_symlink():
        if link.resolve() == ROUTERS_SOURCE.resolve():
            comfy_env.say(PLACE, f"custom node: {link} already links {ROUTERS_SOURCE}")
            return
        comfy_env.say(PLACE, f"custom node: {link} linked {os.readlink(link)}; linking {ROUTERS_SOURCE} instead")
        link.unlink()
    elif link.exists():
        raise SetupError(f"{link} 已存在且不是链接：不会覆盖它；删除后重试")
    comfy_env.say(PLACE, f"custom node: ln -s {ROUTERS_SOURCE} {link}")
    link.symlink_to(ROUTERS_SOURCE, target_is_directory=True)


def _write_extra_paths(models_dir: Path) -> None:
    text = extra_model_paths_text(models_dir)
    if EXTRA_PATHS.is_file() and EXTRA_PATHS.read_text(encoding="utf-8") == text:
        comfy_env.say(PLACE, f"model folders: {EXTRA_PATHS} already points at {models_dir}")
        return
    comfy_env.say(PLACE, f"model folders: write {EXTRA_PATHS} (base_path {models_dir})")
    EXTRA_PATHS.write_text(text, encoding="utf-8")


def _install(uv: str, runtime) -> None:
    """torch from the runtime's CUDA index, then ComfyUI's requirements and the runtime's extra packages, as the
    cloud VM installs them; skipped while the venv already holds what the runtime and requirements.txt ask for."""
    requirements = PLACE.comfy_dir / "requirements.txt"
    wanted = {
        "ref": runtime.ref,
        "python": runtime.python,
        "torch": {"index": runtime.torch_index, "packages": list(runtime.torch_packages)},
        "extra_packages": list(runtime.extra_packages),
        "requirements_sha256": hashlib.sha256(requirements.read_bytes()).hexdigest(),
    }
    if INSTALLED.is_file() and json.loads(INSTALLED.read_text(encoding="utf-8")) == wanted:
        comfy_env.say(PLACE, "packages: installed for this runtime already")
        return
    py = str(PLACE.python)
    comfy_env.run(
        PLACE, "install torch packages",
        [uv, "pip", "install", "-q", "--python", py, "--index-url", runtime.torch_index, *runtime.torch_packages],
    )
    comfy_env.run(
        PLACE, "install ComfyUI requirements and extra packages",
        [
            uv, "pip", "install", "-q", "--python", py, "--extra-index-url", runtime.torch_index,
            *runtime.torch_packages, "-r", str(requirements), *runtime.extra_packages,
        ],
    )
    INSTALLED.write_text(json.dumps(wanted, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def setup(models: str, runtime_name: str | None) -> None:
    models_dir = Path(models).expanduser().resolve()
    if not models_dir.is_dir():
        raise SetupError(f"模型目录不存在：{models_dir}（用 --models 指定另一个 ComfyUI 的 models 目录）")
    runtime = comfy_env.runtime(runtime_name)
    comfy_env.say(PLACE, f"runtime {runtime.name}: {runtime.repo} @ {runtime.ref}, Python {runtime.python}")
    uv = comfy_env.locate_uv(PLACE)
    comfy_env.checkout(PLACE, runtime.repo, runtime.ref)
    comfy_env.ensure_venv(PLACE, uv, runtime.python)
    _install(uv, runtime)
    comfy_env.run(PLACE, "check CUDA", [str(PLACE.python), "-c", CUDA_CHECK])
    _link_routers()
    _write_extra_paths(models_dir)
    for folder in WORK_FOLDERS:
        (LOCAL_ROOT / folder).mkdir(parents=True, exist_ok=True)
    comfy_env.say(PLACE, f"ready: start it with python3 scripts/local_comfy.py start (models from {models_dir})")


def start(port: int) -> None:
    """Run ComfyUI here, replacing this process, so Ctrl-C stops it."""
    if not local_runtime.Layout(LOCAL_ROOT).is_set_up():
        raise SetupError(f"本机 ComfyUI 还没有准备好（{LOCAL_ROOT}）：先运行 python3 scripts/local_comfy.py setup")
    for folder in WORK_FOLDERS:
        (LOCAL_ROOT / folder).mkdir(parents=True, exist_ok=True)
    argv = start_command(port)
    comfy_env.say(PLACE, f"start: {' '.join(argv)}")
    os.chdir(PLACE.comfy_dir)
    os.execv(argv[0], argv)


def _under_project_python() -> None:
    """`setup` reads models.json through the manager's own code, which needs the packages of the manager's
    interpreter (the one the colab CLI runs on); run again under it when this one lacks them."""
    try:
        import pydantic  # noqa: F401
    except ModuleNotFoundError:
        from scripts.gate.colab_python import colab_python

        python = colab_python(PROJECT_ROOT)
        print(f"[local_comfy] 当前解释器没有 pydantic，改用 {python} 重新运行", flush=True)
        os.execv(str(python), [str(python), str(Path(__file__).resolve()), *sys.argv[1:]])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="The ComfyUI that 生成 runs on when it generates on this PC.")
    sub = parser.add_subparsers(dest="command", required=True)
    setup_cmd = sub.add_parser("setup", help="check out the runtime's ComfyUI and build its environment under .pp/comfy-local")
    setup_cmd.add_argument("--models", default=DEFAULT_MODELS, help=f"the models folder to share (default: {DEFAULT_MODELS})")
    setup_cmd.add_argument("--runtime", help="runtime name in models.json (default: the only one)")
    start_cmd = sub.add_parser("start", help="run it on 127.0.0.1")
    start_cmd.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default: {DEFAULT_PORT})")
    args = parser.parse_args(argv)
    try:
        if args.command == "setup":
            _under_project_python()
            setup(args.models, args.runtime)
        else:
            start(args.port)
    except SetupError as exc:
        print(f"[local_comfy] FAIL - {exc}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
