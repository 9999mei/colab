"""Unit tests for scripts/local_comfy.py and the steps it shares with scripts/gate/comfy_cpu.py (scripts/gate/comfy_env.py),
with every command replaced by a recording stand-in: what runs, in which order, what is skipped when it is done already,
and what is written (and never written) where."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from manager import local_runtime
from manager.catalog_comfy import TARGET_FOLDERS
from scripts import local_comfy
from scripts.gate import comfy_cpu, comfy_env
from scripts.gate.comfy_env import SetupError
from tests.fixtures.catalog import PROJECT_ROOT


class _Machine:
    """What the commands would do: record each step, and make the files the next step looks for."""

    def __init__(self, place: comfy_env.Place, *, cuda: bool = True) -> None:
        self.place = place
        self.cuda = cuda
        self.steps: list[tuple[str, list[str]]] = []
        self.head = ""

    def run(self, place: comfy_env.Place, step: str, argv: list[str], *, cwd: Path | None = None) -> str:
        self.steps.append((step, argv))
        comfy = place.comfy_dir
        if step == "git init":
            (comfy / ".git").mkdir(parents=True)
        elif step == "git checkout":
            self.head = self.fetched
            (comfy / "custom_nodes").mkdir(parents=True, exist_ok=True)
            (comfy / "main.py").write_text("# ComfyUI", encoding="utf-8")
            (comfy / "requirements.txt").write_text("aiohttp\n", encoding="utf-8")
        elif step == "git fetch":
            self.fetched = argv[-1]
        elif step == "create venv":
            place.python.parent.mkdir(parents=True)
            place.python.write_text("", encoding="utf-8")
        elif step == "locate uv":
            return "/usr/bin/uv\n"
        elif step == "venv python version":
            return "3.14\n"
        elif step == "check CUDA":
            if not self.cuda:
                raise SetupError("步骤失败：check CUDA（退出码 1）")
            return "cuda_available=True device=NVIDIA GeForce RTX 3090\n"
        return ""

    def current_head(self, _place: comfy_env.Place) -> str:
        return self.head

    def names(self) -> list[str]:
        return [name for name, _ in self.steps]

    def argv(self, step: str) -> list[str]:
        return next(argv for name, argv in self.steps if name == step)


@contextlib.contextmanager
def _local_place(td: str):
    """scripts/local_comfy.py working in `td` instead of .pp/comfy-local, its commands replaced."""
    root = Path(td) / "comfy-local"
    place = comfy_env.Place(root, "local_comfy")
    machine = _Machine(place)
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(local_comfy, "LOCAL_ROOT", root))
        stack.enter_context(mock.patch.object(local_comfy, "PLACE", place))
        stack.enter_context(mock.patch.object(local_comfy, "EXTRA_PATHS", root / "extra_model_paths.yaml"))
        stack.enter_context(mock.patch.object(local_comfy, "INSTALLED", root / "venv" / ".colab-installed.json"))
        stack.enter_context(mock.patch.object(comfy_env, "run", machine.run))
        stack.enter_context(mock.patch.object(comfy_env, "head", machine.current_head))
        yield machine


def _models(td: str) -> Path:
    models = Path(td) / "models"
    (models / "vae").mkdir(parents=True)
    (models / "vae" / "x.safetensors").write_bytes(b"weights")
    return models


def _tree(path: Path) -> list[tuple[str, int, int]]:
    return sorted((str(p.relative_to(path)), p.stat().st_size, p.stat().st_mtime_ns) for p in path.rglob("*"))


class TestSetup(unittest.TestCase):
    def test_setup_builds_the_catalogs_runtime_and_prints_each_command(self) -> None:
        runtime = comfy_env.runtime(None)
        with tempfile.TemporaryDirectory() as td, _local_place(td) as machine:
            models = _models(td)
            before = _tree(models)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                local_comfy.setup(str(models), None)
            self.assertEqual(
                machine.names(),
                [
                    "locate uv", "git init", "git fetch", "git checkout", "create venv",
                    "install torch packages", "install ComfyUI requirements and extra packages", "check CUDA",
                ],
            )
            self.assertEqual(machine.argv("git fetch")[-2:], [runtime.repo, runtime.ref])  # the pinned commit, from models.json
            self.assertEqual(machine.argv("create venv")[-2], runtime.python)
            torch = machine.argv("install torch packages")
            self.assertEqual((torch[torch.index("--index-url") + 1], torch[torch.index("--index-url") + 2 :]), (runtime.torch_index, list(runtime.torch_packages)))  # the CUDA index, the pinned packages
            rest = machine.argv("install ComfyUI requirements and extra packages")
            self.assertEqual((rest[rest.index("--extra-index-url") + 1], rest[rest.index("-r") + 1]), (runtime.torch_index, str(local_comfy.PLACE.comfy_dir / "requirements.txt")))
            self.assertEqual(rest[rest.index("-r") + 2 :], list(runtime.extra_packages))
            printed = out.getvalue()
            self.assertIn(f"[local_comfy] runtime {runtime.name}", printed)
            self.assertIn("[local_comfy] custom node: ln -s", printed)
            self.assertIn("[local_comfy] model folders: write", printed)

            link = local_comfy.routers_link()
            self.assertEqual((link.is_symlink(), link.resolve()), (True, (PROJECT_ROOT / "comfy_assets" / "custom_nodes" / "colab_routers").resolve()))
            yaml = local_comfy.EXTRA_PATHS.read_text(encoding="utf-8")
            self.assertEqual(yaml, local_comfy.extra_model_paths_text(models.resolve()))
            for folder in ("user", "input", "output", "temp"):
                self.assertTrue((local_comfy.LOCAL_ROOT / folder).is_dir())
            self.assertEqual(_tree(models), before)  # the shared models folder is only pointed at

    def test_setup_again_does_only_what_is_not_done_yet(self) -> None:
        with tempfile.TemporaryDirectory() as td, _local_place(td) as machine:
            models = _models(td)
            with contextlib.redirect_stdout(io.StringIO()):
                local_comfy.setup(str(models), None)
                done = _tree(local_comfy.LOCAL_ROOT)
                machine.steps.clear()
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    local_comfy.setup(str(models), None)
            self.assertEqual(machine.names(), ["locate uv", "venv python version", "check CUDA"])  # no fetch, no venv, no install
            self.assertEqual(_tree(local_comfy.LOCAL_ROOT), done)  # nothing rewritten
            for said in ("checkout: already at", "venv: Python 3.14 present", "packages: installed for this runtime already", "already links", "already points at"):
                self.assertIn(said, out.getvalue())

            # a changed requirements.txt, or a venv that was removed, installs again
            (local_comfy.PLACE.comfy_dir / "requirements.txt").write_text("aiohttp\nnew-package\n", encoding="utf-8")
            machine.steps.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                local_comfy.setup(str(models), None)
            self.assertIn("install torch packages", machine.names())
            self.assertNotIn("create venv", machine.names())
            shutil.rmtree(local_comfy.PLACE.python.parent.parent)
            machine.steps.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                local_comfy.setup(str(models), None)
            self.assertEqual(
                machine.names()[:4],
                ["locate uv", "create venv", "install torch packages", "install ComfyUI requirements and extra packages"],
            )  # a new venv is installed into again

    def test_cuda_that_is_not_there_stops_setup_with_the_command(self) -> None:
        with tempfile.TemporaryDirectory() as td, _local_place(td) as machine:
            machine.cuda = False
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SetupError, "check CUDA"):
                local_comfy.setup(str(_models(td)), None)
            self.assertFalse(local_comfy.routers_link().exists())  # nothing after the failed step was done

    def test_the_models_folder_must_exist_and_the_yaml_names_the_folders_loaders_read(self) -> None:
        with tempfile.TemporaryDirectory() as td, _local_place(td) as machine:
            with self.assertRaisesRegex(SetupError, "模型目录不存在"):
                local_comfy.setup(str(Path(td) / "nope"), None)
            self.assertEqual(machine.steps, [])  # refused before any command
        odd = Path('/tmp/a b: "c" #d/models')
        text = local_comfy.extra_model_paths_text(odd)
        lines = text.splitlines()
        self.assertEqual(lines[1], "colab_local:")
        self.assertEqual(json.loads(lines[2].removeprefix("    base_path: ")), str(odd))  # quoted so any path is one value
        self.assertEqual(lines[3:], [f"    {folder}: {folder}/" for folder in TARGET_FOLDERS])
        self.assertIn("    diffusion_models: diffusion_models/", lines)
        self.assertIn("    text_encoders: text_encoders/", lines)

    def test_a_link_elsewhere_is_corrected_and_a_real_folder_is_left_alone(self) -> None:
        with tempfile.TemporaryDirectory() as td, _local_place(td):
            models = _models(td)
            with contextlib.redirect_stdout(io.StringIO()):
                local_comfy.setup(str(models), None)
                link = local_comfy.routers_link()
                link.unlink()
                link.symlink_to(Path(td), target_is_directory=True)  # pointed somewhere else
                local_comfy.setup(str(models), None)
                self.assertEqual(link.resolve(), local_comfy.ROUTERS_SOURCE.resolve())
                link.unlink()
                link.mkdir()  # a real folder: the user's own, not ours to replace
                (link / "keep.txt").write_text("mine", encoding="utf-8")
                with self.assertRaisesRegex(SetupError, "不是链接"):
                    local_comfy.setup(str(models), None)
            self.assertEqual((link / "keep.txt").read_text(encoding="utf-8"), "mine")


class TestStart(unittest.TestCase):
    def test_start_runs_comfyui_on_this_pc_only_with_its_folders_in_the_project(self) -> None:
        with tempfile.TemporaryDirectory() as td, _local_place(td):
            root = local_comfy.LOCAL_ROOT
            argv = local_comfy.start_command(8199)
            self.assertEqual(argv[:2], [str(local_comfy.PLACE.python), "main.py"])
            self.assertEqual(argv[argv.index("--listen") + 1], "127.0.0.1")  # never the network
            self.assertEqual(argv[argv.index("--port") + 1], "8199")
            self.assertIn("--disable-auto-launch", argv)
            self.assertEqual(argv[argv.index("--extra-model-paths-config") + 1], str(local_comfy.EXTRA_PATHS))
            for folder in ("user", "input", "output", "temp"):
                self.assertEqual(argv[argv.index(f"--{folder}-directory") + 1], str(root / folder))
            # setup builds the venv where the manager looks, and the manager recognises the process start runs
            layout = local_runtime.Layout(root)
            self.assertEqual(local_comfy.PLACE.python, layout.python)
            self.assertTrue(all(token in " ".join(argv) for token in layout.identity()), layout.identity())

            with mock.patch.object(os, "execv") as execv, mock.patch.object(os, "chdir") as chdir, self.assertRaisesRegex(SetupError, "scripts/local_comfy.py setup"):
                local_comfy.start(8199)  # not set up: nothing is started or created
            execv.assert_not_called()
            self.assertFalse(root.exists())

            for path in (local_comfy.PLACE.python, local_comfy.PLACE.comfy_dir / "main.py", local_comfy.EXTRA_PATHS):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("", encoding="utf-8")
            out = io.StringIO()
            with mock.patch.object(os, "execv") as execv, mock.patch.object(os, "chdir") as chdir, contextlib.redirect_stdout(out):
                local_comfy.start(8199)
            chdir.assert_called_once_with(local_comfy.PLACE.comfy_dir)
            execv.assert_called_once_with(argv[0], argv)  # the process becomes ComfyUI
            self.assertIn(f"[local_comfy] start: {' '.join(argv)}", out.getvalue())
            self.assertTrue(all((root / f).is_dir() for f in ("user", "input", "output", "temp")))  # ComfyUI needs them to exist


class TestEntryPoint(unittest.TestCase):
    def test_a_failure_is_reported_with_its_reason_and_a_nonzero_exit(self) -> None:
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as td, _local_place(td), contextlib.redirect_stderr(err):
            self.assertEqual(local_comfy.main(["setup", "--models", str(Path(td) / "nope")]), 1)
        self.assertIn("[local_comfy] FAIL - 模型目录不存在", err.getvalue())
        with tempfile.TemporaryDirectory() as td, _local_place(td), contextlib.redirect_stderr(err):
            self.assertEqual(local_comfy.main(["start"]), 1)
        self.assertIn("先运行 python3 scripts/local_comfy.py setup", err.getvalue())


class TestTheCpuEnvironment(unittest.TestCase):
    def test_the_cpu_environment_takes_the_same_steps_with_the_cpu_wheels(self) -> None:
        runtime = comfy_env.runtime(None)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "comfy-cpu"
            place = comfy_env.Place(root, "comfy_cpu")
            machine = _Machine(place)
            with contextlib.ExitStack() as stack:
                for name, value in (("COMFY_CPU_ROOT", root), ("PLACE", place)):
                    stack.enter_context(mock.patch.object(comfy_cpu, name, value))
                stack.enter_context(mock.patch.object(comfy_env, "run", machine.run))
                stack.enter_context(mock.patch.object(comfy_env, "head", machine.current_head))
                self.assertIn("本地 CPU ComfyUI 不存在", comfy_cpu.missing())
                with contextlib.redirect_stdout(io.StringIO()):
                    comfy_cpu.setup(None)
                self.assertIsNone(comfy_cpu.missing())
            self.assertEqual(
                machine.names(),
                ["locate uv", "git init", "git fetch", "git checkout", "create venv", "install torch packages",
                 "install ComfyUI requirements", "install extra packages", "start ComfyUI --cpu once"],
            )
            self.assertNotIn("--index-url", machine.argv("install torch packages"))  # PyPI has the CPU wheels
            self.assertEqual(machine.argv("git fetch")[-2:], [runtime.repo, runtime.ref])


if __name__ == "__main__":
    unittest.main()
