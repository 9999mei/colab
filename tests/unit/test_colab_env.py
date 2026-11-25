"""Unit tests for scripts/colab_env.sh, the one place that locates uv, colab, and its interpreter."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.fixtures.shell_env import BASH, ShellEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
COLAB_ENV = PROJECT_ROOT / "scripts" / "colab_env.sh"


def _locate(env: ShellEnv, what: str, extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [BASH, str(COLAB_ENV), what],
        env=env.env(extra),
        capture_output=True,
        text=True,
        timeout=10,
    )


class TestColabEnv(unittest.TestCase):
    def test_colab_on_path_wins_and_interpreter_comes_from_its_shebang(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            env.set_colab_python(sys.executable)
            on_path = env.add_colab()
            env.add_uv()
            env.add_colab(env.home / ".local" / "bin")  # second copy in uv's tool dir must lose

            res = _locate(env, "colab-bin")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), str(on_path))
            self.assertEqual(env.calls_of("uv"), [], "PATH hit must not ask uv")

            py = _locate(env, "python")
            self.assertEqual(py.returncode, 0, py.stderr)
            self.assertEqual(py.stdout.strip(), sys.executable)

    def test_colab_found_in_uv_tool_dir_when_not_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            env.set_colab_python(sys.executable)
            env.add_uv()
            installed = env.add_colab(env.home / ".local" / "bin")

            res = _locate(env, "colab-bin")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), str(installed))
            self.assertIn("uv tool dir --bin", env.calls())

            custom = Path(td) / "tools"
            moved = env.add_colab(custom)
            installed.unlink()
            res2 = _locate(env, "colab-bin", {"UV_TOOL_BIN_DIR": str(custom)})
            self.assertEqual(res2.stdout.strip(), str(moved), res2.stderr)

    def test_uv_found_in_installer_dir_when_not_on_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            self.assertEqual(_locate(env, "uv").returncode, 1)

            default_dir = env.add_uv(env.home / ".local" / "bin")
            self.assertEqual(_locate(env, "uv").stdout.strip(), str(default_dir))

            custom = Path(td) / "uv-home"
            custom_uv = env.add_uv(custom)
            res = _locate(env, "uv", {"UV_INSTALL_DIR": str(custom)})
            self.assertEqual(res.stdout.strip(), str(custom_uv), res.stderr)

    def test_env_shebang_resolves_on_path_and_override_wins(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            fake_py = env.stand_in("python3.99", "exit 0\n")
            env.set_colab_python("/usr/bin/env python3.99")
            env.add_colab()

            res = _locate(env, "python")
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertEqual(res.stdout.strip(), str(fake_py))

            forced = _locate(env, "python", {"COLAB_MANAGER_PYTHON": "/opt/forced/python"})
            self.assertEqual(forced.stdout.strip(), "/opt/forced/python")

    def test_missing_colab_and_bad_shebang_fail_loudly(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            env.add_uv()
            missing = _locate(env, "python")
            self.assertEqual(missing.returncode, 1)
            self.assertIn("缺少 colab 命令", missing.stderr)
            self.assertIn("uv tool install google-colab-cli", missing.stderr)

            (env.bin / "colab").write_text("not a shebang\n", encoding="utf-8")
            (env.bin / "colab").chmod(0o755)
            bad = _locate(env, "python")
            self.assertEqual(bad.returncode, 1)
            self.assertIn("首行不是 shebang", bad.stderr)

            usage = _locate(env, "nonsense")
            self.assertEqual(usage.returncode, 1)
            self.assertIn("用法", usage.stderr)


if __name__ == "__main__":
    unittest.main()
