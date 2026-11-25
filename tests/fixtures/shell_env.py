"""The one environment for every bash-level test (qwen.sh, scripts/*.sh).

PATH holds only stand-ins (``bin/``) and an allowlist of system tools symlinked into ``sys/``,
so no real ``uv``, ``colab``, ``curl``, or ``ssh-keygen`` can run; HOME is a temporary directory.
Stand-ins append one line per call to ``calls.log``.
"""

from __future__ import annotations

import os
import shutil
import stat
from pathlib import Path

BASH = "/bin/bash"  # macOS ships bash 3.2 here; qwen.sh must run on it.

_SYSTEM_DIRS = "/usr/bin:/bin:/usr/sbin:/sbin"
SYSTEM_TOOLS: tuple[str, ...] = (
    "bash", "sh", "env", "head", "tail", "tr", "sed", "grep", "cat", "mkdir", "rm", "mv", "cp",
    "ln", "chmod", "touch", "seq", "sleep", "nohup", "uname", "dirname", "basename", "ps",
    "wc", "cut", "sort", "date", "rmdir", "ls", "id", "readlink", "awk",
)
UV_INSTALLER_URL = "https://astral.sh/uv/install.sh"


def _write_exec(path: Path, content: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _q(value: object) -> str:
    """Single-quote a value for embedding in a generated shell script."""
    return "'" + str(value).replace("'", "'\"'\"'") + "'"


class ShellEnv:
    """Temporary HOME + restricted PATH of stand-ins for one bash-level test."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.home = self.root / "home"
        self.bin = self.root / "bin"
        self.sys = self.root / "sys"
        self.log = self.root / "calls.log"
        self._templates = self.root / "templates"
        for d in (self.home, self.bin, self.sys, self._templates):
            d.mkdir(parents=True, exist_ok=True)
        self.log.write_text("", encoding="utf-8")
        for name in SYSTEM_TOOLS:
            real = shutil.which(name, path=_SYSTEM_DIRS)
            if real is None:
                raise RuntimeError(f"system tool {name!r} not found in {_SYSTEM_DIRS}")
            (self.sys / name).symlink_to(real)
        self._real_curl = shutil.which("curl", path=_SYSTEM_DIRS)
        if self._real_curl is None:
            raise RuntimeError(f"system curl not found in {_SYSTEM_DIRS}")
        self._write_uv_template()
        self._write_installer()
        self._write_curl()
        self._write_ssh_keygen()
        for opener in ("open", "xdg-open"):
            self.stand_in(opener, f'echo "{opener} $*" >> {_q(self.log)}\n')
        self.colab_python: str | None = None

    # ---------- stand-ins ----------

    def stand_in(self, name: str, body: str, directory: Path | None = None) -> Path:
        """Write a bash stand-in executable `name` (default: on PATH in bin/)."""
        return _write_exec((directory or self.bin) / name, "#!/bin/bash\n" + body)

    def _write_uv_template(self) -> None:
        log = _q(self.log)
        colab_template = _q(self._templates / "colab")
        body = f"""echo "uv $*" >> {log}
tool_bin="${{UV_TOOL_BIN_DIR:-${{XDG_BIN_HOME:-$HOME/.local/bin}}}}"
case "$1 $2" in
  "tool dir")
    if [ "$3" = "--bin" ]; then echo "$tool_bin"; else echo "$HOME/.local/share/uv/tools"; fi ;;
  "tool install")
    [ "$3" = "google-colab-cli" ] || {{ echo "fake uv: unexpected package $3" >&2; exit 2; }}
    mkdir -p "$tool_bin" && cp {colab_template} "$tool_bin/colab" && chmod +x "$tool_bin/colab" ;;
  *) echo "fake uv: unsupported: $*" >&2; exit 2 ;;
esac
"""
        _write_exec(self._templates / "uv", "#!/bin/bash\n" + body)

    def _write_installer(self) -> None:
        log = _q(self.log)
        uv_template = _q(self._templates / "uv")
        script = f"""echo "uv-installer UV_NO_MODIFY_PATH=${{UV_NO_MODIFY_PATH:-}}" >> {log}
dest="${{UV_INSTALL_DIR:-${{XDG_BIN_HOME:-$HOME/.local/bin}}}}"
mkdir -p "$dest" && cp {uv_template} "$dest/uv" && chmod +x "$dest/uv"
"""
        (self._templates / "uv-install.sh").write_text(script, encoding="utf-8")

    def _write_curl(self) -> None:
        log = _q(self.log)
        body = f"""echo "curl $*" >> {log}
for a in "$@"; do
  case "$a" in
    http://127.0.0.1:*) exec {_q(self._real_curl)} "$@" ;;
    {UV_INSTALLER_URL}) cat {_q(self._templates / "uv-install.sh")}; exit 0 ;;
  esac
done
echo "fake curl: refusing $*" >&2
exit 7
"""
        self.stand_in("curl", body)

    def _write_ssh_keygen(self) -> None:
        log = _q(self.log)
        body = f"""echo "ssh-keygen $*" >> {log}
f=""
while [ $# -gt 0 ]; do case "$1" in -f) f="$2"; shift 2 ;; *) shift ;; esac; done
[ -n "$f" ] || {{ echo "fake ssh-keygen: no -f" >&2; exit 2; }}
[ -e "$f" ] && {{ echo "fake ssh-keygen: $f exists" >&2; exit 1; }}
echo FAKE-ED25519 > "$f" && echo FAKE-ED25519-PUB > "$f.pub"
"""
        self.stand_in("ssh-keygen", body)

    def add_uv(self, directory: Path | None = None) -> Path:
        """Put the uv stand-in on PATH (default) or into `directory`."""
        target = (directory or self.bin) / "uv"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self._templates / "uv", target)
        return target

    def set_colab_python(self, python: str) -> None:
        """Interpreter named by the shebang of every colab stand-in (installed or pre-placed)."""
        self.colab_python = python
        _write_exec(self._templates / "colab", f"#!{python}\nprint('fake colab')\n")

    def add_colab(self, directory: Path | None = None) -> Path:
        if self.colab_python is None:
            raise RuntimeError("call set_colab_python() first")
        target = (directory or self.bin) / "colab"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self._templates / "colab", target)
        return target

    def add_ssh_key(self, content: str = "EXISTING-KEY\n") -> Path:
        key = self.home / ".ssh" / "id_ed25519"
        key.parent.mkdir(parents=True, exist_ok=True)
        key.write_text(content, encoding="utf-8")
        return key

    def all_present(self, python: str) -> None:
        """uv on PATH, colab on PATH with `python` in its shebang, and an existing key."""
        self.set_colab_python(python)
        self.add_uv()
        self.add_colab()
        self.add_ssh_key()

    # ---------- environment ----------

    def env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {
            "HOME": str(self.home),
            "PATH": f"{self.bin}:{self.sys}",
            "XDG_CONFIG_HOME": str(self.home / ".config"),
            "XDG_CACHE_HOME": str(self.home / ".cache"),
            "TMPDIR": os.environ.get("TMPDIR", str(self.root)),
            "COLAB_MANAGER_NO_OPEN": "1",
        }
        if extra:
            env.update(extra)
        return {k: v for k, v in env.items() if v is not None}

    def calls(self) -> list[str]:
        return [ln for ln in self.log.read_text(encoding="utf-8").splitlines() if ln]

    def calls_of(self, tool: str) -> list[str]:
        return [ln for ln in self.calls() if ln.split(" ", 1)[0] == tool]
