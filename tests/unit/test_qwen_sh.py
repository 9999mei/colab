"""Unit tests for qwen.sh. Every case runs through tests/fixtures/shell_env.py: stand-in tools only,
temporary HOME, macOS-shipped /bin/bash; nothing real is installed and no key is generated."""

from __future__ import annotations

import http.server
import json
import os
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from typing import Any

from manager.contract import PingView
from manager.gateway import GatewayKeyStore
from tests.fixtures.shell_env import BASH, ShellEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QWEN_SH = PROJECT_ROOT / "qwen.sh"
KEY_ARGS = "ssh-keygen -q -t ed25519 -N  -f"


class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


def _ping_server(pid: int = 123, lan_url: str | None = None) -> tuple[_ThreadingServer, list[str]]:
    """The manager's /api/ping, serialized from the contract the way manager/server.py answers it."""
    hits: list[str] = []
    body = json.dumps(PingView(pid=pid, lan_url=lan_url).model_dump(mode="json"), ensure_ascii=False).encode()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *_a: Any) -> None:
            return

        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    httpd = _ThreadingServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    return httpd, hits


def _fake_manager_python(env: ShellEnv, url: str, name: str = "fake_py") -> Path:
    """Interpreter stand-in: `python -m manager --print-url` prints the test server's URL."""
    return env.stand_in(name, f'echo "python $*" >> \'{env.log}\'\necho {url!r}\n', env.root)


def _run(env: ShellEnv, args: list[str], extra: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [BASH, str(QWEN_SH), *args], env=env.env(extra), capture_output=True, text=True, timeout=30
    )


def _wait_for(predicate: Any, what: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        threading.Event().wait(0.02)


def _start(env: ShellEnv, **kw: Any) -> subprocess.Popen[str]:
    """One start, in a session of its own so that _end can find everything it began."""
    return subprocess.Popen([BASH, str(QWEN_SH)], env=env.env(), stdout=subprocess.PIPE, text=True, start_new_session=True, **kw)


def _end(proc: subprocess.Popen[str]) -> None:
    """Ends everything the start began, then reaps it; called on every exit. The install runs as a process
    group of its own (scripts/prereqs.sh, set -m), so ending the start's group would miss it; every process
    of the start's session is ended instead. A stand-in that waits for its release file loops for ever once
    the temp directory holding the file is gone, so none may outlive the test (four did, for 17 to 19
    hours, after failed runs)."""
    for pid in _session_members(proc.pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    if proc.returncode is None:
        proc.communicate()


def _session_members(sid: int) -> list[int]:
    listed = subprocess.run(["/bin/ps", "-axo", "pid="], capture_output=True, text=True, check=True).stdout.split()
    members = []
    for raw in listed:
        try:
            if os.getsid(int(raw)) == sid:
                members.append(int(raw))
        except (ProcessLookupError, PermissionError):
            continue  # gone meanwhile, or another user's
    return members


def _process_running(pid: int) -> bool:
    """True while `pid` exists and is not a zombie (ps reports Z for an unreaped child)."""
    out = subprocess.run(["/bin/ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(out) and not out.startswith("Z")


class TestQwenSh(unittest.TestCase):
    def test_old_and_unknown_subcommands_exit_1_with_usage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            for args in (["up"], ["check"], ["logs"], ["env"], ["down"], ["unknown-cmd"], ["quit", "extra"]):
                res = _run(env, args)
                self.assertEqual(res.returncode, 1, f"expected exit 1 for {args}")
                self.assertIn("claude", res.stderr)
                self.assertIn("quit", res.stderr)
            self.assertFalse((env.home / ".cache" / "qwen38").exists())
            self.assertEqual(env.calls(), [])

    def test_quit_refuses_foreign_pid_and_stops_matching_manager_pid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            extra = {"COLAB_MANAGER_PYTHON": sys.executable}
            pid_file = env.home / ".cache" / "colab-manager" / "manager.pid"
            pid_file.parent.mkdir(parents=True, exist_ok=True)

            foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                pid_file.write_text(f"{foreign.pid}\n", encoding="utf-8")
                res = _run(env, ["quit"], extra)
                self.assertEqual(res.returncode, 1, res.stderr)
                self.assertIn("拒绝停止", res.stderr)
                self.assertIsNone(foreign.poll(), "foreign PID was killed despite cmdline mismatch!")
            finally:
                foreign.terminate()
                foreign.wait(timeout=5)

            pid_file.write_text("99999999\n", encoding="utf-8")
            res_stale = _run(env, ["quit"], extra)
            self.assertEqual(res_stale.returncode, 0, res_stale.stderr)
            self.assertFalse(pid_file.exists())

            fake_mgr = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "import signal, time, sys; signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); time.sleep(30)",
                    "-m",
                    "manager",
                ]
            )
            try:
                pid_file.write_text(f"{fake_mgr.pid}\n", encoding="utf-8")
                res_ok = _run(env, ["quit"], extra)
                self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
                self.assertIsNotNone(fake_mgr.wait(timeout=3))
                self.assertFalse(pid_file.exists())
            finally:
                if fake_mgr.poll() is None:
                    fake_mgr.kill()
                    fake_mgr.wait()
            self.assertEqual(env.calls_of("curl") + env.calls_of("uv") + env.calls_of("ssh-keygen"), [])

    def test_start_failure_prints_manager_error_verbatim_and_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            err_msg = "启动失败：端口 8000 被占用：pid 9876 ssh -L 8000"
            fake_py = env.stand_in("fail_py", f"echo {err_msg!r} >&2\nexit 1\n", env.root)
            env.all_present(str(fake_py))
            res = _run(env, [])
            self.assertEqual(res.returncode, 1)
            self.assertIn(err_msg, res.stderr)
            self.assertEqual(list((env.home / ".cache" / "colab-manager").glob(".start-*")), [])

    def test_start_success_waits_ping_and_opens_printed_url_on_both_systems(self) -> None:
        httpd, hits = _ping_server()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            for system, opener in (("Darwin", "open"), ("Linux", "xdg-open")):
                with self.subTest(system=system), tempfile.TemporaryDirectory() as td:
                    env = ShellEnv(Path(td))
                    env.all_present(str(_fake_manager_python(env, url)))
                    key_before = (env.home / ".ssh" / "id_ed25519").read_bytes()
                    env.stand_in("uname", f'echo "uname $*" >> \'{env.log}\'\necho {system}\n')

                    res = _run(env, [], {"COLAB_MANAGER_NO_OPEN": ""})
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertIn(url, res.stdout)
                    self.assertIn("/api/ping", hits)
                    _wait_for(lambda: env.calls_of(opener), f"{opener} call")
                    self.assertEqual(env.calls_of(opener), [f"{opener} {url}"])
                    other = "xdg-open" if opener == "open" else "open"
                    self.assertEqual(env.calls_of(other), [])
                    self.assertEqual(env.calls_of("ssh-keygen"), [])
                    self.assertEqual(env.calls_of("uv"), [])
                    self.assertEqual((env.home / ".ssh" / "id_ed25519").read_bytes(), key_before)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_start_installs_uv_colab_and_key_when_missing_then_starts(self) -> None:
        httpd, _hits = _ping_server()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            with tempfile.TemporaryDirectory() as td:
                env = ShellEnv(Path(td))
                env.set_colab_python(str(_fake_manager_python(env, url)))
                res = _run(env, [])
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn(url, res.stdout)

                calls = env.calls()
                order = [
                    calls.index("curl -LsSf https://astral.sh/uv/install.sh"),
                    calls.index("uv-installer UV_NO_MODIFY_PATH=1"),
                    calls.index("uv tool install google-colab-cli"),
                    calls.index(f"{KEY_ARGS} {env.home}/.ssh/id_ed25519"),
                    calls.index("python -m manager --print-url"),
                ]
                self.assertEqual(order, sorted(order), calls)
                # Found in uv's directories although ~/.local/bin is not on PATH.
                self.assertNotIn(".local/bin", env.env()["PATH"])
                self.assertTrue((env.home / ".local" / "bin" / "uv").is_file())
                self.assertTrue((env.home / ".local" / "bin" / "colab").is_file())
                self.assertTrue((env.home / ".ssh" / "id_ed25519").is_file())
                self.assertIn("curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh", res.stderr)
                self.assertIn("tool install google-colab-cli", res.stderr)
                self.assertIn("ssh-keygen -q -t ed25519", res.stderr)
                self.assertFalse((env.home / ".cache" / "colab-manager" / ".start.lock").exists())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_failed_install_prints_command_and_output_and_never_starts(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            env.set_colab_python(str(_fake_manager_python(env, "http://127.0.0.1:9")))
            env.add_ssh_key()
            env.stand_in(
                "uv",
                f'echo "uv $*" >> \'{env.log}\'\n'
                'case "$1 $2" in "tool dir") echo "$HOME/.local/bin" ;; '
                '"tool install") echo "network down: pypi unreachable"; exit 1 ;; esac\n',
            )
            res = _run(env, [])
            self.assertEqual(res.returncode, 1)
            self.assertIn("安装失败（colab 命令 google-colab-cli，退出码 1）", res.stderr)
            self.assertIn("tool install google-colab-cli", res.stderr)
            self.assertIn("network down: pypi unreachable", res.stderr)
            self.assertEqual(env.calls_of("python"), [])

            env.stand_in("curl", f'echo "curl $*" >> \'{env.log}\'\necho "curl: (6) host not found" >&2\nexit 6\n')
            (env.bin / "uv").unlink()
            res_uv = _run(env, [])
            self.assertEqual(res_uv.returncode, 1)
            self.assertIn("安装失败（uv，退出码", res_uv.stderr)
            self.assertIn("curl: (6) host not found", res_uv.stderr)

    def test_quit_and_claude_never_install(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            pid_file = env.home / ".cache" / "colab-manager" / "manager.pid"
            pid_file.parent.mkdir(parents=True, exist_ok=True)
            # Above every pid_max (macOS 99998, Linux at most 2**22): even a quit that got as far as the
            # kill path could not name a live process.
            pid_file.write_text("99999999\n", encoding="utf-8")
            for args in (["quit"], ["claude"]):
                res = _run(env, args)
                self.assertEqual(res.returncode, 1, args)
                self.assertIn("缺少 colab 命令", res.stderr)
            self.assertEqual(env.calls(), [])
            self.assertFalse((env.home / ".ssh").exists())

    def test_concurrent_starts_install_once_lock_names_owner_and_stale_lock_is_cleared(self) -> None:
        httpd, _hits = _ping_server()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            with tempfile.TemporaryDirectory() as td:
                env = ShellEnv(Path(td))
                env.set_colab_python(str(_fake_manager_python(env, url)))
                env.add_ssh_key()
                release = env.root / "release-install"
                colab_template = env.root / "templates" / "colab"
                env.stand_in(
                    "uv",
                    f'echo "uv $*" >> \'{env.log}\'\n'
                    'case "$1 $2" in\n'
                    '  "tool dir") echo "$HOME/.local/bin" ;;\n'
                    f'  "tool install") while [ ! -e \'{release}\' ]; do sleep 0.05; done\n'
                    f'    mkdir -p "$HOME/.local/bin" && cp \'{colab_template}\' "$HOME/.local/bin/colab" ;;\n'
                    "esac\n",
                )
                lock = env.home / ".cache" / "colab-manager" / ".start.lock"
                remover_guard = lock.with_name(".start.lock.clear")
                lock.parent.mkdir(parents=True)
                lock.symlink_to("99999998.0.0")  # left by a start that died holding the lock
                remover_guard.symlink_to("99999999.0.0")  # left by a start that died while removing it

                procs: list[subprocess.Popen[str]] = []
                with (env.root / "a.err").open("w") as err_a, (env.root / "b.err").open("w") as err_b:
                    try:
                        proc_a = _start(env, stderr=err_a)
                        procs.append(proc_a)
                        _wait_for(lambda: "uv tool install google-colab-cli" in env.calls(), "first install to start")
                        # The lock exists only as a symlink naming its owner, so it can always be checked.
                        self.assertEqual(os.readlink(lock).split(".")[0], str(proc_a.pid))
                        proc_b = _start(env, stderr=err_b)
                        procs.append(proc_b)
                        _wait_for(lambda: "等待其完成" in (env.root / "b.err").read_text(encoding="utf-8"), "second start to wait")
                    finally:
                        release.touch()  # the installs finish once they see it
                        try:
                            outs = [p.communicate(timeout=30)[0] for p in procs]
                        finally:
                            for p in procs:
                                _end(p)
                out_a, out_b = outs
                self.assertEqual(proc_a.returncode, 0, (env.root / "a.err").read_text(encoding="utf-8"))
                self.assertEqual(proc_b.returncode, 0, (env.root / "b.err").read_text(encoding="utf-8"))
                self.assertIn(url, out_a)
                self.assertIn(url, out_b)
                self.assertEqual(env.calls().count("uv tool install google-colab-cli"), 1, env.calls())
                self.assertFalse(lock.is_symlink())
                self.assertFalse(remover_guard.is_symlink())
        finally:
            httpd.shutdown()
            httpd.server_close()

    def _blocked_install_env(self, env: ShellEnv, url: str) -> tuple[Path, Path]:
        """colab missing; its install stand-in works in a process of its own (as `curl | sh` or uv's own
        subprocesses do), whose pid it records, and waits for a release file. Told to stop, that process
        takes half a second to finish, as a real install cleaning up would; the stand-in itself stops at once."""
        env.set_colab_python(str(_fake_manager_python(env, url)))
        env.add_ssh_key()
        release = env.root / "release-install"
        uv_pid = env.root / "uv-install.pid"
        colab_template = env.root / "templates" / "colab"
        env.stand_in(
            "uv",
            f'echo "uv $*" >> \'{env.log}\'\n'
            'case "$1 $2" in\n'
            '  "tool dir") echo "$HOME/.local/bin" ;;\n'
            '  "tool install")\n'
            f'    ( trap "sleep 0.5; exit 143" TERM; while [ ! -e \'{release}\' ]; do sleep 0.05; done\n'
            f'      mkdir -p "$HOME/.local/bin" && cp \'{colab_template}\' "$HOME/.local/bin/colab" ) &\n'
            f'    echo $! > \'{uv_pid}\'; wait $! ;;\n'
            "esac\n",
        )
        return release, uv_pid

    def test_interrupted_or_terminated_start_releases_the_lock_and_stops_its_install(self) -> None:
        for sig, code in ((signal.SIGTERM, 143), (signal.SIGINT, 130)):
            with self.subTest(signal=sig.name), tempfile.TemporaryDirectory() as td:
                env = ShellEnv(Path(td))
                release, uv_pid = self._blocked_install_env(env, "http://127.0.0.1:9")
                lock = env.home / ".cache" / "colab-manager" / ".start.lock"
                proc = _start(env, stderr=subprocess.PIPE)
                try:
                    _wait_for(lambda: uv_pid.is_file() and uv_pid.read_text().strip(), "install to start")
                    self.assertTrue(lock.is_symlink())
                    proc.send_signal(sig)
                    proc.communicate(timeout=15)
                    # Read before the start's group is ended below, which would end the install either way.
                    installer_running = _process_running(int(uv_pid.read_text().strip()))
                finally:
                    release.touch()
                    _end(proc)
                self.assertEqual(proc.returncode, code)
                self.assertFalse(lock.is_symlink())
                # The start released its lock and exited only after its install had stopped.
                self.assertFalse(installer_running, "the start exited while its install was still running")
                self.assertFalse((env.home / ".local" / "bin" / "colab").exists())
                self.assertEqual(sorted(p.name for p in lock.parent.iterdir()), [])

    def test_lock_owner_is_its_process_id_and_start_time(self) -> None:
        httpd, _hits = _ping_server()
        sleeper = subprocess.Popen(["/bin/sleep", "60"])
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}"
            identity = subprocess.run(
                [BASH, "-c", f"source '{PROJECT_ROOT}/scripts/prereqs.sh'; _prereq_identity {sleeper.pid}"],
                capture_output=True, text=True, check=True,
            ).stdout
            self.assertTrue(identity.startswith(f"{sleeper.pid}."), identity)
            with tempfile.TemporaryDirectory() as td:
                env = ShellEnv(Path(td))
                env.all_present(str(_fake_manager_python(env, url)))
                lock = env.home / ".cache" / "colab-manager" / ".start.lock"
                lock.parent.mkdir(parents=True)

                # The id now belongs to another live process (different start time): not the owner.
                lock.symlink_to(f"{sleeper.pid}.MonJan100000001970.1")
                res = _run(env, [])
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertNotIn("等待其完成", res.stderr)
                self.assertFalse(lock.is_symlink())

                # The same process (id and start time): a live owner, so the start waits and says where.
                lock.symlink_to(f"{identity}.1")
                with (env.root / "w.err").open("w") as err:
                    waiting = _start(env, stderr=err)
                    try:
                        _wait_for(lambda: "等待其完成" in (env.root / "w.err").read_text(encoding="utf-8"), "start to wait")
                        self.assertIn(f"启动锁：{lock}", (env.root / "w.err").read_text(encoding="utf-8"))
                        self.assertIsNone(waiting.poll())
                        sleeper.kill()
                        sleeper.wait()
                        waiting.communicate(timeout=30)
                    finally:
                        _end(waiting)
                self.assertEqual(waiting.returncode, 0, (env.root / "w.err").read_text(encoding="utf-8"))
                self.assertFalse(lock.is_symlink())
        finally:
            if sleeper.poll() is None:
                sleeper.kill()
                sleeper.wait()
            httpd.shutdown()
            httpd.server_close()

    def test_start_lock_path_taken_by_another_file_fails_with_the_path(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            lock = env.home / ".cache" / "colab-manager" / ".start.lock"
            lock.mkdir(parents=True)
            res = _run(env, [])
            self.assertEqual(res.returncode, 1)
            self.assertIn(f"启动锁位置被其他文件占用，请检查后删除：{lock}", res.stderr)
            self.assertEqual(env.calls(), [])

    def test_claude_model_selection_0_1_multi_and_env_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = ShellEnv(Path(td))
            env.set_colab_python(sys.executable)
            env.add_colab()
            ks = GatewayKeyStore(env.home / ".config" / "colab-manager" / "gateway.key")
            expected_key = ks.current_key()

            models_ref: list[list[dict[str, Any]]] = [[]]
            seen_auth: list[str | None] = []

            class _GwHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, *_a: Any) -> None:
                    return

                def do_GET(self) -> None:
                    seen_auth.append(self.headers.get("Authorization"))
                    if self.headers.get("Authorization") != f"Bearer {expected_key}":
                        self.send_response(401)
                        self.end_headers()
                        return
                    raw = json.dumps({"object": "list", "data": models_ref[0]}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)

            httpd = _ThreadingServer(("127.0.0.1", 0), _GwHandler)
            gport = httpd.server_address[1]
            threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
            try:
                fake_claude = env.stand_in(
                    "fake_claude",
                    f"exec {sys.executable} -c '"
                    "import json, os, sys\n"
                    "keys = [\"ANTHROPIC_BASE_URL\",\"ANTHROPIC_AUTH_TOKEN\",\"ANTHROPIC_MODEL\","
                    "\"ANTHROPIC_DEFAULT_FABLE_MODEL\",\"ANTHROPIC_DEFAULT_OPUS_MODEL\","
                    "\"ANTHROPIC_DEFAULT_SONNET_MODEL\",\"ANTHROPIC_DEFAULT_HAIKU_MODEL\","
                    "\"CLAUDE_CODE_SUBAGENT_MODEL\",\"CLAUDE_CODE_MAX_CONTEXT_TOKENS\"]\n"
                    "print(json.dumps({\"env\": {k: os.environ.get(k) for k in keys}, \"argv\": sys.argv[1:]}))\n"
                    "' \"$@\"\n",
                    env.root,
                )
                extra = {"COLAB_GATEWAY_URL": f"http://127.0.0.1:{gport}", "CLAUDE_BIN": str(fake_claude)}

                models_ref[0] = []
                r0 = _run(env, ["claude"], extra)
                self.assertEqual(r0.returncode, 1)
                self.assertIn("没有运行中的 LLM 模型", r0.stderr)
                self.assertEqual(seen_auth[-1], f"Bearer {expected_key}")

                models_ref[0] = [{"id": "qwen3.8-27b", "max_model_len": 1000000}]
                r1 = _run(env, ["claude", "-p", "hello"], extra)
                self.assertEqual(r1.returncode, 0, r1.stderr)
                out1 = json.loads(r1.stdout)
                self.assertEqual(out1["argv"], ["-p", "hello"])
                self.assertEqual(out1["env"]["ANTHROPIC_BASE_URL"], f"http://127.0.0.1:{gport}")
                self.assertEqual(out1["env"]["ANTHROPIC_AUTH_TOKEN"], expected_key)
                self.assertEqual(out1["env"]["ANTHROPIC_MODEL"], "qwen3.8-27b")
                self.assertEqual(out1["env"]["ANTHROPIC_DEFAULT_SONNET_MODEL"], "qwen3.8-27b")
                self.assertEqual(out1["env"]["CLAUDE_CODE_SUBAGENT_MODEL"], "qwen3.8-27b")
                self.assertEqual(out1["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "1000000")

                models_ref[0] = [
                    {"id": "qwen3.8-27b", "max_model_len": 1000000},
                    {"id": "qwen3-8b", "max_model_len": 32768},
                ]
                r2_no = _run(env, ["claude"], extra)
                self.assertEqual(r2_no.returncode, 1)
                self.assertIn("qwen3-8b", r2_no.stderr)
                self.assertIn("qwen3.8-27b", r2_no.stderr)

                r2_yes = _run(env, ["claude", "--model", "qwen3-8b", "-p", "ok"], extra)
                self.assertEqual(r2_yes.returncode, 0, r2_yes.stderr)
                out2 = json.loads(r2_yes.stdout)
                self.assertEqual(out2["argv"], ["-p", "ok"])
                self.assertEqual(out2["env"]["ANTHROPIC_MODEL"], "qwen3-8b")
                self.assertEqual(out2["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "32768")
                self.assertEqual(env.calls_of("uv") + env.calls_of("ssh-keygen"), [])
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_decision13_reuse_requires_ping_pid_to_match_pid_file_without_python(self) -> None:
        live_pid = 424242
        httpd, _hits = _ping_server(pid=live_pid)
        try:
            with tempfile.TemporaryDirectory() as td:
                env = ShellEnv(Path(td))
                trap_py = env.stand_in("trap_py", f'echo "python $*" >> \'{env.log}\'\necho "MUST NOT SPAWN" >&2\nexit 99\n', env.root)
                env.all_present(str(trap_py))
                cache_dir = env.home / ".cache" / "colab-manager"
                cache_dir.mkdir(parents=True, exist_ok=True)
                url = f"http://127.0.0.1:{httpd.server_address[1]}"
                (cache_dir / "manager.pid").write_text(f"{live_pid}\n", encoding="utf-8")
                (cache_dir / "manager.url").write_text(f"{url}\n", encoding="utf-8")

                res = _run(env, [])
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("复用", res.stdout)
                self.assertIn(url, res.stdout)
                self.assertEqual(env.calls_of("python"), [], "qwen.sh spawned Python despite a matching ping")
                self.assertEqual(env.calls_of("uv") + env.calls_of("ssh-keygen"), [])

                # PID file names another process: the ping's pid differs -> launch path.
                (cache_dir / "manager.pid").write_text(f"{live_pid + 1}\n", encoding="utf-8")
                res_other = _run(env, [])
                self.assertEqual(res_other.returncode, 1)
                self.assertEqual(env.calls_of("python"), ["python -m manager --print-url"])
        finally:
            httpd.shutdown()
            httpd.server_close()


    def test_lan_line_on_start_and_on_reuse_only_while_the_manager_reports_one(self) -> None:
        lan_url = "http://192.168.1.20:8766"
        live_pid = 424242
        with_lan, _ = _ping_server(pid=live_pid, lan_url=lan_url)
        without_lan, _ = _ping_server(pid=live_pid)
        try:
            for httpd, expected in ((with_lan, f"局域网访问已开启：{lan_url}"), (without_lan, None)):
                url = f"http://127.0.0.1:{httpd.server_address[1]}"
                with self.subTest(lan=expected), tempfile.TemporaryDirectory() as td:
                    env = ShellEnv(Path(td))
                    env.all_present(str(_fake_manager_python(env, url)))
                    started = _run(env, [])
                    self.assertEqual(started.returncode, 0, started.stderr)
                    cache_dir = env.home / ".cache" / "colab-manager"
                    (cache_dir / "manager.pid").write_text(f"{live_pid}\n", encoding="utf-8")
                    reused = _run(env, [])
                    self.assertEqual(reused.returncode, 0, reused.stderr)
                    self.assertIn("复用", reused.stdout)
                    for res, ready in ((started, f"管理页已就绪：{url}"), (reused, f"管理页已就绪（复用运行中实例）：{url}")):
                        lines = res.stdout.splitlines()
                        self.assertEqual(lines[: 2 if expected else 1], [ready, expected] if expected else [ready])
                        if expected is None:
                            self.assertNotIn("局域网", res.stdout)
        finally:
            for httpd in (with_lan, without_lan):
                httpd.shutdown()
                httpd.server_close()


if __name__ == "__main__":
    unittest.main()
