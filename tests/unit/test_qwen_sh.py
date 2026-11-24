"""Unit tests for rewritten qwen.sh entry wrapper (5 tests)."""

from __future__ import annotations

import http.server
import json
import os
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from manager.gateway import GatewayKeyStore

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QWEN_SH = PROJECT_ROOT / "qwen.sh"


def _make_executable(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _base_env(td: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env["XDG_CONFIG_HOME"] = str(td / "cfg")
    env["XDG_CACHE_HOME"] = str(td / "cache")
    env["COLAB_MANAGER_PYTHON"] = sys.executable
    env["COLAB_MANAGER_NO_OPEN"] = "1"
    if extra:
        env.update(extra)
    return env


class _ThreadingServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class TestQwenSh(unittest.TestCase):
    def test_old_and_unknown_subcommands_exit_1_with_usage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            env = _base_env(base)
            for args in (
                ["up"],
                ["check"],
                ["logs"],
                ["env"],
                ["down"],
                ["unknown-cmd"],
                ["quit", "extra"],
            ):
                res = subprocess.run(
                    ["bash", str(QWEN_SH), *args],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, 1, f"expected exit 1 for {args}")
                self.assertIn("claude", res.stderr)
                self.assertIn("quit", res.stderr)
            self.assertFalse((base / "cache" / "qwen38").exists())

    def test_quit_refuses_foreign_pid_and_stops_matching_manager_pid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            env = _base_env(base)
            pid_file = base / "cache" / "colab-manager" / "manager.pid"
            pid_file.parent.mkdir(parents=True, exist_ok=True)

            # 1. Foreign process (cmdline does NOT contain `-m manager`) must NOT be killed!
            foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                pid_file.write_text(f"{foreign.pid}\n", encoding="utf-8")
                res = subprocess.run(
                    ["bash", str(QWEN_SH), "quit"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, 1)
                self.assertIn("拒绝停止", res.stderr)
                self.assertIsNone(foreign.poll(), "foreign PID was killed despite cmdline mismatch!")
            finally:
                foreign.terminate()
                foreign.wait(timeout=5)

            # 2. Stale dead PID -> cleans pid file and exits 0.
            pid_file.write_text("99999999\n", encoding="utf-8")
            res_stale = subprocess.run(
                ["bash", str(QWEN_SH), "quit"],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(res_stale.returncode, 0)
            self.assertFalse(pid_file.exists())

            # 3. Matching `-m manager` process -> receives SIGTERM, exits cleanly, pid file removed.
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
                res_ok = subprocess.run(
                    ["bash", str(QWEN_SH), "quit"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res_ok.returncode, 0, res_ok.stderr)
                self.assertIsNotNone(fake_mgr.wait(timeout=3))
                self.assertFalse(pid_file.exists())
            finally:
                if fake_mgr.poll() is None:
                    fake_mgr.kill()
                    fake_mgr.wait()

    def test_start_failure_prints_manager_error_verbatim_and_exits_1(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            err_msg = "启动失败：端口 8000 被占用：pid 9876 ssh -L 8000"
            fake_py = _make_executable(
                base / "fake_py.sh",
                f"#!/usr/bin/env bash\necho {err_msg!r} >&2\nexit 1\n",
            )
            env = _base_env(base, {"COLAB_MANAGER_PYTHON": str(fake_py)})
            res = subprocess.run(
                ["bash", str(QWEN_SH)],
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(res.returncode, 1)
            self.assertIn(err_msg, res.stderr)
            leftovers = list((base / "cache" / "colab-manager").glob(".start-*"))
            self.assertEqual(leftovers, [])

    def test_start_success_waits_ping_and_opens_printed_url(self) -> None:
        ping_hits: list[str] = []

        class _PingHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                return

            def do_GET(self) -> None:
                ping_hits.append(self.path)
                body = b'{"ok":true,"pid":123}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = _ThreadingServer(("127.0.0.1", 0), _PingHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                fake_url = f"http://127.0.0.1:{port}"
                fake_py = _make_executable(
                    base / "fake_py.sh",
                    f"#!/usr/bin/env bash\necho {fake_url!r}\nexit 0\n",
                )
                bin_dir = base / "bin"
                bin_dir.mkdir()
                opened_log = base / "opened.txt"
                _make_executable(
                    bin_dir / "xdg-open",
                    f"#!/usr/bin/env bash\necho \"$1\" > {str(opened_log)!r}\n",
                )
                env = _base_env(
                    base,
                    {
                        "COLAB_MANAGER_PYTHON": str(fake_py),
                        "COLAB_MANAGER_NO_OPEN": "",
                        "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}",
                    },
                )
                res = subprocess.run(
                    ["bash", str(QWEN_SH)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn(fake_url, res.stdout)
                self.assertIn("/api/ping", ping_hits)
                # Give async xdg-open helper a brief moment to flush opened_log.
                for _ in range(30):
                    if opened_log.is_file() and opened_log.read_text().strip():
                        break
                    threading.Event().wait(0.05)
                self.assertEqual(opened_log.read_text(encoding="utf-8").strip(), fake_url)
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_claude_model_selection_0_1_multi_and_env_export(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            key_path = base / "cfg" / "colab-manager" / "gateway.key"
            ks = GatewayKeyStore(key_path)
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
            t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
            t.start()
            try:
                fake_claude = _make_executable(
                    base / "fake_claude.py",
                    f"#!{sys.executable}\n"
                    "import json, os, sys\n"
                    "keys = ['ANTHROPIC_BASE_URL','ANTHROPIC_AUTH_TOKEN','ANTHROPIC_MODEL',"
                    "'ANTHROPIC_DEFAULT_FABLE_MODEL','ANTHROPIC_DEFAULT_OPUS_MODEL',"
                    "'ANTHROPIC_DEFAULT_SONNET_MODEL','ANTHROPIC_DEFAULT_HAIKU_MODEL',"
                    "'CLAUDE_CODE_SUBAGENT_MODEL','CLAUDE_CODE_MAX_CONTEXT_TOKENS']\n"
                    "print(json.dumps({'env': {k: os.environ.get(k) for k in keys}, 'argv': sys.argv[1:]}))\n",
                )
                env = _base_env(
                    base,
                    {
                        "COLAB_GATEWAY_URL": f"http://127.0.0.1:{gport}",
                        "CLAUDE_BIN": str(fake_claude),
                    },
                )

                # Case A: 0 models -> exit 1 with clear error
                models_ref[0] = []
                r0 = subprocess.run(
                    ["bash", str(QWEN_SH), "claude"], env=env, capture_output=True, text=True, timeout=10
                )
                self.assertEqual(r0.returncode, 1)
                self.assertIn("没有运行中的 LLM 模型", r0.stderr)
                self.assertEqual(seen_auth[-1], f"Bearer {expected_key}")

                # Case B: 1 model -> auto-select + export all env vars + forward args
                models_ref[0] = [{"id": "qwen3.8-27b", "max_model_len": 1000000}]
                r1 = subprocess.run(
                    ["bash", str(QWEN_SH), "claude", "-p", "hello"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(r1.returncode, 0, r1.stderr)
                out1 = json.loads(r1.stdout)
                self.assertEqual(out1["argv"], ["-p", "hello"])
                self.assertEqual(out1["env"]["ANTHROPIC_BASE_URL"], f"http://127.0.0.1:{gport}")
                self.assertEqual(out1["env"]["ANTHROPIC_AUTH_TOKEN"], expected_key)
                self.assertEqual(out1["env"]["ANTHROPIC_MODEL"], "qwen3.8-27b")
                self.assertEqual(out1["env"]["ANTHROPIC_DEFAULT_SONNET_MODEL"], "qwen3.8-27b")
                self.assertEqual(out1["env"]["CLAUDE_CODE_SUBAGENT_MODEL"], "qwen3.8-27b")
                self.assertEqual(out1["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "1000000")

                # Case C: 2 models -> refuse without --model, succeed with --model
                models_ref[0] = [
                    {"id": "qwen3.8-27b", "max_model_len": 1000000},
                    {"id": "qwen3-8b", "max_model_len": 32768},
                ]
                r2_no = subprocess.run(
                    ["bash", str(QWEN_SH), "claude"], env=env, capture_output=True, text=True, timeout=10
                )
                self.assertEqual(r2_no.returncode, 1)
                self.assertIn("qwen3-8b", r2_no.stderr)
                self.assertIn("qwen3.8-27b", r2_no.stderr)

                r2_yes = subprocess.run(
                    ["bash", str(QWEN_SH), "claude", "--model", "qwen3-8b", "-p", "ok"],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(r2_yes.returncode, 0, r2_yes.stderr)
                out2 = json.loads(r2_yes.stdout)
                self.assertEqual(out2["argv"], ["-p", "ok"])
                self.assertEqual(out2["env"]["ANTHROPIC_MODEL"], "qwen3-8b")
                self.assertEqual(out2["env"]["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "32768")
            finally:
                httpd.shutdown()
                httpd.server_close()

    def test_decision13_start_reuses_live_manager_without_spawning_python(self) -> None:
        class _PingHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                return

            def do_GET(self) -> None:
                body = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        httpd = _ThreadingServer(("127.0.0.1", 0), _PingHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t.start()
        fake_mgr = subprocess.Popen(
            [
                sys.executable,
                "-c",
                "import time; time.sleep(30)",
                "-m",
                "manager",
            ]
        )
        foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
        try:
            with tempfile.TemporaryDirectory() as td:
                base = Path(td)
                cache_dir = base / "cache" / "colab-manager"
                cache_dir.mkdir(parents=True, exist_ok=True)
                url = f"http://127.0.0.1:{port}"
                (cache_dir / "manager.pid").write_text(f"{fake_mgr.pid}\n", encoding="utf-8")
                (cache_dir / "manager.url").write_text(f"{url}\n", encoding="utf-8")

                spawn_marker = base / "spawned.txt"
                trap_py = _make_executable(
                    base / "trap_py.sh",
                    f"#!/usr/bin/env bash\necho spawned > {str(spawn_marker)!r}\necho 'MUST NOT SPAWN' >&2\nexit 99\n",
                )
                env = _base_env(base, {"COLAB_MANAGER_PYTHON": str(trap_py)})
                res = subprocess.run(
                    ["bash", str(QWEN_SH)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res.returncode, 0, res.stderr)
                self.assertIn("复用", res.stdout)
                self.assertIn(url, res.stdout)
                self.assertFalse(spawn_marker.exists(), "qwen.sh spawned Python despite healthy live manager!")

                # Foreign PID (no `-m manager` in cmdline) must NOT be reused -> falls back to launch path.
                (cache_dir / "manager.pid").write_text(f"{foreign.pid}\n", encoding="utf-8")
                res_foreign = subprocess.run(
                    ["bash", str(QWEN_SH)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertEqual(res_foreign.returncode, 1)
                self.assertTrue(spawn_marker.exists())
        finally:
            for p in (fake_mgr, foreign):
                p.terminate()
                p.wait(timeout=5)
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
