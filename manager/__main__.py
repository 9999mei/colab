"""Process entry for `python -m manager` (single-instance PID, --print-url, `key` subcommand)."""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import sys
import threading
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TextIO

from manager import procs
from manager.app import ManagerApp
from manager.colab_lib import ColabLibIncompatibleError
from manager.config import Config
from manager.deploy import PersistedRecordError
from manager.gateway import GatewayKeyStore, PortCheckError, PortInUseError
from manager.page_access import StoredSettingError
from manager.server import ManagerServer


def _read_pid_file(pid_path: Path) -> int | None:
    try:
        raw = pid_path.read_text(encoding="utf-8").strip()
        if not raw:
            return None
        pid = int(raw.splitlines()[0].strip())
        return pid if pid > 0 else None
    except (OSError, ValueError):
        return None


def _acquire_single_instance(
    pid_path: Path,
    *,
    is_matching_fn: Callable[[int, Sequence[str]], bool] = procs.is_matching_process,
) -> tuple[object | None, int | None]:
    """Acquire non-blocking flock on pid_path; returns (file_handle, existing_pid).

    If another matching manager process is already alive, returns (None, existing_pid).
    """
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    fp = open(pid_path, "a+", encoding="utf-8")
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fp.close()
        return None, _read_pid_file(pid_path)

    fp.seek(0)
    raw = fp.read().strip()
    if raw:
        try:
            old_pid = int(raw.splitlines()[0].strip())
        except ValueError:
            old_pid = 0
        if old_pid > 0 and old_pid != os.getpid() and is_matching_fn(old_pid, ["manager"]):
            fcntl.flock(fp.fileno(), fcntl.LOCK_UN)
            fp.close()
            return None, old_pid

    fp.seek(0)
    fp.truncate()
    fp.write(f"{os.getpid()}\n")
    fp.flush()
    os.fsync(fp.fileno())
    return fp, None


def _release_single_instance(fp: object | None, pid_path: Path) -> None:
    if fp is None:
        return
    try:
        pid_path.unlink(missing_ok=True)
    except OSError:
        pass
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_UN)  # type: ignore[attr-defined]
    except OSError:
        pass
    try:
        fp.close()  # type: ignore[attr-defined]
    except OSError:
        pass


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m manager",
        description="Colab 通用 GPU 管理器与本机统一 API 网关",
    )
    parser.add_argument(
        "command",
        nargs="?",
        choices=["key"],
        help="可选子命令：key 打印当前网关 API Key 并退出",
    )
    parser.add_argument(
        "--print-url",
        action="store_true",
        help="启动就绪后将管理页 URL 输出到标准输出",
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    config: Config | None = None,
    app_factory: Callable[[Config], ManagerApp] = ManagerApp.from_config,
    server_factory: Callable[[ManagerApp], ManagerServer] = ManagerServer,
    is_matching_fn: Callable[[int, Sequence[str]], bool] = procs.is_matching_process,
    stop_event: threading.Event | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    install_signals: bool = True,
) -> int:
    out = stdout if stdout is not None else sys.stdout
    err = stderr if stderr is not None else sys.stderr
    args = _build_parser().parse_args(list(argv) if argv is not None else None)
    cfg = config or Config.from_env()

    if args.command == "key":
        key = GatewayKeyStore(cfg.gateway_key_path).current_key()
        print(key, file=out, flush=True)
        return 0

    lock_fp, existing_pid = _acquire_single_instance(cfg.pid_path, is_matching_fn=is_matching_fn)
    if lock_fp is None:
        url = f"http://127.0.0.1:{cfg.manager_port}"
        if args.print_url:
            print(url, file=out, flush=True)
        else:
            pid_txt = f"（pid {existing_pid}）" if existing_pid else ""
            print(f"管理器已在运行{pid_txt}：{url}", file=err, flush=True)
        return 0

    app: ManagerApp | None = None
    srv: ManagerServer | None = None
    ev = stop_event if stop_event is not None else threading.Event()

    def _handle_sig(_signum: int, _frame: object) -> None:
        ev.set()

    prev_int = prev_term = None
    if install_signals:
        prev_int = signal.signal(signal.SIGINT, _handle_sig)
        prev_term = signal.signal(signal.SIGTERM, _handle_sig)

    try:
        try:
            app = app_factory(cfg)  # reads the state file's machine records
            srv = server_factory(app)
            app.startup(start_gateway=True, start_monitor=False)
            srv.start()
            app.monitor.start()
        except (
            PortInUseError, PortCheckError, StoredSettingError, PersistedRecordError, ColabLibIncompatibleError
        ) as exc:
            print(f"启动失败：{exc}", file=err, flush=True)
            return 1

        url = f"http://127.0.0.1:{srv.bound_port}"
        if args.print_url:
            print(url, file=out, flush=True)
        else:
            print(f"Colab GPU 管理器已启动：{url}", file=out, flush=True)

        while not ev.is_set():
            ev.wait(timeout=0.5)
        return 0
    finally:
        if srv is not None:
            srv.stop()
        if app is not None:
            app.shutdown()
        _release_single_instance(lock_fp, cfg.pid_path)
        if install_signals:
            if prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
            if prev_term is not None:
                signal.signal(signal.SIGTERM, prev_term)


if __name__ == "__main__":
    raise SystemExit(main())
