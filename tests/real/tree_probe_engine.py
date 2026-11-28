"""A stand-in instance engine for the paid switch run (tests/real/test_real_switch_cpu.py), never part of the product.

Copied into the uploaded agent package as agent/engines/tree_probe.py (with get_engine taught its name), it lets a
CPU runtime run a real instance process tree under the real agent at no download cost: its main process, started
in a group of its own as every engine starts one, starts a worker process, then answers 200 on the instance
port's /health. Both carry `process_mark(deployment_id)` on their command line, so the run can count them on the
VM before and after the agent's stop (the process-group stop, agent/engines/__init__.py Engine.stop).
"""

from __future__ import annotations

import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Callable

from agent.engines import Engine, probe_http_health
from agent.plan import InstancePlan

NAME = "tree_probe"

_MAIN = "\n".join(
    [
        "import http.server, subprocess, sys",
        "port, mark = int(sys.argv[1]), sys.argv[2]",
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(86400)', mark + '-worker'])",
        "class Health(http.server.BaseHTTPRequestHandler):",
        "    def do_GET(self):",
        "        self.send_response(200)",
        "        self.send_header('Content-Length', '2')",
        "        self.end_headers()",
        "        self.wfile.write(b'ok')",
        "    def log_message(self, *args):",
        "        pass",
        "http.server.HTTPServer(('127.0.0.1', port), Health).serve_forever()",
    ]
)


def process_mark(deployment_id: str) -> str:
    """What the command line of each process of this deployment's tree carries."""
    return f"colab-tree-probe-{deployment_id}"


def probe_plan(deployment_id: str, machine_id: str) -> dict[str, Any]:
    """A CPU plan with one tree-probe instance: it passes the disk preflight and becomes ready at once."""
    return {
        "deployment_id": deployment_id,
        "machine_id": machine_id,
        "idle_minutes": 0,
        "deploy_deadline_s": 600.0,
        "gpu": {"id": "CPU", "vram_gib": 0.0},
        "engines_disk_gib": {NAME: 0.0},
        "disk_need_gib": 0.1,
        "instances": [
            {
                "entry_id": "tree-probe",
                "served_name": "tree-probe",
                "kind": "llm",
                "engine": NAME,
                "vram_share": 0.5,
                "entry": {"id": "tree-probe"},
            }
        ],
    }


class TreeProbeEngine(Engine):
    name = NAME

    def __init__(self, *, urlopen_fn: Callable[..., Any] = urllib.request.urlopen) -> None:
        super().__init__()
        self._urlopen_fn = urlopen_fn

    def steps(self, instances: list[InstancePlan]) -> list[dict[str, Any]]:
        return [{"key": f"install:{NAME}", "state": "pending", "progress": None}] + [
            {"key": f"{step}:{i.entry_id}", "state": "pending", "progress": None}
            for i in instances
            for step in ("download", "start")
        ]

    def install(self, run_fn: Callable[..., None], log_fn: Callable[[str], None]) -> None:
        log_fn("tree probe: nothing to install")

    def download(self, inst: InstancePlan, run_fn: Callable[..., None], log_fn: Callable[[str], None]) -> Path:
        return Path(sys.executable).parent

    def start(self, inst: InstancePlan, model_dir: Path, log_path: Path, popen_fn: Callable[..., Any]) -> Any:
        log_fp = open(log_path, "a", encoding="utf-8")
        try:
            return popen_fn(
                [sys.executable, "-c", _MAIN, str(inst.port), process_mark(inst.deployment_id)],
                stdout=log_fp,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        finally:
            log_fp.close()

    def probe_health(self, inst: InstancePlan) -> str | None:
        return probe_http_health(self._urlopen_fn, f"http://127.0.0.1:{inst.port}/health")

    def measure(self, inst: InstancePlan) -> dict[str, Any]:
        return {"busy": False, "activity": "空闲", "view": None}
