"""vLLM engine implementation for Colab VM agent (migrated from serve.py, stdlib only)."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path
from typing import Any, Callable

from agent.engines import Engine, register_engine
from agent.plan import InstancePlan

MODELS_ROOT = Path("/content/models")


def parse_metric(text: str, name: str) -> float:
    """Sum Prometheus metric values matching exact metric name (from serve.py:72-74)."""
    total = 0.0
    name_len = len(name)
    for line in text.splitlines():
        if line.startswith(name) and len(line) > name_len and line[name_len] in " {":
            parts = line.rsplit(" ", 1)
            if len(parts) == 2:
                total += float(parts[1])
    return total


def parse_vllm_metrics(text: str) -> dict[str, Any]:
    """Parse vLLM /metrics output into busy flag, activity summary, and raw view."""
    running = parse_metric(text, "vllm:num_requests_running")
    waiting = parse_metric(text, "vllm:num_requests_waiting")
    kv_pct = parse_metric(text, "vllm:kv_cache_usage_perc")
    queries = parse_metric(text, "vllm:prefix_cache_queries_total")
    hits = parse_metric(text, "vllm:prefix_cache_hits_total")
    hit_ratio = (hits / queries) if queries > 0 else 0.0
    busy = (running > 0) or (waiting > 0)
    activity = (
        f"运行中 {running:.0f} | 排队 {waiting:.0f} | "
        f"KV 占用 {kv_pct:.0%} | 前缀缓存命中 {hit_ratio:.0%}"
    )
    return {
        "busy": busy,
        "activity": activity,
        "view": {
            "running": running,
            "waiting": waiting,
            "kv_cache_perc": round(kv_pct, 4),
            "prefix_cache_hit_ratio": round(hit_ratio, 4),
        },
    }


def build_serve_command(
    inst: InstancePlan, model_dir: Path
) -> tuple[list[str], dict[str, str]]:
    """Build exact `vllm serve` argv and extra env from plan instance + catalog engine_args."""
    args = inst.entry.get("engine_args", {})
    max_model_len = int(args["max_model_len"])
    extra_args = list(args.get("extra_args", []))
    env_extra = dict(args.get("env", {}))
    cmd = [
        "vllm",
        "serve",
        str(model_dir),
        "--served-model-name",
        inst.served_name,
        "--host",
        "127.0.0.1",
        "--port",
        str(inst.port),
        "--max-model-len",
        str(max_model_len),
        "--gpu-memory-utilization",
        f"{inst.vram_share:.4f}",
        *extra_args,
    ]
    return cmd, env_extra


@register_engine
class VllmEngine(Engine):
    name = "vllm"

    def __init__(self, models_root: Path = MODELS_ROOT) -> None:
        self.models_root = models_root

    def model_dir(self, inst: InstancePlan) -> Path:
        return self.models_root / inst.entry_id

    def steps(self, instances: list[InstancePlan]) -> list[dict[str, Any]]:
        result = [{"key": "install:vllm", "state": "pending", "progress": None}]
        for inst in instances:
            result.append(
                {"key": f"download:{inst.entry_id}", "state": "pending", "progress": None}
            )
        for inst in instances:
            result.append(
                {"key": f"start:{inst.entry_id}", "state": "pending", "progress": None}
            )
        return result

    def install(
        self, run_fn: Callable[..., None], log_fn: Callable[[str], None]
    ) -> None:
        log_fn("安装 vLLM 与 huggingface_hub")
        run_fn(["pip", "install", "-q", "-U", "uv"])
        run_fn(
            ["uv", "pip", "install", "--system", "-q", "-U", "vllm", "huggingface_hub[hf_xet]"]
        )

    def download(
        self,
        inst: InstancePlan,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
    ) -> Path:
        target = self.model_dir(inst)
        repo = inst.entry["repo"]
        revision = inst.entry["revision"]
        log_fn(f"下载模型 {repo}@{revision[:12]} -> {target}")
        run_fn(
            ["hf", "download", repo, "--revision", revision, "--local-dir", str(target)],
            env_extra={"HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        )
        return target

    def start(
        self,
        inst: InstancePlan,
        model_dir: Path,
        log_path: Path,
        popen_fn: Callable[..., Any],
    ) -> Any:
        cmd, env_extra = build_serve_command(inst, model_dir)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, **env_extra)
        log_fp = open(log_path, "w", encoding="utf-8")
        try:
            return popen_fn(
                cmd,
                env=env,
                stdout=log_fp,
                stderr=log_fp,
                start_new_session=True,
            )
        finally:
            log_fp.close()

    def is_healthy(self, inst: InstancePlan) -> bool:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{inst.port}/health", timeout=3
            ) as resp:
                return resp.status == 200
        except OSError:
            return False

    def measure(self, inst: InstancePlan) -> dict[str, Any]:
        with urllib.request.urlopen(
            f"http://127.0.0.1:{inst.port}/metrics", timeout=5
        ) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        return parse_vllm_metrics(text)
