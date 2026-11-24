"""vLLM engine implementation for Colab VM agent (stdlib only, Decision #13 reuse-first)."""

from __future__ import annotations

import json
import os
import re
import shutil
import urllib.request
from pathlib import Path
from typing import Any, Callable

from agent.engines import Engine, register_engine
from agent.plan import InstancePlan
from agent.protocol import VLLM_MODELS_ROOT

MODELS_ROOT = Path(VLLM_MODELS_ROOT)
COMPLETE_MARKER = ".complete.json"


def vllm_cache_dirname(repo: str, revision: str) -> str:
    """Content-addressed cache directory name so variants sharing repo@rev reuse weights."""
    safe_repo = re.sub(r"[^A-Za-z0-9._-]+", "_", repo.strip()).strip("_") or "model"
    return f"{safe_repo}__{revision[:12]}"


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


def _is_vllm_cache_complete(target: Path, repo: str, revision: str) -> bool:
    marker = target / COMPLETE_MARKER
    if not marker.is_file():
        return False
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(data, dict):
        return False
    if data.get("repo") != repo or data.get("revision") != revision:
        return False
    return any(p.name != COMPLETE_MARKER for p in target.iterdir())


def _write_vllm_complete_marker(target: Path, repo: str, revision: str) -> None:
    target.mkdir(parents=True, exist_ok=True)
    marker = target / COMPLETE_MARKER
    tmp = target / f"{COMPLETE_MARKER}.tmp"
    tmp.write_text(
        json.dumps({"repo": repo, "revision": revision}, separators=(",", ":")),
        encoding="utf-8",
    )
    os.replace(tmp, marker)


@register_engine
class VllmEngine(Engine):
    name = "vllm"

    def __init__(
        self,
        models_root: Path = MODELS_ROOT,
        *,
        which_fn: Callable[[str], str | None] = shutil.which,
        urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        self.models_root = Path(models_root)
        self._which_fn = which_fn
        self._urlopen_fn = urlopen_fn

    def model_dir(self, inst: InstancePlan) -> Path:
        repo = inst.entry["repo"]
        revision = inst.entry["revision"]
        return self.models_root / vllm_cache_dirname(repo, revision)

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
        if self._which_fn("vllm") and self._which_fn("hf"):
            log_fn("复用已安装的 vLLM 与 huggingface_hub，跳过重装")
            return
        log_fn("安装 vLLM 与 huggingface_hub")
        if not self._which_fn("uv"):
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
        if _is_vllm_cache_complete(target, repo, revision):
            log_fn(f"复用固定缓存权重 {repo}@{revision[:12]} -> {target}，跳过下载")
            return target
        target.mkdir(parents=True, exist_ok=True)
        log_fn(f"下载模型 {repo}@{revision[:12]} -> {target}")
        run_fn(
            ["hf", "download", repo, "--revision", revision, "--local-dir", str(target)],
            env_extra={"HF_HUB_DISABLE_PROGRESS_BARS": "1"},
        )
        _write_vllm_complete_marker(target, repo, revision)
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
            with self._urlopen_fn(
                f"http://127.0.0.1:{inst.port}/health", timeout=3
            ) as resp:
                return resp.status == 200
        except OSError:
            return False

    def can_reuse(
        self,
        inst: InstancePlan,
        log_fn: Callable[[str], None] = lambda _m: None,
    ) -> bool:
        if not self.is_healthy(inst):
            return False
        try:
            with self._urlopen_fn(
                f"http://127.0.0.1:{inst.port}/v1/models", timeout=5
            ) as resp:
                if resp.status != 200:
                    raise RuntimeError(
                        f"端口 {inst.port} 健康但 /v1/models 返回 HTTP {resp.status}，拒绝复用"
                    )
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"端口 {inst.port} 已有服务运行但无法校验 /v1/models：{exc}"
            ) from exc

        expected_max_len = inst.entry.get("engine_args", {}).get("max_model_len")
        served_items = [
            item
            for item in (data.get("data") or [])
            if isinstance(item, dict) and isinstance(item.get("id"), str)
        ]
        served_ids = [str(item["id"]) for item in served_items]
        for item in served_items:
            if item["id"] == inst.served_name:
                actual_len = item.get("max_model_len")
                if (
                    expected_max_len is not None
                    and actual_len is not None
                    and int(actual_len) != int(expected_max_len)
                ):
                    raise RuntimeError(
                        f"端口 {inst.port} 模型 {inst.served_name} 的 max_model_len={actual_len} "
                        f"与计划 {expected_max_len} 不一致，拒绝复用"
                    )
                log_fn(f"复用端口 {inst.port} 已运行的健康 vLLM 实例：{inst.served_name}")
                return True
        raise RuntimeError(
            f"端口 {inst.port} 已被其他模型占用（实际 {served_ids}，期望 {inst.served_name}）"
        )

    def measure(self, inst: InstancePlan) -> dict[str, Any]:
        with self._urlopen_fn(
            f"http://127.0.0.1:{inst.port}/metrics", timeout=5
        ) as resp:
            text = resp.read().decode("utf-8", errors="replace")
        return parse_vllm_metrics(text)
