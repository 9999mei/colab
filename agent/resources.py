"""Whole-machine resource sampling (GPU VRAM, RAM, disk) and preflight checks (stdlib only)."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

from agent.plan import MachinePlan

# NVIDIA ECC reservation and MiB/GiB conversion reduce nvidia-smi memory.total
# below nominal marketing GiB (e.g. L4 23034 MiB = 22.49 GiB vs 24, H100 79.65 vs 80,
# G4 ~95.6 vs 96), while still rejecting lower-tier GPU mis-allocation (e.g. T4 15 < L4 22*0.92).
VRAM_REPORT_TOLERANCE = 0.92


def parse_nvidia_smi(output: str) -> tuple[float, float]:
    """Parse `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits`.

    Returns (vram_used_gib, vram_total_gib).
    """
    used_mib = 0.0
    total_mib = 0.0
    found = False
    for raw_line in output.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            raise ValueError(f"unexpected nvidia-smi line: {line!r}")
        used_mib += float(parts[0])
        total_mib += float(parts[1])
        found = True
    if not found:
        raise ValueError("empty nvidia-smi output")
    return round(used_mib / 1024.0, 2), round(total_mib / 1024.0, 2)


def parse_meminfo(text: str) -> tuple[float, float]:
    """Parse /proc/meminfo and return (ram_used_gib, ram_total_gib)."""
    values_kib: dict[str, float] = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        tokens = rest.strip().split()
        if not tokens:
            continue
        try:
            values_kib[key.strip()] = float(tokens[0])
        except ValueError:
            continue
    if "MemTotal" not in values_kib:
        raise ValueError("MemTotal missing from /proc/meminfo")
    total_kib = values_kib["MemTotal"]
    avail_kib = values_kib.get("MemAvailable", values_kib.get("MemFree", 0.0))
    used_kib = max(0.0, total_kib - avail_kib)
    return round(used_kib / (1024.0 * 1024.0), 2), round(total_kib / (1024.0 * 1024.0), 2)


def sample_disk(path: str | Path = "/content") -> tuple[float, float, float]:
    """Return (disk_used_gib, disk_total_gib, disk_free_gib) for path."""
    usage = shutil.disk_usage(path)
    gib = float(1024**3)
    return (
        round(usage.used / gib, 2),
        round(usage.total / gib, 2),
        round(usage.free / gib, 2),
    )


NVIDIA_SMI_TIMEOUT_S = 10.0


def query_nvidia_smi() -> tuple[float, float]:
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        timeout=NVIDIA_SMI_TIMEOUT_S,
        check=True,
    )
    return parse_nvidia_smi(proc.stdout)


def parse_proc_stat(text: str) -> tuple[int, int]:
    """Parse aggregate `cpu ` line from /proc/stat and return (idle_ticks, total_ticks)."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] != "cpu":
            continue
        if len(parts) < 5:
            raise ValueError(f"unexpected /proc/stat cpu line: {line!r}")
        ticks = [int(tok) for tok in parts[1:]]
        if any(t < 0 for t in ticks):
            raise ValueError(f"negative ticks in /proc/stat cpu line: {line!r}")
        idle_ticks = ticks[3] + (ticks[4] if len(ticks) > 4 else 0)
        # Columns 0..7 are user, nice, system, idle, iowait, irq, softirq, steal
        # (guest/guest_nice at indices 8..9 are already included in user/nice).
        total_ticks = sum(ticks[:8])
        return idle_ticks, total_ticks
    raise ValueError("aggregate cpu line missing from /proc/stat")


def compute_cpu_percent(prev: tuple[int, int], cur: tuple[int, int]) -> float:
    """Compute CPU utilization percent in [0.0, 100.0] from two (idle, total) snapshots."""
    delta_total = cur[1] - prev[1]
    if delta_total <= 0:
        return 0.0
    delta_idle = cur[0] - prev[0]
    pct = (1.0 - (delta_idle / delta_total)) * 100.0
    return round(max(0.0, min(100.0, pct)), 1)


class CpuSampler:
    """Stateful /proc/stat delta sampler (0.1s initial delta, zero-blocking across heartbeats)."""

    def __init__(
        self,
        *,
        stat_path: str | Path = "/proc/stat",
        cpu_count_fn: Callable[[], int | None] = os.cpu_count,
        first_sample_interval_s: float = 0.1,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._stat_path = Path(stat_path)
        self._cpu_count_fn = cpu_count_fn
        self._first_interval = float(first_sample_interval_s)
        self._sleep_fn = sleep_fn
        self._prev: tuple[int, int] | None = None

    def _read_cores(self) -> int | None:
        try:
            count = self._cpu_count_fn()
        except Exception:  # noqa: BLE001
            return None
        return int(count) if isinstance(count, int) and not isinstance(count, bool) and count >= 1 else None

    def sample(self) -> tuple[float | None, int | None]:
        cores = self._read_cores()
        try:
            cur = parse_proc_stat(self._stat_path.read_text(encoding="utf-8"))
            if self._prev is None:
                if self._first_interval > 0:
                    self._sleep_fn(self._first_interval)
                    nxt = parse_proc_stat(self._stat_path.read_text(encoding="utf-8"))
                    self._prev = nxt
                    return compute_cpu_percent(cur, nxt), cores
                self._prev = cur
                return None, cores
            pct = compute_cpu_percent(self._prev, cur)
            self._prev = cur
            return pct, cores
        except (OSError, ValueError):
            return None, cores


def sample_resources(
    *,
    vram_fn: Callable[[], tuple[float, float]] = query_nvidia_smi,
    meminfo_path: str | Path = "/proc/meminfo",
    disk_path: str | Path = "/content",
    stat_path: str | Path = "/proc/stat",
    cpu_sampler: CpuSampler | None = None,
    clock_fn: Callable[[], float] = time.time,
) -> dict[str, Any]:
    vram_used, vram_total = vram_fn()
    ram_used, ram_total = parse_meminfo(Path(meminfo_path).read_text(encoding="utf-8"))
    disk_used, disk_total, _ = sample_disk(disk_path)
    sampler = cpu_sampler if cpu_sampler is not None else CpuSampler(stat_path=stat_path)
    cpu_percent, cpu_cores = sampler.sample()
    return {
        "vram_used_gib": vram_used,
        "vram_total_gib": vram_total,
        "ram_used_gib": ram_used,
        "ram_total_gib": ram_total,
        "disk_used_gib": disk_used,
        "disk_total_gib": disk_total,
        "cpu_percent": cpu_percent,
        "cpu_cores": cpu_cores,
        "at": float(clock_fn()),
    }


def check_preflight(
    plan: MachinePlan,
    *,
    disk_free_gib: float,
    vram_total_gib: float | None = None,
) -> str | None:
    """Verify actual VM disk free space and GPU total VRAM before installing engines.

    Returns a deterministic error message on failure, or None when checks pass.
    CPU plans skip the GPU VRAM check.
    """
    if disk_free_gib < plan.disk_need_gib:
        return (
            f"磁盘可用空间不足：当前剩余 {disk_free_gib:.1f} GiB，"
            f"方案需要 {plan.disk_need_gib:.1f} GiB"
        )
    if plan.is_cpu:
        return None
    if vram_total_gib is None:
        return f"无法获取 GPU 显存总量（方案要求 {plan.gpu.id} {plan.gpu.vram_gib:.1f} GiB）"
    min_gpu_vram_gib = plan.gpu.vram_gib * VRAM_REPORT_TOLERANCE
    if vram_total_gib < min_gpu_vram_gib:
        return (
            f"GPU 显存总量不足：实测 {vram_total_gib:.1f} GiB，"
            f"方案要求 {plan.gpu.id} ({plan.gpu.vram_gib:.1f} GiB，最低 {min_gpu_vram_gib:.1f} GiB)"
        )
    model_vram_need_gib = sum(
        float(v)
        for inst in plan.instances
        for v in (inst.entry.get("vram_gib"),)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0
    )
    if model_vram_need_gib > 0 and vram_total_gib < model_vram_need_gib:
        return (
            f"GPU 显存总量不足以加载方案模型：实测 {vram_total_gib:.1f} GiB，"
            f"模型合计需要 {model_vram_need_gib:.1f} GiB"
        )
    return None


def run_preflight(
    plan: MachinePlan,
    *,
    disk_fn: Callable[[], tuple[float, float, float]],
    vram_fn: Callable[[], tuple[float, float]],
) -> str | None:
    """Execute disk preflight first, then GPU VRAM preflight (skipped on CPU plans).

    Any probe failure (e.g. missing nvidia-smi on a GPU plan) is converted into a
    deterministic failure message instead of crashing the agent.
    """
    try:
        _, _, disk_free_gib = disk_fn()
    except Exception as exc:  # noqa: BLE001
        return f"无法检查磁盘可用空间：{exc}"

    if disk_free_gib < plan.disk_need_gib:
        return check_preflight(plan, disk_free_gib=disk_free_gib)
    if plan.is_cpu:
        return None

    try:
        _, vram_total_gib = vram_fn()
    except Exception as exc:  # noqa: BLE001
        return f"无法获取 GPU 显存信息（nvidia-smi 失败）：{exc}"
    return check_preflight(plan, disk_free_gib=disk_free_gib, vram_total_gib=vram_total_gib)
