"""This PC's NVIDIA GPU memory as nvidia-smi reports it (logic layer).

Two queries of the first GPU (index 0), in MiB: the card (`--query-gpu=memory.used,memory.total,name`) and what each
compute process holds on it (`--query-compute-apps=pid,used_memory`). A PC without an NVIDIA card is a normal case
(macOS has no nvidia-smi), so no nvidia-smi, one that does not end within TIMEOUT_S, and an answer that is not the
card's line with both figures (what it prints when it fails: no driver, no device; `[N/A]`, `[Not Supported]`, another
form) are no reading: None, never an error. What it printed decides, whatever its exit code. A process line without
a figure (`[N/A]` where the driver does not count per process) is left out, so its process has no figure; so is every
process when the process query prints no such line.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Callable

GPU_QUERY = ("nvidia-smi", "--id=0", "--query-gpu=memory.used,memory.total,name", "--format=csv,noheader,nounits")
APPS_QUERY = ("nvidia-smi", "--id=0", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits")
TIMEOUT_S = 5.0
_MIB = 2**20
_NUMBER = re.compile(r"^\d+(\.\d+)?$")


@dataclass(frozen=True)
class GpuMemory:
    """The card's name and memory (bytes, as manager/comfy_api.DeviceInfo), and what each compute process holds of it."""

    name: str
    vram_total: int
    vram_used: int
    by_pid: Mapping[int, int]  # pid -> bytes it holds; a process nvidia-smi gives no figure for is not in it


def parse_card(stdout: str) -> tuple[str, int, int] | None:
    """(name, total, used) in bytes from the card query's one line; None when it is not one line with both figures."""
    lines = [line for line in stdout.splitlines() if line.strip()]
    if len(lines) != 1:
        return None
    parts = [p.strip() for p in lines[0].split(",", 2)]  # the name is last: a comma in it stays in it
    if len(parts) != 3 or not parts[2] or not (_NUMBER.match(parts[0]) and _NUMBER.match(parts[1])):
        return None
    used, total, name = parts
    return name, int(float(total) * _MIB), int(float(used) * _MIB)


def parse_apps(stdout: str) -> dict[int, int]:
    """pid -> bytes from the process query; a line that is not `pid, figure` is left out, and a pid listed more than
    once (one line per GPU instance) holds the sum."""
    held: dict[int, int] = {}
    for line in stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2 or not parts[0].isdigit() or not _NUMBER.match(parts[1]):
            continue
        pid = int(parts[0])
        held[pid] = held.get(pid, 0) + int(float(parts[1]) * _MIB)
    return held


def read(*, run_fn: Callable[..., Any] = subprocess.run) -> GpuMemory | None:
    """The first GPU's memory now, or None when nvidia-smi gives no reading of the card."""
    card = parse_card(_answer(GPU_QUERY, run_fn))
    if card is None:
        return None
    name, total, used = card
    return GpuMemory(name=name, vram_total=total, vram_used=used, by_pid=parse_apps(_answer(APPS_QUERY, run_fn)))


def _answer(argv: Sequence[str], run_fn: Callable[..., Any]) -> str:
    """What nvidia-smi printed; nothing when it is not there or did not end in time."""
    try:
        return run_fn(list(argv), capture_output=True, text=True, timeout=TIMEOUT_S, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return ""
