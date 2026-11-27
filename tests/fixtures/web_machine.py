"""The A100 the user started from the Colab web page in the 2026-11-27 probe (logic §3), as the manager's
inspection reads it: what its nvidia-smi and /proc/meminfo printed, and what the inspection script prints there
(manager/vm_inspect.py INSPECT_SCRIPT). One copy for the inspection's unit tests, the server tests, and the
zero-unit take-over run."""

from __future__ import annotations

import json

# nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits: (exit code, output)
SMI_A100_PROBE = (0, "NVIDIA A100-SXM4-80GB, 81920, 0\n")
# /proc/meminfo: the probe's 167 GiB machine (MemTotal, as the logic records it)
MEMINFO_PROBE = "MemTotal:       175112192 kB\nMemAvailable:   170000000 kB\n"
# os.statvfs("/content"): about 236 GiB, 230 free
DISK_PROBE = {"total_bytes": 253_000_000_000, "free_bytes": 247_000_000_000}


def probe_inspection_output() -> str:
    """The inspection script's line on that machine: one GPU, nothing of the manager on it."""
    return json.dumps({
        "nvidia_smi": {"returncode": SMI_A100_PROBE[0], "stdout": SMI_A100_PROBE[1], "stderr": ""},
        "meminfo": MEMINFO_PROBE,
        "disk": DISK_PROBE,
        "agent_pid": None,
        "status_deployment_id": None,
        "leftovers": [],
    }) + "\n"
