"""Unit tests for manager/gpu_memory.py: this PC's GPU memory from nvidia-smi's two queries, and no reading
wherever nvidia-smi gives none."""

from __future__ import annotations

import subprocess
import unittest
from collections.abc import Mapping
from typing import Any

from manager.gpu_memory import APPS_QUERY, GPU_QUERY, TIMEOUT_S, GpuMemory, read

MIB = 2**20
# (exit code, output) of each query, as nvidia-smi printed them: this PC (RTX 3090, a browser and a system monitor on
# it, recorded 2026-11-27); a Windows laptop, whose WDDM driver gives no per-process figure; a unified-memory card that
# gives no card figure; no device; no driver.
THIS_PC = {GPU_QUERY: (0, "899, 24576, NVIDIA GeForce RTX 3090\n"), APPS_QUERY: (0, "20825, 345\n62375, 51\n")}
WDDM = {GPU_QUERY: (0, "1843, 8192, NVIDIA GeForce RTX 3070 Laptop GPU\n"), APPS_QUERY: (0, "11432, [N/A]\n9120, [N/A]\n")}
UNIFIED = {GPU_QUERY: (0, "[N/A], [N/A], NVIDIA GH200 480GB\n"), APPS_QUERY: (0, "")}
NO_DEVICE = {GPU_QUERY: (6, "No devices were found\n"), APPS_QUERY: (6, "No devices were found\n")}
NO_DRIVER_TEXT = "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest NVIDIA driver is installed and running.\n"
NO_DRIVER = {GPU_QUERY: (9, NO_DRIVER_TEXT), APPS_QUERY: (9, NO_DRIVER_TEXT)}


def _smi(answers: Mapping[tuple[str, ...], Any], calls: list[tuple[str, ...]] | None = None):
    """nvidia-smi answering each query with (exit code, output), or raising the exception it is given."""

    def run(argv: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if calls is not None:
            calls.append(tuple(argv))
        assert kw == {"capture_output": True, "text": True, "timeout": TIMEOUT_S, "check": False}, kw
        answer = answers[tuple(argv)]
        if isinstance(answer, BaseException):
            raise answer
        code, out = answer
        return subprocess.CompletedProcess(argv, code, out, "")

    return run


class TestGpuMemory(unittest.TestCase):
    def test_the_card_and_what_each_process_holds_of_it(self) -> None:
        calls: list[tuple[str, ...]] = []
        self.assertEqual(
            read(run_fn=_smi(THIS_PC, calls)),
            GpuMemory("NVIDIA GeForce RTX 3090", 24576 * MIB, 899 * MIB, {20825: 345 * MIB, 62375: 51 * MIB}),
        )
        self.assertEqual(calls, [GPU_QUERY, APPS_QUERY])  # the first GPU only, both queries
        # a process without a figure is left out; a pid on several GPU instances holds their sum; a name keeps its commas
        self.assertEqual(read(run_fn=_smi(WDDM)), GpuMemory("NVIDIA GeForce RTX 3070 Laptop GPU", 8192 * MIB, 1843 * MIB, {}))
        split = {GPU_QUERY: (0, "4000, 81920, NVIDIA A100, MIG 3g.40gb\n"), APPS_QUERY: (0, "4242, 1000\n4242, 500\n")}
        self.assertEqual(read(run_fn=_smi(split)), GpuMemory("NVIDIA A100, MIG 3g.40gb", 81920 * MIB, 4000 * MIB, {4242: 1500 * MIB}))
        # the process query failing leaves the card's reading, with no process figure
        self.assertEqual(read(run_fn=_smi({**THIS_PC, APPS_QUERY: (1, "Unknown Error\n")})).by_pid, {})

    def test_no_reading_where_nvidia_smi_gives_none(self) -> None:
        cases = {
            "not installed (macOS)": {GPU_QUERY: FileNotFoundError(2, "No such file or directory", "nvidia-smi")},
            "does not end": {GPU_QUERY: subprocess.TimeoutExpired(list(GPU_QUERY), TIMEOUT_S)},
            "no device": NO_DEVICE,
            "no driver": NO_DRIVER,
            "no card figures": UNIFIED,
            "nothing printed": {GPU_QUERY: (0, "")},
            "another form": {GPU_QUERY: (0, "899 MiB, 24576 MiB, NVIDIA GeForce RTX 3090\n")},
        }
        for case, answers in cases.items():
            with self.subTest(case=case):
                calls: list[tuple[str, ...]] = []
                self.assertIsNone(read(run_fn=_smi(answers, calls)))
                self.assertEqual(calls, [GPU_QUERY])  # no card: the processes are not asked


if __name__ == "__main__":
    unittest.main()
