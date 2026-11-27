"""Unit tests for manager/vm_inspect.py: the read-only inspection script, run here against recorded VM outputs,
and its strict parser.

The script runs on a Colab VM (Linux). Here it runs as written, against a temp tree laid out like the VM, a
fake `nvidia-smi` that prints a recorded output, and a lock table in the kernel's format. On Linux (the gate's
container) one test also reads the real `/proc/locks` and `/proc/meminfo` with a real flock holder.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from manager.vm_inspect import INSPECT_SCRIPT, GpuReading, InspectionError, inspect_args, parse_inspection
from tests.fixtures.locks import hold_flock, lock_key
from tests.fixtures.web_machine import MEMINFO_PROBE, SMI_A100_PROBE

# nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits, as Colab machines print it.
# The A100 of the 2026-11-27 probe (SMI_A100_PROBE, tests/fixtures/web_machine.py); the L4 of the paid run
# (.pp/tmp/paid/rt_a_llm.log:177, recorded with the driver and units: "NVIDIA L4, 580.82.07, 23034 MiB, 19794 MiB").
SMI_L4_PAID = (0, "NVIDIA L4, 23034, 19794\n")
SMI_TWO = (0, "NVIDIA L4, 23034, 0\nNVIDIA L4, 23034, 0\n")
# The forms when a value or the device is missing (NVIDIA's own texts for these exit codes).
SMI_NA_USED = (0, "NVIDIA A100-SXM4-80GB, 81920, [N/A]\n")
SMI_NOT_SUPPORTED = (0, "NVIDIA A100-SXM4-80GB, [Not Supported], 0\n")
SMI_NO_DEVICE = (6, "No devices were found\n")
SMI_NO_DRIVER = (
    9,
    "NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver. Make sure that the latest "
    "NVIDIA driver is installed and running.\n",
)
SMI_EMPTY = (0, "")
# /proc/meminfo: the probe's 167 GiB machine (MEMINFO_PROBE, tests/fixtures/web_machine.py), and the head of a
# real file (the gate's Linux container, 2026-11-27).
MEMINFO_LINUX = (
    "MemTotal:        8024472 kB\nMemFree:         4683692 kB\nMemAvailable:    7261112 kB\n"
    "Buffers:          822460 kB\nCached:          1805716 kB\n"
)
# A /proc/locks line as the kernel printed it in the gate's Linux container on overlayfs (2026-11-27), for a
# flock held by pid 1: "5: FLOCK  ADVISORY  WRITE 1 00:40:293279 0 EOF". The tests put the temp lock file's own
# device and inode in that layout.
LOCKS_LINE = "5: FLOCK  ADVISORY  WRITE {pid} {key} 0 EOF\n"
LOCKS_WAITER = "5: -> FLOCK  ADVISORY  WRITE {pid} {key} 0 EOF\n"
LOCKS_POSIX = "1: POSIX  ADVISORY  WRITE 812 00:16:1043 0 EOF\n"


class _Vm:
    """A temp tree laid out like a Colab VM's /content, a lock table file, a meminfo file, and a fake
    nvidia-smi (none when `smi` is None)."""

    def __init__(self, root: Path, smi: tuple[int, str] | str | None, *, meminfo: str = MEMINFO_PROBE,
                 smi_timeout: str = "20") -> None:
        self.smi_timeout = smi_timeout
        self.root = root
        self.content = root / "content"
        self.agent = self.content / "colab-agent"
        self.lock = self.agent / "agent.lock"
        self.status = self.agent / "status.json"
        self.locks = root / "proc-locks"
        self.meminfo = root / "proc-meminfo"
        self.models = self.content / "models"
        self.runtime = self.content / "comfy-runtime"
        self.io = self.content / "comfy-io"
        self.content.mkdir()
        self.locks.write_text("", encoding="utf-8")
        self.meminfo.write_text(meminfo, encoding="utf-8")
        self.bin = root / "bin"
        self.bin.mkdir()
        if smi is not None:
            tool = self.bin / "nvidia-smi"
            if isinstance(smi, str):  # a shell body standing in for nvidia-smi
                tool.write_text(f"#!/bin/sh\n{smi}\n", encoding="utf-8")
            else:
                rc, out = smi
                tool.write_text(f"#!/bin/sh\ncat <<'RECORDED'\n{out}RECORDED\nexit {rc}\n", encoding="utf-8")
            tool.chmod(0o755)

    def args(self) -> list[str]:
        return [str(self.lock), str(self.locks), str(self.status), str(self.meminfo), str(self.content),
                self.smi_timeout, str(self.agent), str(self.models), str(self.runtime), str(self.io)]

    def run_script(self) -> str:
        proc = subprocess.run(
            [sys.executable, "-c", INSPECT_SCRIPT, *self.args()],
            env={"PATH": f"{self.bin}:/usr/bin:/bin"}, capture_output=True, text=True, timeout=60, check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"the script failed: {proc.stderr}")
        return proc.stdout


def _tree(root: Path) -> dict[str, str]:
    """Every entry under root with its kind, size, mtime, and content hash."""
    out: dict[str, str] = {}
    for dirpath, dirnames, filenames in os.walk(root):
        for name in dirnames:
            p = Path(dirpath, name)
            out[str(p)] = f"dir {p.stat().st_mtime_ns}"
        for name in filenames:
            p = Path(dirpath, name)
            out[str(p)] = f"file {p.stat().st_size} {p.stat().st_mtime_ns} {hashlib.sha256(p.read_bytes()).hexdigest()}"
    return out


class TestInspectionScript(unittest.TestCase):
    def _inspect(self, smi: tuple[int, str] | None, **kw):
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), smi, **kw)
            return parse_inspection(vm.run_script())

    def test_the_probes_a100(self) -> None:
        insp = self._inspect(SMI_A100_PROBE)
        self.assertEqual(insp.gpus, (GpuReading("NVIDIA A100-SXM4-80GB", 81920.0, 0.0),))
        self.assertIsNone(insp.gpu_note)
        self.assertEqual(insp.ram_total_gib, 167.0)
        self.assertGreater(insp.disk_total_bytes, 0)
        self.assertLessEqual(insp.disk_free_bytes, insp.disk_total_bytes)
        self.assertEqual((insp.agent_pid, insp.agent_deployment_id, insp.leftovers), (None, None, ()))

    def test_the_paid_runs_l4_and_two_gpus(self) -> None:
        self.assertEqual(self._inspect(SMI_L4_PAID).gpus, (GpuReading("NVIDIA L4", 23034.0, 19794.0),))
        self.assertEqual(len(self._inspect(SMI_TWO).gpus), 2)

    def test_no_nvidia_gpu_in_each_form(self) -> None:
        cases = {
            None: "nvidia-smi 不存在",
            SMI_NO_DEVICE: "nvidia-smi 退出码 6：No devices were found",
            SMI_NO_DRIVER: "nvidia-smi 退出码 9：NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.",
            SMI_EMPTY: "nvidia-smi 没有列出任何 GPU",
        }
        for smi, note in cases.items():
            with self.subTest(smi=smi):
                insp = self._inspect(smi)
                self.assertEqual(insp.gpus, ())
                self.assertTrue((insp.gpu_note or "").startswith(note), insp.gpu_note)

    def test_an_nvidia_smi_that_hangs_cannot_be_measured(self) -> None:
        with self.assertRaisesRegex(InspectionError, "nvidia-smi 没有结束：timed out after 1 s"):
            self._inspect("exec sleep 30", smi_timeout="1")

    def test_a_gpu_memory_figure_that_is_not_a_number_cannot_be_measured(self) -> None:
        with self.assertRaisesRegex(InspectionError, r"nvidia-smi 没有给出 NVIDIA A100-SXM4-80GB 的已用显存（\[N/A\]）"):
            self._inspect(SMI_NA_USED)
        with self.assertRaisesRegex(InspectionError, r"显存总量（\[Not Supported\]）"):
            self._inspect(SMI_NOT_SUPPORTED)

    def test_meminfo_real_and_missing(self) -> None:
        self.assertEqual(self._inspect(SMI_A100_PROBE, meminfo=MEMINFO_LINUX).ram_total_gib, 7.65)
        with self.assertRaisesRegex(InspectionError, "无法从 /proc/meminfo 读出内存总量"):
            self._inspect(SMI_A100_PROBE, meminfo="MemFree: 1 kB\n")

    def test_the_agent_is_read_from_the_lock_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), SMI_A100_PROBE)
            vm.agent.mkdir()
            vm.lock.write_text("4242\n", encoding="utf-8")
            vm.status.write_text(json.dumps({"deployment_id": "d-old", "updated_at": 1.0}), encoding="utf-8")
            key = lock_key(vm.lock)
            cases = [
                (LOCKS_POSIX + LOCKS_LINE.format(pid=4242, key=key), 4242),
                (LOCKS_WAITER.format(pid=99, key=key), None),  # a waiter is not the holder
                (LOCKS_LINE.format(pid=4242, key="00:40:1"), None),  # another file's lock
                ("", None),  # nothing locked
            ]
            for table, pid in cases:
                with self.subTest(table=table):
                    vm.locks.write_text(table, encoding="utf-8")
                    insp = parse_inspection(vm.run_script())
                    self.assertEqual(insp.agent_pid, pid)
                    self.assertEqual(insp.agent_deployment_id, "d-old")
                    self.assertEqual(insp.leftovers, (str(vm.agent),))

    def test_no_lock_file_means_no_agent_and_the_table_is_not_needed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), SMI_A100_PROBE)
            vm.locks.unlink()
            self.assertIsNone(parse_inspection(vm.run_script()).agent_pid)

    def test_an_unreadable_lock_table_cannot_tell_whether_an_agent_runs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), SMI_A100_PROBE)
            vm.agent.mkdir()
            vm.lock.write_text("", encoding="utf-8")
            vm.locks.unlink()
            with self.assertRaisesRegex(InspectionError, "无法读取内核锁表 /proc/locks"):
                parse_inspection(vm.run_script())

    def test_leftovers_are_the_non_empty_ones(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), SMI_A100_PROBE)
            (vm.models / "vllm").mkdir(parents=True)
            vm.runtime.mkdir()  # empty: not a leftover
            (vm.io / "d-old").mkdir(parents=True)
            self.assertEqual(parse_inspection(vm.run_script()).leftovers, (str(vm.models), str(vm.io)))

    def test_the_script_writes_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), SMI_A100_PROBE)
            vm.agent.mkdir()
            vm.lock.write_text("4242\n", encoding="utf-8")
            vm.status.write_text("{not json", encoding="utf-8")
            vm.locks.write_text(LOCKS_LINE.format(pid=4242, key=lock_key(vm.lock)), encoding="utf-8")
            (vm.models / "vllm" / "w").mkdir(parents=True)
            before = _tree(Path(td))
            insp = parse_inspection(vm.run_script())
            self.assertEqual(_tree(Path(td)), before)
            self.assertEqual((insp.agent_pid, insp.agent_deployment_id), (4242, None))

    def test_the_vm_paths(self) -> None:
        self.assertEqual(
            inspect_args(),
            ["/content/colab-agent/agent.lock", "/proc/locks", "/content/colab-agent/status.json", "/proc/meminfo",
             "/content", "20", "/content/colab-agent", "/content/models", "/content/comfy-runtime", "/content/comfy-io"],
        )

    @unittest.skipUnless(Path("/proc/locks").is_file(), "Linux only: the kernel's lock table and /proc/meminfo")
    def test_the_real_lock_table_and_meminfo(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vm = _Vm(Path(td), SMI_A100_PROBE)
            vm.agent.mkdir()
            holder = hold_flock(self, vm.lock)
            args = vm.args()
            args[1], args[3] = "/proc/locks", "/proc/meminfo"
            proc = subprocess.run([sys.executable, "-c", INSPECT_SCRIPT, *args],
                                  env={"PATH": f"{vm.bin}:/usr/bin:/bin"}, capture_output=True, text=True, timeout=60)
            insp = parse_inspection(proc.stdout)
            self.assertEqual(insp.agent_pid, holder.pid)
            self.assertGreater(insp.ram_total_gib, 0)


class TestParser(unittest.TestCase):
    GOOD = {
        "nvidia_smi": {"returncode": 0, "stdout": "NVIDIA A100-SXM4-80GB, 81920, 0\n", "stderr": ""},
        "meminfo": MEMINFO_PROBE,
        "disk": {"total_bytes": 253403070464, "free_bytes": 246960619520},
        "agent_pid": None,
        "status_deployment_id": None,
        "leftovers": [],
    }

    def _parse(self, **changes):
        return parse_inspection(json.dumps({**self.GOOD, **changes}))

    def test_good(self) -> None:
        self.assertEqual(self._parse().disk_free_bytes, 246960619520)

    def test_every_malformed_or_missing_field_is_named(self) -> None:
        cases = [
            ("not json", "检查脚本的输出不是 JSON"),
            (json.dumps({k: v for k, v in self.GOOD.items() if k != "disk"}), "检查脚本的输出字段不符"),
            (json.dumps({**self.GOOD, "extra": 1}), "检查脚本的输出字段不符"),
            (json.dumps({**self.GOOD, "disk": {"error": "No such file or directory"}}), "检查脚本读取 disk 失败：No such file"),
            (json.dumps({**self.GOOD, "disk": {"total_bytes": 1, "free_bytes": 2}}), "无法读取 /content 的磁盘大小"),
            (json.dumps({**self.GOOD, "meminfo": {"error": "Permission denied"}}), "检查脚本读取 meminfo 失败"),
            (json.dumps({**self.GOOD, "agent_pid": {"error": "Permission denied"}}), "无法读取内核锁表"),
            (json.dumps({**self.GOOD, "agent_pid": "12"}), "代理锁的持有者不是进程号"),
            (json.dumps({**self.GOOD, "nvidia_smi": {"returncode": 0}}), "nvidia-smi 的结果字段不符"),
            (json.dumps({**self.GOOD, "nvidia_smi": {"returncode": 0, "stdout": "garbage\n", "stderr": ""}}),
             "nvidia-smi 的输出行无法解析"),
            (json.dumps({**self.GOOD, "leftovers": [1]}), "检查脚本的输出字段类型不符"),
        ]
        for raw, text in cases:
            with self.subTest(raw=raw[:60]):
                with self.assertRaisesRegex(InspectionError, text):
                    parse_inspection(raw)

    def test_an_nvidia_smi_that_did_not_end_cannot_be_measured(self) -> None:
        with self.assertRaisesRegex(InspectionError, "nvidia-smi 没有结束：timed out after 20 s"):
            self._parse(nvidia_smi={"returncode": None, "stdout": "", "stderr": "timed out after 20 s"})


if __name__ == "__main__":
    unittest.main()
