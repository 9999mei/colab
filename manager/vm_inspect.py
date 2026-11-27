"""Read-only inspection of a Colab VM the manager does not manage yet (logic layer).

One `python3 -c` script runs on the VM (a Linux runtime) over an SSH connection the caller opened. It writes
nothing there: no file opened for writing, no directory made, no lock taken. It reports what it read, raw
where the manager can parse it here:
  - `nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader,nounits`: its exit code and
    output, or null when the command does not exist;
  - `/proc/meminfo` as text;
  - `os.statvfs("/content")`: total and free bytes;
  - the pid holding the agent's lock, from the kernel's lock table (vm.LOCK_HOLDER_SRC);
  - the agent's status file's deployment id, when there is one;
  - which of the agent's directory and the model caches exist and are not empty.
parse_inspection turns that into an Inspection, or raises InspectionError naming what could not be measured.
Whether a machine may be taken over is decided by the caller (manager/takeover.py), not here.
"""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass
from typing import Any

from agent.resources import parse_meminfo
from manager import vm
from manager.ssh_link import MachineSshTarget, SshLink

INSPECT_TIMEOUT_S = 30.0
NVIDIA_SMI_TIMEOUT_S = 20

INSPECT_SCRIPT = "\n".join(
    [
        "import json, os, subprocess, sys",
        vm.LOCK_HOLDER_SRC,
        "lock_path, locks_path, status_path, meminfo_path, disk_path, smi_timeout = sys.argv[1:7]",
        "out = {}",
        "try:",
        "    p = subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total,memory.used',"
        " '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=float(smi_timeout))",
        "    out['nvidia_smi'] = {'returncode': p.returncode, 'stdout': p.stdout, 'stderr': p.stderr[-2000:]}",
        "except FileNotFoundError:",
        "    out['nvidia_smi'] = None",
        "except subprocess.TimeoutExpired:",
        "    out['nvidia_smi'] = {'returncode': None, 'stdout': '', 'stderr': 'timed out after %s s' % smi_timeout}",
        "try:",
        "    with open(meminfo_path) as f:",
        "        out['meminfo'] = f.read()",
        "except OSError as e:",
        "    out['meminfo'] = {'error': str(e)}",
        "try:",
        "    st = os.statvfs(disk_path)",
        "    out['disk'] = {'total_bytes': st.f_blocks * st.f_frsize, 'free_bytes': st.f_bavail * st.f_frsize}",
        "except OSError as e:",
        "    out['disk'] = {'error': str(e)}",
        "try:",
        "    out['agent_pid'] = lock_holder(lock_path, locks_path)",
        "except (OSError, ValueError) as e:",
        "    out['agent_pid'] = {'error': str(e)}",
        "try:",
        "    with open(status_path) as f:",
        "        doc = json.load(f)",
        "    dep = doc.get('deployment_id') if isinstance(doc, dict) else None",
        "    out['status_deployment_id'] = dep if isinstance(dep, str) else None",
        "except FileNotFoundError:",
        "    out['status_deployment_id'] = None",
        "except (OSError, ValueError):",
        "    out['status_deployment_id'] = None",
        "out['leftovers'] = [p for p in sys.argv[7:] if os.path.isdir(p) and os.listdir(p)]",
        "print(json.dumps(out))",
    ]
)


class InspectionError(vm.VmProtocolError):
    """The VM could not be measured: the text names what is missing or malformed."""


@dataclass(frozen=True)
class GpuReading:
    name: str
    total_mib: float
    used_mib: float


@dataclass(frozen=True)
class Inspection:
    gpus: tuple[GpuReading, ...]  # empty: no NVIDIA GPU answered
    gpu_note: str | None  # why none answered: nvidia-smi missing, or its exit code and message
    ram_total_gib: float
    disk_total_bytes: int
    disk_free_bytes: int
    agent_pid: int | None  # holder of the agent's lock; None: no agent runs
    agent_deployment_id: str | None  # the agent's status file, when present and readable
    leftovers: tuple[str, ...]  # non-empty among the agent's directory and the model caches


_KEYS = frozenset({"nvidia_smi", "meminfo", "disk", "agent_pid", "status_deployment_id", "leftovers"})
_NUMBER = re.compile(r"^\d+(\.\d+)?$")


def inspect_args() -> list[str]:
    """The script's arguments: the paths it reads on the VM."""
    return [vm.AGENT_LOCK_PATH, "/proc/locks", vm.AGENT_STATUS_PATH, "/proc/meminfo", "/content",
            str(NVIDIA_SMI_TIMEOUT_S), vm.AGENT_DIR, *vm.MODEL_CACHE_ROOTS]


def inspect(ssh: SshLink, target: MachineSshTarget) -> Inspection:
    """Run the script over the caller's open connection and parse what it printed."""
    cmd = f"python3 -c {shlex.quote(INSPECT_SCRIPT)} " + " ".join(shlex.quote(a) for a in inspect_args())
    return parse_inspection(ssh.run(target, cmd, timeout=INSPECT_TIMEOUT_S))


def parse_inspection(raw: str) -> Inspection:
    try:
        doc = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InspectionError(f"检查脚本的输出不是 JSON：{exc}；输出：{raw[:200]!r}") from exc
    if not isinstance(doc, dict) or set(doc) != _KEYS:
        got = sorted(doc) if isinstance(doc, dict) else type(doc).__name__
        raise InspectionError(f"检查脚本的输出字段不符：{got}，应为 {sorted(_KEYS)}")
    gpus, note = _gpus(doc["nvidia_smi"])
    disk = _field(doc, "disk", dict)
    total, free = disk.get("total_bytes"), disk.get("free_bytes")
    if not (isinstance(total, int) and isinstance(free, int) and 0 <= free <= total):
        raise InspectionError(f"无法读取 /content 的磁盘大小：{disk}")
    pid = doc["agent_pid"]
    if isinstance(pid, dict):
        raise InspectionError(f"无法读取内核锁表 /proc/locks，判断不了是否有代理在运行：{pid.get('error')}")
    if pid is not None and not isinstance(pid, int):
        raise InspectionError(f"代理锁的持有者不是进程号：{pid!r}")
    dep = doc["status_deployment_id"]
    leftovers = doc["leftovers"]
    if not (dep is None or isinstance(dep, str)) or not (
        isinstance(leftovers, list) and all(isinstance(p, str) for p in leftovers)
    ):
        raise InspectionError(f"检查脚本的输出字段类型不符：status_deployment_id={dep!r} leftovers={leftovers!r}")
    return Inspection(
        gpus=gpus,
        gpu_note=note,
        ram_total_gib=_ram_total_gib(doc["meminfo"]),
        disk_total_bytes=total,
        disk_free_bytes=free,
        agent_pid=pid,
        agent_deployment_id=dep,
        leftovers=tuple(leftovers),
    )


def _field(doc: dict[str, Any], key: str, kind: type) -> Any:
    value = doc[key]
    if isinstance(value, dict) and set(value) == {"error"}:
        raise InspectionError(f"检查脚本读取 {key} 失败：{value['error']}")
    if not isinstance(value, kind):
        raise InspectionError(f"检查脚本的 {key} 不是 {kind.__name__}：{value!r}")
    return value


def _ram_total_gib(meminfo: Any) -> float:
    text = meminfo if isinstance(meminfo, str) else _field({"meminfo": meminfo}, "meminfo", str)
    try:
        return parse_meminfo(text)[1]
    except ValueError as exc:
        raise InspectionError(f"无法从 /proc/meminfo 读出内存总量：{exc}") from exc


def _gpus(smi: Any) -> tuple[tuple[GpuReading, ...], str | None]:
    """The NVIDIA GPUs nvidia-smi reported. No command, a non-zero exit (no driver, no device) or no line is
    no GPU, with the reason kept; a run that did not end, or a GPU whose memory figures are not numbers
    ([N/A], [Not Supported]), cannot be measured."""
    if smi is None:
        return (), "nvidia-smi 不存在"
    if not (isinstance(smi, dict) and set(smi) == {"returncode", "stdout", "stderr"}):
        raise InspectionError(f"nvidia-smi 的结果字段不符：{smi!r}")
    if smi["returncode"] is None:
        raise InspectionError(f"nvidia-smi 没有结束：{smi['stderr']}")
    if smi["returncode"] != 0:
        said = (smi["stdout"] or smi["stderr"] or "").strip().splitlines()
        return (), f"nvidia-smi 退出码 {smi['returncode']}：{said[0] if said else '无输出'}"
    readings: list[GpuReading] = []
    for line in smi["stdout"].splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.rsplit(",", 2)]
        if len(parts) != 3 or not parts[0]:
            raise InspectionError(f"nvidia-smi 的输出行无法解析：{line!r}")
        name, total, used = parts
        for label, value in (("显存总量", total), ("已用显存", used)):
            if not _NUMBER.match(value):
                raise InspectionError(f"nvidia-smi 没有给出 {name} 的{label}（{value}）")
        readings.append(GpuReading(name=name, total_mib=float(total), used_mib=float(used)))
    if not readings:
        return (), "nvidia-smi 没有列出任何 GPU"
    return tuple(readings), None
