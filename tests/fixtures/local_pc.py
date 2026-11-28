"""A local ComfyUI as a PC answers it: reachable or not, its device, its queue, and its node definitions with
the files it lists; and the project's runtime on that PC (`PcRuntime`): set up or not, its process, what was started
and ended, and the PC's NVIDIA card (`PcGpu`) as its nvidia-smi answers. `connect` (settings saved) and `restarted`
(settings stored, manager start) wire a real LocalComfy (manager/local_comfy.py) to them, so tests and the fixture
builders show what the backend decides from such answers.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from manager import gpu_memory
from manager.catalog import CatalogStore
from manager.comfy_api import ComfyApiError, DeviceInfo, NodeMissing
from manager.contract import LocalComfyRequest
from manager.gpu_memory import GpuMemory
from manager.local_comfy import DEFAULT_URL, LocalComfy
from manager.local_runtime import RuntimeProcess
from manager.procs import EndResult
from manager.proxy import TcpUpstream
from manager.store import JsonStore

RTX_3090 = DeviceInfo("NVIDIA GeForce RTX 3090", 24 * 2**30, 13 * 2**30)

# The loader classes of the bundled workflows: (input that holds the file, models folder ComfyUI lists it from).
LOADERS: dict[str, tuple[str, str]] = {
    "UNETLoader": ("unet_name", "diffusion_models"),
    "CLIPLoader": ("clip_name", "text_encoders"),
    "VAELoader": ("vae_name", "vae"),
    "LoraLoaderModelOnly": ("lora_name", "loras"),
    "LoadDA3Model": ("model_name", "geometry_estimation"),
    "ModelPatchLoader": ("name", "model_patches"),
    "LatentUpscaleModelLoader": ("model_name", "latent_upscale_models"),
}

# What the user's PC has under its models folder: the Qwen-Image 2.1 int8 files and the official prompt-enhancer
# files, none of the Heretic enhancer, SeedVR2, or MiniMax H3 files the bundled workflows name.
USER_PC_FILES: dict[str, list[str]] = {
    "diffusion_models": ["qwen-image-2.1-UC-int8_convrot.safetensors", "qwen_image_2.1_int8_convrot.safetensors"],
    "text_encoders": [
        "qwen3.5_9b_qwen_image_2.1_pe_i2i.int8_convrot.safetensors",
        "qwen3.5_9b_qwen_image_2.1_pe_t2i.int8_convrot.safetensors",
        "qwen3vl_8b_int8_convrot.safetensors",
    ],
    "vae": ["qwen_image_2.1_vae_bf16.safetensors"],
}
# What the user chose in the settings for the two Qwen-Image roles whose bundled file the PC does not have.
USER_PC_CHOICES: dict[str, dict[str, str]] = {
    "qwen-image-2.1-uc": {
        "unet_gguf": "qwen-image-2.1-UC-int8_convrot.safetensors",
        "clip": "qwen3vl_8b_int8_convrot.safetensors",
    }
}


class LocalPc:
    """The JSON API of one local ComfyUI: the three calls the connection makes."""

    def __init__(
        self,
        files: Mapping[str, Sequence[str]],
        *,
        device: DeviceInfo = RTX_3090,
        reachable: bool = True,
        queue: tuple[int, int] = (0, 0),
        missing_classes: Sequence[str] = (),
    ) -> None:
        self.files = {folder: list(names) for folder, names in files.items()}
        self.device = device
        self.reachable = reachable
        self.queue = queue
        self.missing_classes = set(missing_classes)
        self.calls: list[str] = []

    def _answer(self, what: str) -> None:
        self.calls.append(what)
        if not self.reachable:
            raise ComfyApiError(f"实例不可达（GET {what}）：[Errno 111] Connection refused")

    def queue_counts(self, upstream: TcpUpstream, *, timeout: float) -> tuple[int, int]:
        self._answer("/queue")
        return self.queue

    def system_stats(self, upstream: TcpUpstream, *, timeout: float) -> DeviceInfo:
        self._answer("/system_stats")
        return self.device

    def free_memory(self, upstream: TcpUpstream, *, timeout: float) -> None:
        self._answer("/free")

    def object_info(self, upstream: TcpUpstream, class_type: str, *, timeout: float) -> dict[str, Any]:
        self._answer(f"/object_info/{class_type}")
        if class_type in self.missing_classes:
            raise NodeMissing(f"实例上没有节点 {class_type}")
        if class_type in NODE_CLASS_MAPPINGS:  # the bundled entry node: its own definition, as ComfyUI returns it
            return json.loads(json.dumps({"input": NODE_CLASS_MAPPINGS[class_type].INPUT_TYPES()}))
        if class_type in LOADERS:
            field, folder = LOADERS[class_type]
            return {"input": {"required": {field: [list(self.files.get(folder, [])), {}]}}}
        raise NodeMissing(f"实例上没有节点 {class_type}")


class PcGpu:
    """The PC's NVIDIA card as its nvidia-smi answers (MiB, the form manager/gpu_memory.py reads): the desktop's
    programs hold `desktop_mib`, and the project's runtime holds `runtime_mib` while its process runs."""

    DESKTOP_PID = 2817

    def __init__(self, *, desktop_mib: int = 1024, runtime_mib: int = 10957, total_mib: int = 24576) -> None:
        self.desktop_mib, self.runtime_mib, self.total_mib = desktop_mib, runtime_mib, total_mib

    def read(self, process: RuntimeProcess | None) -> GpuMemory | None:
        held = [(self.DESKTOP_PID, self.desktop_mib)] + ([(process.pid, self.runtime_mib)] if process is not None else [])
        answers = {
            gpu_memory.GPU_QUERY: f"{sum(mib for _pid, mib in held)}, {self.total_mib}, NVIDIA GeForce RTX 3090\n",
            gpu_memory.APPS_QUERY: "".join(f"{pid}, {mib}\n" for pid, mib in held),
        }
        return gpu_memory.read(run_fn=lambda argv, **_kw: subprocess.CompletedProcess(argv, 0, answers[tuple(argv)], ""))


class PcRuntime:
    """The project's runtime on the PC, as LocalComfy uses manager/local_runtime.LocalRuntime: starting it makes
    its process run (the PC's ComfyUI answers only once the test says so, as a real one loads first); ending it
    makes the PC's ComfyUI stop answering. The PC has no NVIDIA reading unless it is given `gpu`."""

    def __init__(
        self, pc: LocalPc | None = None, *, available: bool = False, port: int | None = None, pid: int = 4242, gpu: PcGpu | None = None
    ) -> None:
        self.pc = pc
        self.gpu_card = gpu
        self.is_set_up = available
        self.process = RuntimeProcess(pid, port) if port is not None else None
        self.taken: set[int] = set()  # ports something else listens on
        self.spawned: list[int] = []
        self.ended = 0
        self.stuck = False  # still there after SIGTERM and SIGKILL
        self.ps_error: str | None = None
        self.spawn_error: str | None = None

    def available(self) -> bool:
        return self.is_set_up

    def find(self) -> RuntimeProcess | None:
        if self.ps_error is not None:
            raise RuntimeError(self.ps_error)
        return self.process

    def gpu(self) -> GpuMemory | None:
        return self.gpu_card.read(self.process) if self.gpu_card is not None else None

    def port_in_use(self, port: int) -> bool:
        return port in self.taken

    def spawn(self, port: int) -> RuntimeProcess:
        if self.spawn_error is not None:
            raise RuntimeError(self.spawn_error)
        self.spawned.append(port)
        self.process = RuntimeProcess(5151, port)
        return self.process

    def end(self) -> EndResult:
        self.ended += 1
        pids = (self.process.pid,) if self.process is not None else ()
        if self.stuck:
            return EndResult(found=pids, signalled=pids, remaining=pids)
        self.process = None
        if self.pc is not None:
            self.pc.reachable = False
        return EndResult(found=pids, signalled=pids, remaining=())


def _local(directory: Path, pc: LocalPc, catalog_store: CatalogStore, project_root: Path, runtime: PcRuntime | None) -> LocalComfy:
    return LocalComfy(
        store=JsonStore(directory / "local_comfy.json"),
        catalog_store=catalog_store,
        project_root=project_root,
        runtime=runtime or PcRuntime(pc),
        queue_fn=pc.queue_counts,
        stats_fn=pc.system_stats,
        info_fn=pc.object_info,
        free_fn=pc.free_memory,
    )


def connect(
    directory: Path,
    pc: LocalPc,
    catalog_store: CatalogStore,
    project_root: Path,
    *,
    weights: Mapping[str, Mapping[str, str | None]] | None = None,
    enabled: bool = True,
    url: str = DEFAULT_URL,
    runtime: PcRuntime | None = None,
) -> LocalComfy:
    """A LocalComfy that has been saved with these settings from the default (off) and has looked at `pc` once; the
    project's runtime is `runtime`, or one that is not set up. Saving them on starts a runtime the page may start."""
    local = _local(directory, pc, catalog_store, project_root, runtime)
    local.save(LocalComfyRequest(enabled=enabled, url=url, weights={m: dict(r) for m, r in (weights or {}).items()}))
    return local


def restarted(
    directory: Path,
    pc: LocalPc,
    catalog_store: CatalogStore,
    project_root: Path,
    *,
    weights: Mapping[str, Mapping[str, str]] | None = None,
    url: str = DEFAULT_URL,
    runtime: PcRuntime | None = None,
    look: bool = True,
) -> LocalComfy:
    """A LocalComfy as the manager starts with the connection on at `url` in its stored settings (no save: the
    project's runtime is neither started nor stopped), after one look at `pc` unless `look` is False."""
    JsonStore(directory / "local_comfy.json").write({"enabled": True, "url": url, "weights": {m: dict(r) for m, r in (weights or {}).items()}})
    local = _local(directory, pc, catalog_store, project_root, runtime)
    local.load()
    if look:
        local.probe()
    return local
