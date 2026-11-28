"""Catalog-editing, 生成, local-connection, and take-over API fixtures for the screenshot tool's fixture server.

Every payload is produced by the real backend code from the real catalog, workflows, and entry-node
definitions (CatalogEditor, workflow_schema.build_schema, job_records.job_views; for 生成 on the local ComfyUI the
real LocalComfy and GenerateService over an in-memory instance (tests/fixtures); for the take-over the
inspection parser, the refusal rules, the inspection view and the fit on the measured figure; for 更换模型 the
switch rule's texts and its fit on the machine's measured figure), with HuggingFace replaced by a deterministic
offline stand-in, so the page is checked against the contract as the manager answers it. Written to
tests/fixtures/catalog/, tests/fixtures/generate/, tests/fixtures/takeover/ and tests/fixtures/switch/ and
verified like the state fixtures (scripts/gate/ui_fixtures.py).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import tempfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode

from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from comfy_assets.custom_nodes.colab_routers.media import join_specs, output_spec
from comfy_assets.custom_nodes.colab_routers.qwen_image import describe
from comfy_assets.workflows import build_h3_workflow, build_qwen_image_workflow
from comfy_assets.workflows.workflow_format import EntryRef
from manager import placement, switch, vm_inspect
from manager.catalog import CatalogStore, load_catalog
from manager.catalog_edit import CatalogEditor
from manager.colab_lib import ServerAssignment
from manager.contract import (
    ApiError,
    AuthStatus,
    DeployResponse,
    ErrorCode,
    GenerateDeleteView,
    GeneratePreviewRequest,
    GenerateJobsView,
    GenerateSubmitView,
    LocalComfyView,
    MachinePhase,
    MachineSwitchRequest,
    PresetDraft,
    PresetMachineDraft,
)
from manager.deploy import deploy_refused
from manager.deploy_models import MachineRecord, TakeoverFacts, machine_label
from manager.generate import RECORDS_ONLY_CLOUD, GenerateService
from manager.job_records import JobMeta, job_views, media_path, meta_of
from manager.hf_resolve import FileMeta, ResolveError
from manager.local_comfy import DEFAULT_URL, LOCAL_ID, LocalComfy
from manager.presets import PresetManager
from manager.ssh_link import SshCommandError
from manager.store import JsonStore
from manager.takeover import EXPIRED_MESSAGE, FORCED_CLOSE_MESSAGE, INSPECTION_TTL_S, InspectionResult, gpu_figure, refusal
from manager.workflow_schema import build_schema, max_upload_bytes
from scripts.gate.colab_new_outputs import OUT_DIR as CLI_RECORDINGS, split_recording
from tests.fixtures.fake_instance import FakeInstance
from tests.fixtures.local_pc import USER_PC_CHOICES, USER_PC_FILES, LocalPc, PcGpu, PcRuntime, connect, restarted
from tests.fixtures.web_machine import probe_inspection_output

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# The fixture accounts: every account the state fixtures show (scripts/gate/ui_fixtures.py), masked by the
# manager's own rule wherever they appear.
ACCOUNT_1, ACCOUNT_2 = "a1user@example.test", "a2user@example.test"
# The machines on ACCOUNT_1 the user started from the Colab web page (state fixtures unmanaged and
# takeover_running): an A100 offered for take-over, a CPU runtime that is not; and the record a take-over of
# the A100 creates.
WEB_A100 = ServerAssignment("m-s-web-a100", "A100", "GPU", "STANDARD", "fixture", "https://fixture.invalid")
WEB_CPU = ServerAssignment("m-s-web-cpu", "NONE", "CPU", "STANDARD", "fixture", "https://fixture.invalid")
TAKEN_MACHINE_ID = "adhoc-m1-web1"
TAKEOVER_NAME = "网页 A100"
# The models of the dialog's check: the page's first catalog model (fits the measured 80 GB), and with a second
# 27B added (does not).
FIT_MODELS = ["qwen3.8-27b-uc-1m"]
NO_FIT_MODELS = ["qwen3.8-27b-uc-1m", "qwen3.8-27b-official-1m"]
# 更换模型 of the `run` state's p1-m1 (G4 measured 96 GB, 235 GB disk with 56.8 used): its current models, the
# set with the first replaced (the switching state's), and one the card cannot hold; the dialog's name.
SWITCH_MACHINE_ID = "p1-m1"
SWITCH_CURRENT = ["qwen3.8-27b-uc-1m", "qwen3-8b-fp8"]
SWITCH_TO = ["qwen3.8-27b-uc-512k", "qwen3-8b-fp8"]
SWITCH_TOO_BIG = ["qwen3.8-27b-uc-1m", "minimax-h3"]
SWITCH_NAME = "对话 · 512K"
# 更换模型 of the `run` state's image machine (ACCOUNT_2, G4 measured 96 GB, 74 of 235 GB disk used): its current set.
SWITCH_IMAGE_ID = "adhoc-m1-9f2a"
SWITCH_IMAGE_CURRENT = ["qwen-image-2.1-uc"]

# The 生成 instances of the state fixtures (scripts/gate/ui_fixtures.py, image_run and gen_*).
IMAGE_INSTANCE = ("p-img-m1", "qwen-image-2.1-uc")
VIDEO_INSTANCE = ("p-vid-m1", "minimax-h3")
FIXTURE_COMMIT = "f" * 40
SAMPLE_PROMPT_ID = "6a1f0c2e-fixture"


class _OfflineResolver:
    """Deterministic HuggingFace stand-in: one path fails retryably, everything else resolves."""

    FAILING_PATH = "rate-limited.safetensors"

    def file(self, repo: str, path: str, revision: str | None) -> FileMeta:
        if path == self.FAILING_PATH:
            raise ResolveError("HTTP 429 Too Many Requests（HuggingFace 限流，稍后重试）", retryable=True)
        return FileMeta(commit=revision if revision and len(revision) == 40 else FIXTURE_COMMIT, size=2_000_000_000 + len(path), sha256="e" * 64)

    def revision(self, repo: str, revision: str | None) -> str:
        return FIXTURE_COMMIT


class _NoMachines:
    def models_in_use(self) -> dict[str, list[str]]:
        return {}

    def run_catalog_write(self, fn: Any) -> Any:
        raise RuntimeError("fixtures never write the catalog")

    def refresh_routes(self) -> None:
        return None


def new_image_draft(*, broken: bool = False) -> dict[str, Any]:
    """The draft the catalog form sends for a new image model (check fixtures)."""
    files: list[dict[str, Any]] = [
        {"role": "unet", "repo": "example-org/new-image", "path": "split/new_image_bf16.safetensors", "folder": "diffusion_models"},
        {"role": "vae", "repo": "Comfy-Org/Qwen-Image-2.1", "path": "vae/qwen_image_2.1_vae_bf16.safetensors", "folder": "vae"},
    ]
    if broken:
        files[0]["path"] = _OfflineResolver.FAILING_PATH
        files.append({"role": "lora", "repo": "", "path": None, "folder": "loras"})
    return {
        "id": "new-image",
        "name": "" if broken else "新图像模型",
        "kind": "image",
        "engine": "comfyui",
        "served_name": "new-image",
        "vram_gib": 40,
        "disk_gib": 8,
        "comfyui": {
            "runtime": "comfyui-cu130",
            "max_run_minutes": 60,
            "max_upload_mb": 256,
            "files": files,
            "custom_nodes": [],
            "workflows": [],
            "smoke": {
                "timeout_s": 300,
                "graph": {
                    "u": {"class_type": "UNETLoader", "inputs": {"unet_name": "new_image_bf16.safetensors", "weight_dtype": "default"}},
                    "v": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
                    "s": {"class_type": "SaveImage", "inputs": {"images": ["v", 0], "filename_prefix": ""}},
                },
            },
        },
    }


def _error(code: ErrorCode, message: str, details: Any = None) -> dict[str, Any]:
    return ApiError(code, message, details).to_response().model_dump(mode="json")


def build_catalog_fixtures(project_root: Path) -> dict[str, Any]:
    """options, the detail of every model, check results (ok / every reason), and write refusals."""
    with tempfile.TemporaryDirectory() as td:
        store = CatalogStore(project_root / "models.json", project_root)
        store.reload()
        editor = CatalogEditor(
            store=store, writer=_NoMachines(), presets=PresetManager(JsonStore(Path(td) / "state.json")),
            resolver=_OfflineResolver(), project_root=project_root,  # type: ignore[arg-type]
        )
        out: dict[str, Any] = {"options": editor.options()}
        for model_id in load_catalog(project_root / "models.json", project_root).model_order:
            out[f"model_{model_id}"] = editor.model_detail(model_id)
        out["check_ok"] = editor.check(new_image_draft(), None)
        out["check_reasons"] = editor.check(new_image_draft(broken=True), None)
    out["error_changed"] = _error(ErrorCode.catalog_changed, "models.json 已被修改，请重新读取后再保存")
    out["error_invalid"] = _error(
        ErrorCode.catalog_invalid,
        "目录条目有 1 个问题，未保存",
        {"reasons": [r.model_dump(mode="json") for r in out["check_reasons"].reasons[:1]]},
    )
    out["error_in_use"] = _error(
        ErrorCode.model_in_use, f"模型 qwen3-8b-fp8 正被未结束的机器使用：{machine_label(0, 'G4', ACCOUNT_1)}，先停止后再修改"
    )
    return out


def _schema(project_root: Path, model_id: str, workflow_name: str, workflow: dict[str, Any]) -> Any:
    entry = load_catalog(project_root / "models.json", project_root).models[model_id].to_plan_entry()
    router = next(n["class_type"] for n in workflow.values() if n.get("_meta", {}).get("colab_entry"))
    info = json.loads(json.dumps({"input": NODE_CLASS_MAPPINGS[router].INPUT_TYPES()}))
    return build_schema(workflow_name, workflow, info, max_upload_bytes=max_upload_bytes(entry))


# Job times relative to the fixture clock (the state fixtures' clock, passed in): the running job started
# RUNNING_FOR_S before it, the finished one with media ended RECENT_ENDED_AGO_S before it.
RUNNING_FOR_S = 95
RECENT_ENDED_AGO_S = 1200


def _ms(clock: float, offset_s: float) -> int:
    """A ComfyUI job time (Unix milliseconds) `offset_s` from the fixture clock."""
    return int((clock + offset_s) * 1000)


# What the finished jobs of the fixture image instance asked for (the entry node's inputs); the list shows their mode.
_IMAGE_REQUESTS: dict[str, dict[str, str]] = {
    "job-1": {"images": "", "ref_mode": "edit", "mask": "", "aspect_ratio": "16:9"},
    "job-2": {"images": join_specs(["portrait.png"]), "ref_mode": "edit", "mask": "", "aspect_ratio": "16:9"},
    SAMPLE_PROMPT_ID: {"images": "", "ref_mode": "edit", "mask": "", "aspect_ratio": "16:9"},
}


def _image_metas() -> dict[str, JobMeta]:
    entry = EntryRef("router", "QwenImageRouter")
    return {
        job_id: meta_of(entry, {"router": {"class_type": "QwenImageRouter", "inputs": inputs}}, {"colab_page": True})
        for job_id, inputs in _IMAGE_REQUESTS.items()
    }


def _raw_jobs(kind: str, clock: float) -> list[dict[str, Any]]:
    """Jobs as the instance's /api/jobs lists them (newest first), including a self-test job."""
    ext, prefix = ("mp4", "H3/t2v") if kind == "video" else ("png", "QwenImage/t2i")
    return [
        {"id": "job-4", "status": "pending", "priority": 14, "create_time": _ms(clock, -60)},
        {"id": "job-3", "status": "in_progress", "priority": 13, "create_time": _ms(clock, -120),
         "execution_start_time": _ms(clock, -RUNNING_FOR_S)},
        {"id": "self-test", "status": "completed", "priority": 12, "workflow_id": "agentsmoke_ab12cd34",
         "preview_output": {"filename": f"agentsmoke_ab12cd34_00001_.{ext}", "subfolder": "", "type": "output"}},
        {"id": "job-2", "status": "failed", "priority": 11, "create_time": _ms(clock, -900), "execution_start_time": _ms(clock, -895),
         "execution_end_time": _ms(clock, -860), "execution_error": {"exception_message": "CUDA out of memory. Tried to allocate 2.00 GiB"}},
        {"id": "job-1", "status": "completed", "priority": 10, "create_time": _ms(clock, -1300), "execution_start_time": _ms(clock, -1290),
         "execution_end_time": _ms(clock, -RECENT_ENDED_AGO_S),
         "preview_output": {"filename": f"{prefix}_00001_.{ext}", "subfolder": "", "type": "output"}},
    ]


# The submitted prompt: queued 5 s before the fixture clock, started 3 s before it, finished 1 s before it.
_OWN_QUEUED, _OWN_STARTED, _OWN_FINISHED = -5, -3, -1
# A submit with this prompt fails in its first stage with this error (ws_{kind}_failed carries the prompt).
FAILING_PROMPT = "显存不足演示"
OWN_FAILURE = "CUDA out of memory. Tried to allocate 3.50 GiB"


def _own_raw_job(kind: str, status: str, clock: float) -> dict[str, Any]:
    """The submitted prompt as the instance's /api/jobs lists it in `status` (times as in the frames)."""
    ext, prefix = ("mp4", "H3/t2v") if kind == "video" else ("png", "QwenImage/t2i")
    job: dict[str, Any] = {"id": SAMPLE_PROMPT_ID, "status": status, "priority": 15, "create_time": _ms(clock, _OWN_QUEUED)}
    if status != "pending":
        job["execution_start_time"] = _ms(clock, _OWN_STARTED)
    if status in ("completed", "failed"):
        job["execution_end_time"] = _ms(clock, _OWN_FINISHED)
    if status == "completed":
        job["preview_output"] = {"filename": f"{prefix}_00002_.{ext}", "subfolder": "", "type": "output"}
    if status == "failed":
        job["execution_error"] = {"exception_message": OWN_FAILURE, "exception_type": "torch.OutOfMemoryError"}
    return job


# How the instance's queue sees the prompt after each event (ComfyUI: queued until it starts).
_STATUS_AFTER_EVENT = {"execution_start": "in_progress", "execution_success": "completed", "execution_error": "failed"}
SUBMITTED_STATUSES = ("pending", "in_progress", "completed", "failed")


def _scripted_run(frames: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    """The frames with the prompt's status in the instance's queue after each one."""
    status, job_status = "pending", []
    for frame in frames:
        status = _STATUS_AFTER_EVENT.get(frame["type"], status)
        job_status.append(status)
    return {"frames": frames, "job_status": job_status, **extra}


def _ws_frames(
    workflow: dict[str, Any], stages: list[str], client_id_note: str, clock: float, *, error: str | None = None
) -> list[dict[str, Any]]:
    """The events an instance sends for one prompt, one executing event per stage's first node; with
    `error`, the prompt fails in the first stage (ComfyUI then reports the end of the prompt as usual)."""
    pid = SAMPLE_PROMPT_ID
    firsts: dict[str, str] = {}
    for node_id, node in workflow.items():
        firsts.setdefault(node["_meta"]["colab_stage"], node_id)
    frames: list[dict[str, Any]] = [
        {"type": "status", "data": {"status": {"exec_info": {"queue_remaining": 1}}, "sid": client_id_note}},
        {"type": "execution_start", "data": {"prompt_id": pid, "timestamp": _ms(clock, _OWN_STARTED)}},
    ]
    for stage in stages:
        node = firsts[stage]
        frames.append({"type": "executing", "data": {"node": node, "display_node": node, "prompt_id": pid}})
        frames.append({"type": "progress", "data": {"value": 1, "max": 2, "prompt_id": pid, "node": node}})
        if error is not None:
            frames.append({"type": "execution_error", "data": {
                "prompt_id": pid, "node_id": node, "node_type": workflow[node]["class_type"], "executed": [],
                "exception_message": error, "exception_type": "torch.OutOfMemoryError", "traceback": [],
                "timestamp": _ms(clock, _OWN_FINISHED)}})
            frames.append({"type": "executing", "data": {"node": None, "prompt_id": pid}})
            return frames
        frames.append({"type": "progress", "data": {"value": 2, "max": 2, "prompt_id": pid, "node": node}})
    frames.append({"type": "execution_success", "data": {"prompt_id": pid, "timestamp": _ms(clock, _OWN_FINISHED)}})
    frames.append({"type": "executing", "data": {"node": None, "prompt_id": pid}})
    return frames


def build_generate_fixtures(project_root: Path, clock: float) -> dict[str, Any]:
    """Schema, job list (before and after a submit), submit answers, and scripted event streams (a run that
    finishes, and one that fails for FAILING_PROMPT) with the prompt's status after each event, for the
    image and video instances; job times are around `clock`."""
    out: dict[str, Any] = {}
    cases = (
        ("image", IMAGE_INSTANCE, "qwen_image_auto_api.json", build_qwen_image_workflow.build()),
        ("video", VIDEO_INSTANCE, "h3_auto_api.json", build_h3_workflow.build()),
    )
    for kind, (machine_id, entry_id), workflow_name, workflow in cases:
        schema = _schema(project_root, entry_id, workflow_name, workflow)
        out[f"schema_{kind}"] = schema
        base = media_path(machine_id, entry_id)
        metas = _image_metas() if kind == "image" else {}
        out[f"jobs_{kind}"] = GenerateJobsView(jobs=job_views(_raw_jobs(kind, clock), lambda ref: f"{base}?{urlencode(dict(ref))}", metas))
        out[f"ws_{kind}"] = _scripted_run(_ws_frames(workflow, schema.stages, "fixture-tab", clock))
        out[f"ws_{kind}_failed"] = _scripted_run(
            _ws_frames(workflow, schema.stages, "fixture-tab", clock, error=OWN_FAILURE), prompt=FAILING_PROMPT
        )
        # After a submit: the prompt in each status, after the jobs that had already finished.
        finished = [j for j in _raw_jobs(kind, clock) if j["status"] not in ("pending", "in_progress")]
        for status in SUBMITTED_STATUSES:
            out[f"jobs_{kind}_{status}"] = GenerateJobsView(
                jobs=job_views([_own_raw_job(kind, status, clock), *finished], lambda ref: f"{base}?{urlencode(dict(ref))}", metas)
            )
    out["submit"] = GenerateSubmitView(prompt_id=SAMPLE_PROMPT_ID, number=15)
    out["error_rejected"] = _error(
        ErrorCode.upstream_rejected,
        "实例拒绝了这次生成",
        {"reasons": ["Prompt outputs failed validation", "节点 router（QwenImageRouter）：Value bigger than max：steps: 120 > 100"]},
    )
    out["upload"] = {"name": "portrait (1).png", "subfolder": "", "type": "input"}
    # The cloud fixture instances answer a delete or a clear as a machine deployed before the routes that delete the
    # files (the local ComfyUI deletes them: delete / clear).
    out["delete_records_only"] = GenerateDeleteView(deleted=None, files_deleted=0, records_only=True, reason=RECORDS_ONLY_CLOUD)
    out.update(build_local_generate_fixtures(project_root, clock))
    return out


# ---------------------------------------------------------------------- the local ComfyUI

LOCAL_ENTRY = "qwen-image-2.1-uc"
# The project's runtime in the local states: its port (the default address's) and its pid; and the address of a
# ComfyUI on another machine of the network.
LOCAL_PORT, LOCAL_PID = 8188, 48213
LAN_COMFY_URL = "http://192.168.1.20:8188"


def _catalog_store(project_root: Path) -> CatalogStore:
    store = CatalogStore(project_root / "models.json", project_root)
    store.reload()
    return store


def _every_file(project_root: Path) -> dict[str, list[str]]:
    """A PC that has every file of the Qwen-Image model by the name its workflow gives it (folder -> names)."""
    entry = load_catalog(project_root / "models.json", project_root).models[LOCAL_ENTRY]
    targets = [f["target"] for f in entry.engine_args["files"] + entry.engine_args["convert"]]
    files: dict[str, list[str]] = {}
    for target in targets:
        folder, _, name = target.partition("/")
        files.setdefault(folder, []).append(name)
    return files


@functools.cache
def local_views(project_root: Path = PROJECT_ROOT) -> dict[str, LocalComfyView]:
    """The local connection in each state the page shows, as the real LocalComfy decides it from what a PC
    answers: not enabled (the project's runtime set up, not running), still connecting (the runtime just started),
    not reachable (an address on another machine, which the page cannot start or stop), the user's own PC (the
    Qwen-Image model offered with its optional enhancer and 4K weights missing), the same while a generation fills
    its card, a PC lacking a required file, a PC with every file (these four on the project's runtime, running), the
    project's runtime stopped, and a ComfyUI on another machine that answers. The PC has an NVIDIA card (PcGpu)."""
    store = _catalog_store(project_root)
    views: dict[str, LocalComfyView] = {}

    def running(gpu: PcGpu | None = None) -> PcRuntime:
        return PcRuntime(available=True, port=LOCAL_PORT, pid=LOCAL_PID, gpu=gpu or PcGpu())

    def idle() -> PcRuntime:
        return PcRuntime(available=True, gpu=PcGpu())

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        def look(name: str, pc: LocalPc, runtime: PcRuntime, *, build: Callable[..., LocalComfy] = connect, **settings: Any) -> None:
            (base / name).mkdir()
            views[name] = build(base / name, pc, store, project_root, runtime=runtime, **settings).view()

        look("off", LocalPc(USER_PC_FILES), idle(), enabled=False)
        look("connecting", LocalPc(USER_PC_FILES), running(PcGpu(runtime_mib=310)), build=restarted, look=False)
        look("unreachable", LocalPc(USER_PC_FILES, reachable=False), idle(), weights=USER_PC_CHOICES, url=LAN_COMFY_URL)
        look("ready", LocalPc(USER_PC_FILES, queue=(1, 2)), running(), weights=USER_PC_CHOICES)
        look("busy", LocalPc(USER_PC_FILES, queue=(1, 2)), running(PcGpu(runtime_mib=21811)), weights=USER_PC_CHOICES)
        look("missing", LocalPc({**USER_PC_FILES, "vae": []}), running(), weights=USER_PC_CHOICES)
        look("full", LocalPc(_every_file(project_root)), running())
        # on, and the runtime not running: a save that switched it on would have started it (manager/local_comfy.py)
        look("stopped", LocalPc(USER_PC_FILES, reachable=False), idle(), build=restarted, weights=USER_PC_CHOICES)
        look("lan", LocalPc(USER_PC_FILES), idle(), weights=USER_PC_CHOICES, url=LAN_COMFY_URL)
    return {("disabled" if name == "off" else name): view for name, view in views.items()}


class _NoDeploy:
    """生成 on the local ComfyUI never reads a cloud machine."""

    def get_record(self, machine_id: str) -> Any:
        raise AssertionError(f"a local target never reads machine {machine_id}")

    def routes(self) -> Any:
        raise AssertionError("a local target never reads the routes")


# The finished jobs of the local ComfyUI in the fixtures (ids as ComfyUI makes them: UUIDs).
_JOB_IDS = {name: f"6a1f0c2e-0000-4000-8000-0000000000{i:02d}" for i, name in enumerate(
    ("running", "queued", "inpaint", "failed", "reference", "continue", "t2i", "foreign", "other", "smoke"), start=10)}
# The record a finished job says it was made from, which has since been deleted (asking for it answers 404).
GONE_SOURCE = "6a1f0c2e-0000-4000-8000-0000000000ff"


def _error_doc(exc: ApiError) -> dict[str, Any]:
    return exc.to_response().model_dump(mode="json")


def build_local_generate_fixtures(project_root: Path, clock: float) -> dict[str, Any]:
    """生成 on the local ComfyUI as the real service answers it over an in-memory instance: the schema with the
    requirements of the missing weights, the job list with modes and sources, the record of each kind of job,
    previews, cancel, delete and clear with the files the records saved, and the refusals."""
    store = _catalog_store(project_root)
    out: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as td:
        local = connect(Path(td), LocalPc(USER_PC_FILES, queue=(1, 1)), store, project_root, weights=USER_PC_CHOICES)
        instance = FakeInstance()
        service = GenerateService(deploy=_NoDeploy(), project_root=project_root, local=local, api=instance)
        schema = service.schema(LOCAL_ID, LOCAL_ENTRY)
        out["schema_image_local"] = schema
        defaults = {p.name: ([] if p.type == "media" else p.default) for p in schema.params}

        def submitted(params: dict[str, Any], source: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
            """The graph and extra_data the page's submit puts in the queue, as ComfyUI keeps them."""
            service.submit(LOCAL_ID, LOCAL_ENTRY, "fixture-tab", {**defaults, **params}, source)
            graph, client_id, extra = instance.submitted.pop()
            return graph, {**extra, "client_id": client_id, "create_time": 0}

        def route(params: dict[str, Any], sizes: dict[str, list[tuple[int, int]]], seed: int) -> dict[str, Any]:
            """What the entry node reports of a run: its mode, the real size, the seed it used."""
            shown = describe({k: join_specs(v) if isinstance(v, list) else v for k, v in {**defaults, **params}.items()}, sizes)
            return {"mode": shown["mode"], "images": len(params.get("images", [])), "width": shown["width"], "height": shown["height"],
                    "steps": 25, "seed": seed, "enhance": False, "upscale_4k": False, "mask": shown["mode"] == "inpaint"}

        def saved(name: str) -> dict[str, Any]:
            return {"filename": name, "subfolder": "QwenImage", "type": "output"}

        def listing(name: str, status: str, queued: float, **more: Any) -> dict[str, Any]:
            return {"id": _JOB_IDS[name], "status": status, "priority": 100 - len(instance.jobs), "create_time": _ms(clock, queued), **more}

        def finished(name: str, queued: float, took: float, params: dict[str, Any], sizes: dict[str, Any], seed: int, *,
                     source: str | None = None, output: str | None = None, error: str | None = None) -> None:
            graph, extra = submitted(params, source)
            times = {"execution_start_time": _ms(clock, queued + 1), "execution_end_time": _ms(clock, queued + 1 + took)}
            if error is not None:
                instance.add(listing(name, "failed", queued, **times, execution_error={"exception_message": error, "exception_type": "torch.OutOfMemoryError"}),
                             prompt=graph, extra_data=extra, outputs={})
                return
            info = route(params, sizes, seed)
            ui = {"router": {"qwen_image_route": [info]}, "save": {"images": [saved(output)]}}
            instance.add(listing(name, "completed", queued, **times, preview_output={**saved(output), "nodeId": "save", "mediaType": "images"}),
                         prompt=graph, extra_data=extra, outputs=ui)

        # newest first
        graph, extra = submitted({"prompt": "海边的灯塔，黄昏，油画质感"})
        instance.add(listing("running", "in_progress", -40), prompt=graph, extra_data=extra)
        graph, extra = submitted({"prompt": "雨后江南古镇，青石板倒映灯笼", "aspect_ratio": "9:16"})
        instance.add(listing("queued", "pending", -20), prompt=graph, extra_data=extra)
        finished("inpaint", -300, 95, {"prompt": "把窗外换成一片盛开的花丛", "images": ["cottage.jpg", "style-ref.png"], "mask": ["mask-6a1f0c2e.png"]},
                 {"images": [(1664, 1248), (1024, 1024)]}, 884213, source=_JOB_IDS["t2i"], output="inpaint_00001_.png")
        finished("failed", -520, 12, {"prompt": "把三张图的颜色融合成一幅抽象画", "images": ["a.png", "b.png", "c.png"]},
                 {"images": [(1024, 1024)] * 3}, 551, error="CUDA out of memory. Tried to allocate 3.50 GiB")
        finished("reference", -800, 140, {"prompt": "<image1> 里的人物站在 <image2> 的街头", "images": ["portrait.png", "street.png"], "ref_mode": "reference", "aspect_ratio": "3:4"},
                 {"images": [(1024, 1536), (1536, 1024)]}, 77001, source=GONE_SOURCE, output="reference_00001_.png")
        finished("continue", -1100, 88, {"prompt": "把天空改成晚霞", "images": [output_spec("t2i_00001_.png", "QwenImage")]},
                 {"images": [(2720, 1536)]}, 31337, source=_JOB_IDS["t2i"], output="edit_00001_.png")
        finished("t2i", -1500, 71, {"prompt": "清晨的山谷，薄雾，远处有一座木屋"}, {}, 4242, output="t2i_00001_.png")

        # made elsewhere: by another client, with a URL as its reference; and a graph of another model
        foreign = build_qwen_image_workflow.build()
        foreign["router"]["inputs"].update(prompt="a lighthouse at dusk", images=join_specs(["https://example.test/ref.png"]))
        instance.add(listing("foreign", "completed", -1800, execution_start_time=_ms(clock, -1799), execution_end_time=_ms(clock, -1730),
                             preview_output={**saved("edit_00002_.png"), "nodeId": "save", "mediaType": "images"}),
                     prompt=foreign, extra_data={"client_id": "gateway-client", "create_time": 0},
                     outputs={"router": {"qwen_image_route": [route({"images": ["x"]}, {"images": [(1536, 1024)]}, 9)]}, "save": {"images": [saved("edit_00002_.png")]}})
        instance.add(listing("other", "completed", -2000, execution_start_time=_ms(clock, -1999), execution_end_time=_ms(clock, -1990),
                             preview_output={**saved("other_00001_.png"), "nodeId": "9", "mediaType": "images"}),
                     prompt={"9": {"class_type": "SaveImage", "inputs": {"images": ["8", 0], "filename_prefix": "QwenImage/other"}}},
                     extra_data={"client_id": "native-ui", "create_time": 0}, outputs={"9": {"images": [saved("other_00001_.png")]}})
        instance.add(listing("smoke", "completed", -2200, workflow_id="agentsmoke_ab12cd34"), prompt={}, extra_data={}, outputs={})

        out["jobs_local"] = service.jobs(LOCAL_ID, LOCAL_ENTRY)
        for name in ("running", "queued", "inpaint", "failed", "reference", "continue", "t2i", "foreign", "other"):
            out[f"job_{name}"] = service.job_detail(LOCAL_ID, LOCAL_ENTRY, _JOB_IDS[name])
        try:
            service.job_detail(LOCAL_ID, LOCAL_ENTRY, GONE_SOURCE)
        except ApiError as exc:
            out["error_job_missing"] = _error_doc(exc)

        def preview(params: dict[str, Any], sizes: dict[str, list[tuple[int, int]]]) -> Any:
            return service.preview(LOCAL_ID, LOCAL_ENTRY, GeneratePreviewRequest(params=params, media_sizes=sizes))

        out["preview_t2i"] = preview({"images": [], "ref_mode": "edit", "mask": [], "aspect_ratio": "16:9"}, {})
        out["preview_edit"] = preview({"images": ["cottage.jpg"], "ref_mode": "edit", "mask": [], "aspect_ratio": "16:9"}, {"images": [(1664, 1248)]})
        out["preview_inpaint"] = preview({"images": ["cottage.jpg", "style-ref.png", "street.png"], "ref_mode": "edit", "mask": ["m.png"], "aspect_ratio": "16:9"},
                                         {"images": [(1664, 1248), (1024, 1024), (1536, 1024)], "mask": [(1664, 1248)]})
        out["preview_reference"] = preview({"images": ["a.png", "b.png", "c.png"], "ref_mode": "reference", "mask": [], "aspect_ratio": "3:4"}, {})
        out["preview_unknown_size"] = preview({"images": ["cottage.jpg"], "ref_mode": "edit", "mask": [], "aspect_ratio": "16:9"}, {})
        # a mask that cannot be used (beside the reference mode, or with no image) is dropped, not refused
        out["preview_mask_ignored"] = preview({"images": ["a.png", "b.png"], "ref_mode": "reference", "mask": ["m.png"], "aspect_ratio": "4:3"}, {})
        try:
            preview({"images": ["a.png"], "ref_mode": "edit", "mask": ["m.png", "n.png"], "aspect_ratio": "16:9"}, {})
        except ApiError as exc:
            out["error_preview"] = _error_doc(exc)

        instance.cancel_result = True
        out["cancel"] = service.cancel(LOCAL_ID, LOCAL_ENTRY, _JOB_IDS["running"])
        instance.cancel_result = False
        out["cancel_nothing"] = service.cancel(LOCAL_ID, LOCAL_ENTRY, _JOB_IDS["t2i"])
        out["delete"] = service.delete_jobs(LOCAL_ID, LOCAL_ENTRY, [_JOB_IDS["inpaint"], _JOB_IDS["reference"]])
        out["clear"] = service.clear_jobs(LOCAL_ID, LOCAL_ENTRY)  # the other finished ones; the running and the queued stay
        out["local_test"] = local.test(DEFAULT_URL)
        (Path(td) / "down").mkdir()
        out["local_test_failed"] = connect(Path(td) / "down", LocalPc(USER_PC_FILES, reachable=False), store, project_root).test(DEFAULT_URL)
        try:
            local.test("http://8.8.8.8:8188")
        except ApiError as exc:
            out["error_local_url"] = _error_doc(exc)
    return out


# ---------------------------------------------------------------------- take-over


def _answer(status: int, body: Any) -> dict[str, Any]:
    """One answer of the manager: its status and its JSON body."""
    return {"status": status, "body": body.model_dump(mode="json") if hasattr(body, "model_dump") else body}


def _error_answer(exc: ApiError) -> dict[str, Any]:
    return _answer(exc.status, exc.to_response())


def _probe() -> vm_inspect.Inspection:
    """logic §3's A100, as the inspection parser reads the script's output there."""
    return vm_inspect.parse_inspection(probe_inspection_output())


def _inspection_result(inspection: vm_inspect.Inspection, clock: float) -> InspectionResult:
    return InspectionResult(
        account=ACCOUNT_1, endpoint=WEB_A100.endpoint, accelerator=WEB_A100.accelerator, inspection=inspection,
        inspected_at=clock, expires_at=clock + INSPECTION_TTL_S, refusal=refusal(inspection),
    )


def taken_facts(clock: float) -> TakeoverFacts:
    """What the record of the taken-over A100 keeps of its inspection (the takeover_running state)."""
    return _inspection_result(_probe(), clock).facts()


def _fit(project_root: Path, models: list[str], balance: float) -> Any:
    """The take-over check of `models` on the measured figure, for ACCOUNT_1 as the unmanaged state shows it."""
    probe = _probe()
    draft = PresetDraft(name=TAKEOVER_NAME, idle_minutes=30,
                        machines=[PresetMachineDraft(account=ACCOUNT_1, gpu=WEB_A100.accelerator, models=models)])
    facts = placement.AccountFacts(email=ACCOUNT_1, auth=AuthStatus.ok, balance=balance, threshold=20.0,
                                   eligible_gpus=frozenset({"G4", "A100", "L4", "T4"}), unmanaged_count=2)
    return placement.fit(
        draft, catalog=load_catalog(project_root / "models.json", project_root), catalog_error=None,
        accounts={ACCOUNT_1: facts}, active_machines=[], measured={0: gpu_figure(probe, WEB_A100.accelerator)},
    )


def build_takeover_fixtures(project_root: Path, clock: float, *, balance: float) -> dict[str, Any]:
    """The take-over answers the page can get, each with the manager's status: the inspection passed and refused
    (6 GiB of the card in use), each error the inspection or the take-over is answered with, the check for a
    choice that fits the measured card and one that does not (keyed by its models), and the take-over itself."""
    ep = WEB_A100.endpoint
    probe = _probe()
    busy = probe.gpus[0]
    in_use = dataclasses.replace(probe, gpus=(dataclasses.replace(busy, used_mib=6144.0),))
    _rc, busy_line = split_recording((CLI_RECORDINGS / "ssh_busy.txt").read_text(encoding="utf-8"))
    out: dict[str, Any] = {
        "inspect_ok": _answer(200, _inspection_result(probe, clock).view()),
        "inspect_refused": _answer(200, _inspection_result(in_use, clock).view()),
        # what the inspection is answered with when it cannot measure the machine, in the page's row
        "error_unreachable": _error_answer(ApiError(
            ErrorCode.vm_unreachable, f"检查这台机器失败：{SshCommandError(255, busy_line, [])}")),
        "error_forced_close": _error_answer(ApiError(ErrorCode.vm_unreachable, FORCED_CLOSE_MESSAGE)),
        "error_releasing": _error_answer(ApiError(ErrorCode.not_unmanaged, f"这台机器正在释放：{ep}")),
        "error_gone": _error_answer(ApiError(ErrorCode.not_unmanaged, f"这台机器已不在账号下：{ep}")),
        "error_reauth": _error_answer(ApiError(
            ErrorCode.reauth_required, f"账号 {ACCOUNT_1} 授权已过期，请先重新授权（刷新 Google 凭据失败：invalid_grant）")),
        "error_upstream": _error_answer(ApiError(
            ErrorCode.upstream, f"读取账号 {ACCOUNT_1} 的机器列表失败：HTTPSConnectionPool: Read timed out.")),
        "error_inspection_required": _error_answer(ApiError(ErrorCode.inspection_required, EXPIRED_MESSAGE)),
        "fit_ok": {"models": FIT_MODELS, **_answer(200, _fit(project_root, FIT_MODELS, balance))},
        "fit_refused": {"models": NO_FIT_MODELS, **_answer(200, _fit(project_root, NO_FIT_MODELS, balance))},
        "taken": _answer(200, DeployResponse(machine_ids=[TAKEN_MACHINE_ID], preset_id=None)),
    }
    return out


# ---------------------------------------------------------------------- 更换模型


def _switch_records() -> dict[str, MachineRecord]:
    """The `run` state's machines as their records hold what a switch is judged on: account, GPU id, last report."""
    def record(mid: str, account: str, name: str, used_gib: float) -> MachineRecord:
        return MachineRecord(
            id=mid, deployment_id="d1e2a3b4c5f60718", preset_id=None, preset_name=name, index=0, account=account,
            gpu="G4", session_name=f"cm-{mid}-a1b2c3d4", idle_minutes=30, phase=MachinePhase.running,
            resources={"vram_used_gib": 0.0, "vram_total_gib": 96.0, "ram_used_gib": 0.0, "ram_total_gib": 180.0,
                       "disk_used_gib": used_gib, "disk_total_gib": 235.0, "at": 0.0},
            agent_stops=True,
        )

    return {
        SWITCH_MACHINE_ID: record(SWITCH_MACHINE_ID, ACCOUNT_1, "日常对话", 56.8),
        SWITCH_IMAGE_ID: record(SWITCH_IMAGE_ID, ACCOUNT_2, "生图测试（临时微调）", 74.0),
    }


def _switch_fit(project_root: Path, machine_id: str, models: list[str], balance: float) -> Any:
    """The switch check of `models` for one of the `run` state's machines, beside the other one."""
    rec = _switch_records()[machine_id]
    catalog = load_catalog(project_root / "models.json", project_root)
    facts = placement.AccountFacts(email=rec.account, auth=AuthStatus.ok, balance=balance, threshold=20.0,
                                   eligible_gpus=frozenset({"G4", "A100", "L4", "T4"}), unmanaged_count=0)
    active = [
        placement.ActiveMachineInfo(machine_id=rec.id, account=ACCOUNT_1, preset_id="p1", preset_name="日常对话",
                                    served_names=frozenset({"qwen3.8-27b", "qwen3-8b"})),
        placement.ActiveMachineInfo(machine_id=SWITCH_IMAGE_ID, account=ACCOUNT_2, preset_id=None,
                                    preset_name="生图测试（临时微调）", served_names=frozenset({"qwen-image-2.1"})),
    ]
    figure = switch.measured_figure(rec, catalog)
    assert figure is not None
    return switch.check_fit(
        rec, MachineSwitchRequest(name=SWITCH_NAME, idle_minutes=30, models=models), catalog=catalog,
        catalog_error=None, accounts={rec.account: facts}, active_machines=active, figure=figure,
    )


def build_switch_fixtures(project_root: Path, *, balance: float) -> dict[str, Any]:
    """The 更换模型 answers the page can get, each with the manager's status: the check of each `run` machine's
    current models (the dialog checks them as it opens), of a set that fits and of one that does not (keyed by
    their models), the switch refused for that one, and the switch of a machine that may not switch now."""
    def fit(machine_id: str, models: list[str]) -> Any:
        return _switch_fit(project_root, machine_id, models, balance)

    refused = fit(SWITCH_MACHINE_ID, SWITCH_TOO_BIG)
    return {
        "switch_fit_current": {"models": SWITCH_CURRENT, **_answer(200, fit(SWITCH_MACHINE_ID, SWITCH_CURRENT))},
        "switch_fit_comfy": {"models": SWITCH_IMAGE_CURRENT, **_answer(200, fit(SWITCH_IMAGE_ID, SWITCH_IMAGE_CURRENT))},
        "switch_fit_ok": {"models": SWITCH_TO, **_answer(200, fit(SWITCH_MACHINE_ID, SWITCH_TO))},
        "switch_fit_refused": {"models": SWITCH_TOO_BIG, **_answer(200, refused)},
        "error_switch_refused": {"models": SWITCH_TOO_BIG, **_error_answer(deploy_refused(refused))},
        "error_switch_not_running": _error_answer(ApiError(ErrorCode.not_running, switch.DEPLOYING)),
    }
