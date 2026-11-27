"""Catalog-editing, 生成, and take-over API fixtures for the screenshot tool's fixture server.

Every payload is produced by the real backend code from the real catalog, workflows, and entry-node
definitions (CatalogEditor, workflow_schema.build_schema, generate.job_views; for the take-over the inspection
parser, the refusal rules, the inspection view and the fit on the measured figure), with HuggingFace replaced
by a deterministic offline stand-in, so the page is checked against the contract as the manager answers it.
Written to tests/fixtures/catalog/, tests/fixtures/generate/ and tests/fixtures/takeover/ and verified like
the state fixtures (scripts/gate/ui_fixtures.py).
"""

from __future__ import annotations

import dataclasses
import json
import tempfile
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from comfy_assets.workflows import build_h3_workflow, build_qwen_image_workflow
from manager import placement, vm_inspect
from manager.catalog import CatalogStore, load_catalog
from manager.catalog_edit import CatalogEditor
from manager.colab_lib import ServerAssignment
from manager.contract import (
    ApiError,
    AuthStatus,
    DeployResponse,
    ErrorCode,
    GenerateJobsView,
    GenerateSubmitView,
    PresetDraft,
    PresetMachineDraft,
)
from manager.deploy_models import TakeoverFacts, machine_label
from manager.generate import job_views, media_path
from manager.hf_resolve import FileMeta, ResolveError
from manager.presets import PresetManager
from manager.ssh_link import SshCommandError
from manager.store import JsonStore
from manager.takeover import EXPIRED_MESSAGE, FORCED_CLOSE_MESSAGE, INSPECTION_TTL_S, InspectionResult, gpu_figure, refusal
from manager.workflow_schema import build_schema
from scripts.gate.colab_new_outputs import OUT_DIR as CLI_RECORDINGS, split_recording
from tests.fixtures.web_machine import probe_inspection_output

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
    return build_schema(workflow_name, workflow, info, entry)


# Job times relative to the fixture clock (the state fixtures' clock, passed in): the running job started
# RUNNING_FOR_S before it, the finished one with media ended RECENT_ENDED_AGO_S before it.
RUNNING_FOR_S = 95
RECENT_ENDED_AGO_S = 1200


def _ms(clock: float, offset_s: float) -> int:
    """A ComfyUI job time (Unix milliseconds) `offset_s` from the fixture clock."""
    return int((clock + offset_s) * 1000)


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
        out[f"jobs_{kind}"] = GenerateJobsView(jobs=job_views(_raw_jobs(kind, clock), lambda ref: f"{base}?{urlencode(dict(ref))}"))
        out[f"ws_{kind}"] = _scripted_run(_ws_frames(workflow, schema.stages, "fixture-tab", clock))
        out[f"ws_{kind}_failed"] = _scripted_run(
            _ws_frames(workflow, schema.stages, "fixture-tab", clock, error=OWN_FAILURE), prompt=FAILING_PROMPT
        )
        # After a submit: the prompt in each status, after the jobs that had already finished.
        finished = [j for j in _raw_jobs(kind, clock) if j["status"] not in ("pending", "in_progress")]
        for status in SUBMITTED_STATUSES:
            out[f"jobs_{kind}_{status}"] = GenerateJobsView(
                jobs=job_views([_own_raw_job(kind, status, clock), *finished], lambda ref: f"{base}?{urlencode(dict(ref))}")
            )
    out["submit"] = GenerateSubmitView(prompt_id=SAMPLE_PROMPT_ID, number=15)
    out["error_rejected"] = _error(
        ErrorCode.upstream_rejected,
        "实例拒绝了这次生成",
        {"reasons": ["Prompt outputs failed validation", "节点 router（QwenImageRouter）：Value bigger than max：steps: 120 > 100"]},
    )
    out["upload"] = {"name": "portrait (1).png", "subfolder": "", "type": "input"}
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
