"""生成 (business): which instances are offered, schema, submit, the job list, and the stream targets.

An image / video instance is offered only when it is forwardable, a workflow it was deployed with marks
an entry node, and the recorded hash of that workflow equals the bundled file. The reasons are decided
in that order: not forwardable first (hashes are recorded at bootstrap, so a machine still deploying
must not be called old), then, for a forwardable instance only, old deployment / no entry workflow /
workflow updated. The deployed workflow is the bundled file itself, never the copy in the instance's
user folder. The manager keeps no job store: the instance's job list is the only source.
"""

from __future__ import annotations

import hashlib
import json
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Protocol

from comfy_assets.workflows.workflow_format import EntryRef, WorkflowFormatError, find_entry
from manager import comfy_api, vm
from manager.catalog_comfy import WORKFLOWS_PREFIX, resolve_asset_path
from manager.comfy_api import ComfyApiError, InstanceTimeout, PromptRejected
from manager.contract import (
    ActionView,
    ApiError,
    ErrorCode,
    GenerateJobsView,
    GenerateJobView,
    GenerateMediaView,
    GenerateSubmitView,
    ModelKind,
    WorkflowSchemaView,
)
from manager.deploy_models import MachineInstanceRecord, MachineRecord
from manager.routes import RoutesSnapshot, RouteTarget, not_ready_reason
from manager.workflow_schema import WorkflowSchemaError, build_schema, fill

GENERATE_KINDS = frozenset({ModelKind.image, ModelKind.video})
OLD_DEPLOYMENT = "由旧版本部署，重新部署后可用"
NO_ENTRY_WORKFLOW = "此模型没有带入口的内置工作流，可打开 ComfyUI 使用"
WORKFLOW_UPDATED = "本机内置工作流已更新，重新部署后可用"
JOB_LIST_LIMIT = 50

_MEDIA_KINDS: dict[str, str] = {
    **dict.fromkeys(("png", "jpg", "jpeg", "webp", "gif", "bmp", "avif"), "image"),
    **dict.fromkeys(("mp4", "webm", "mov", "mkv", "avi"), "video"),
    **dict.fromkeys(("wav", "mp3", "flac", "ogg", "m4a", "aac", "opus"), "audio"),
}


class GenerateDeploy(Protocol):
    """What 生成 reads from the deployment side (DeployManager implements it)."""

    def get_record(self, machine_id: str) -> MachineRecord: ...
    def routes(self) -> RoutesSnapshot: ...


@dataclass(frozen=True)
class Offer:
    reason: str | None
    sock_path: Path | None
    workflow_name: str | None = None
    workflow: dict[str, Any] | None = None
    entry: EntryRef | None = None
    plan_entry: Mapping[str, Any] | None = None


def media_kind(filename: str) -> str:
    return _MEDIA_KINDS.get(PurePosixPath(filename).suffix.lower().lstrip("."), "other")


def media_path(machine_id: str, entry_id: str) -> str:
    return f"/api/generate/{urllib.parse.quote(machine_id, safe='')}/{urllib.parse.quote(entry_id, safe='')}/media"


def _job_error(job: Mapping[str, Any]) -> str | None:
    err = job.get("execution_error")
    if isinstance(err, Mapping):
        return str(err.get("exception_message") or err.get("exception_type") or json.dumps(err, ensure_ascii=False))
    return str(err) if err else None


def _seconds(ms: int | float | None) -> float | None:
    """ComfyUI's job times are Unix milliseconds; the contract's times are Unix seconds."""
    return None if ms is None else ms / 1000


def job_views(jobs: list[dict[str, Any]], media_url: Callable[[Mapping[str, str]], str]) -> list[GenerateJobView]:
    """The instance's jobs (newest first) without self-test jobs; `ahead` counts every queued job
    (self-tests included) before a pending one."""
    queue = sorted(
        (j for j in jobs if j.get("status") in ("in_progress", "pending")),
        key=lambda j: (j.get("status") != "in_progress", j.get("priority", 0)),
    )
    position = {j.get("id"): i for i, j in enumerate(queue)}
    views = []
    for job in jobs:
        if vm.is_smoke_job(job):
            continue
        status = job.get("status")
        ref = vm.job_media_output(job)
        views.append(
            GenerateJobView(
                id=str(job.get("id")),
                status=status,
                ahead=0 if status == "in_progress" else position.get(job.get("id")) if status == "pending" else None,
                create_time=_seconds(job.get("create_time")),
                start_time=_seconds(job.get("execution_start_time")),
                end_time=_seconds(job.get("execution_end_time")),
                error=_job_error(job) if status == "failed" else None,
                media=GenerateMediaView(url=media_url(ref), kind=media_kind(ref["filename"])) if ref else None,
            )
        )
    return views


def _upstream_error(what: str, exc: Exception) -> ApiError:
    """A failed call to the instance; one it did not answer in time has its own code (upstream_timeout,
    504), so a caller can tell a busy instance from a broken answer and ask again."""
    code = ErrorCode.upstream_timeout if isinstance(exc, InstanceTimeout) else ErrorCode.upstream
    return ApiError(code, f"{what}：{exc}")


class GenerateService:
    def __init__(
        self,
        *,
        deploy: GenerateDeploy,
        project_root: Path,
        object_info_fn: Callable[..., dict[str, Any]] = comfy_api.object_info,
        submit_fn: Callable[..., comfy_api.SubmitResult] = comfy_api.submit_prompt,
        list_jobs_fn: Callable[..., list[dict[str, Any]]] = comfy_api.list_jobs,
    ) -> None:
        self._deploy = deploy
        self._root = project_root
        self._object_info = object_info_fn
        self._submit = submit_fn
        self._list_jobs = list_jobs_fn

    # ---------------------------------------------------------------- offer

    def instance_action(self, rec: MachineRecord, inst: MachineInstanceRecord) -> ActionView | None:
        """For the state view: null for instances that are not image / video instances."""
        if inst.kind not in GENERATE_KINDS:
            return None
        offer = self._offer(rec, inst, self._deploy.routes())
        return ActionView(allowed=offer.reason is None, reason=offer.reason)

    @staticmethod
    def target(rec: MachineRecord, inst: MachineInstanceRecord, snap: RoutesSnapshot) -> RouteTarget | None:
        """This machine's route for the instance (the same name may since belong to another machine)."""
        target = snap.lookup(inst.kind, inst.served_name)
        return target if target is not None and target.machine_id == rec.id else None

    def _offer(self, rec: MachineRecord, inst: MachineInstanceRecord, snap: RoutesSnapshot) -> Offer:
        target = self.target(rec, inst, snap)
        if target is None or not target.forwardable:
            return Offer(reason=not_ready_reason(target), sock_path=None)
        sock = target.sock_path
        if rec.workflow_sha256 is None:
            return Offer(reason=OLD_DEPLOYMENT, sock_path=sock)
        plan_entry = self._plan_entry(rec, inst.entry_id)
        for wf in (plan_entry.get("engine_args") or {}).get("workflows") or []:
            found = self._entry_workflow(str(wf.get("source") or ""))
            if found is None:
                continue
            raw, doc, entry = found
            if hashlib.sha256(raw).hexdigest() != rec.workflow_sha256.get(str(wf.get("name"))):
                return Offer(reason=WORKFLOW_UPDATED, sock_path=sock)
            return Offer(None, sock, str(wf.get("name")), doc, entry, plan_entry)
        return Offer(reason=NO_ENTRY_WORKFLOW, sock_path=sock)

    def _entry_workflow(self, source: str) -> tuple[bytes, dict[str, Any], EntryRef] | None:
        """The current bundled file when it marks an entry node, else None."""
        try:
            path = resolve_asset_path(self._root, source, WORKFLOWS_PREFIX)
            raw = path.read_bytes()
            doc = json.loads(raw.decode("utf-8"))
            entry = find_entry(doc) if isinstance(doc, dict) else None
        except (ValueError, OSError, WorkflowFormatError):
            return None  # missing, unreadable, or malformed: not a workflow 生成 can use
        return (raw, doc, entry) if entry is not None else None

    @staticmethod
    def _plan_entry(rec: MachineRecord, entry_id: str) -> Mapping[str, Any]:
        for inst in (rec.plan or {}).get("instances") or []:
            if inst.get("entry_id") == entry_id:
                return inst.get("entry") or {}
        return {}

    def _require(self, machine_id: str, entry_id: str, *, offered: bool) -> Offer:
        """409 not_offered with the reason unless the instance is forwardable (and offered, when asked)."""
        rec = self._deploy.get_record(machine_id)
        inst = next((i for i in rec.instances if i.entry_id == entry_id), None)
        if inst is None or inst.kind not in GENERATE_KINDS:
            raise ApiError(ErrorCode.not_found, f"机器 {machine_id} 上没有图像/视频实例 {entry_id}")
        offer = self._offer(rec, inst, self._deploy.routes())
        if offer.sock_path is None or (offered and offer.reason is not None):
            raise ApiError(ErrorCode.not_offered, offer.reason or "实例不可用")
        return offer

    def stream_socket(self, machine_id: str, entry_id: str, *, offered: bool) -> Path:
        offer = self._require(machine_id, entry_id, offered=offered)
        assert offer.sock_path is not None
        return offer.sock_path

    # ---------------------------------------------------------------- schema / submit / jobs

    def schema(self, machine_id: str, entry_id: str) -> WorkflowSchemaView:
        return self._schema(self._require(machine_id, entry_id, offered=True))

    def _schema(self, offer: Offer) -> WorkflowSchemaView:
        assert offer.sock_path and offer.entry and offer.workflow is not None and offer.workflow_name
        try:
            info = self._object_info(offer.sock_path, offer.entry.class_type)
            return build_schema(offer.workflow_name, offer.workflow, info, offer.plan_entry or {})
        except (ComfyApiError, WorkflowSchemaError) as exc:
            raise _upstream_error("读取实例的入口节点定义失败", exc) from exc

    def submit(self, machine_id: str, entry_id: str, client_id: str, params: dict[str, Any]) -> GenerateSubmitView:
        offer = self._require(machine_id, entry_id, offered=True)  # re-checks the recorded hash
        schema = self._schema(offer)
        assert offer.workflow is not None and offer.sock_path is not None
        try:
            graph = fill(offer.workflow, schema, params)
        except WorkflowSchemaError as exc:
            raise ApiError(ErrorCode.invalid_request, str(exc)) from exc
        try:
            result = self._submit(offer.sock_path, graph, client_id)
        except PromptRejected as exc:
            raise ApiError(ErrorCode.upstream_rejected, "实例拒绝了这次生成", details={"reasons": exc.reasons}) from exc
        except ComfyApiError as exc:
            raise _upstream_error("提交到实例失败", exc) from exc
        return GenerateSubmitView(prompt_id=result.prompt_id, number=result.number)

    def jobs(self, machine_id: str, entry_id: str) -> GenerateJobsView:
        offer = self._require(machine_id, entry_id, offered=False)
        assert offer.sock_path is not None
        try:
            jobs = self._list_jobs(offer.sock_path, limit=JOB_LIST_LIMIT)
        except ComfyApiError as exc:
            raise _upstream_error("读取实例任务列表失败", exc) from exc
        base = media_path(machine_id, entry_id)
        return GenerateJobsView(jobs=job_views(jobs, lambda ref: f"{base}?{urllib.parse.urlencode(dict(ref))}"))
