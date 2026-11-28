"""生成 (business): which targets are offered, schema, preview, submit, the job list and its records, and the stream targets.

A target is a cloud instance (`/api/generate/{machine id}/{entry id}/...`) or the local ComfyUI
(`/api/generate/local/{model id}/...`, manager/local_comfy.py); one code path serves both. A cloud instance is
offered only when it is forwardable, a workflow it was deployed with marks an entry node, and the recorded hash
of that workflow equals the bundled file. The reasons are decided in that order: not forwardable first (hashes
are recorded at bootstrap, so a machine still deploying must not be called old), then, for a forwardable
instance only, old deployment / no entry workflow / workflow updated. The deployed workflow is the bundled file
itself, never the copy in the instance's user folder; the local one is the bundled file with the local files
named in it, and without the loaders of the optional weights it lacks. The manager keeps no job store: the
target's job list and history are the only source; what is read from a finished job's record (mode, source) is
cached per target and job id, in a bounded cache, to avoid asking again. A list waits for the records it reads
only so long (LIST_READS_DEADLINE_S, all together); a record not read by then is listed without its mode, and its
read, still running, fills the cache for a later look. A record is read once however many lists ask while its
read runs. How a record is read (views, mode, entry node, media addresses) is manager/job_records.py. Deleting
records deletes the files they saved, through the target's own colab_routers routes; a target whose package
predates them has its records deleted only, and the answer says so.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from comfy_assets.custom_nodes.colab_routers import DESCRIBERS
from comfy_assets.custom_nodes.colab_routers.media import RouterError, join_specs, output_spec, split_specs
from comfy_assets.workflows.workflow_format import EntryRef, is_link
from manager import comfy_api, vm
from manager.catalog_comfy import load_entry_workflow
from manager.comfy_api import ComfyApiError, DeletedRecord, InstanceTimeout, JobNotFound, PromptRejected, RouteMissing
from manager.contract import (
    GENERATE_KINDS,
    JOB_ID_PATTERN,
    ActionView,
    ApiError,
    ErrorCode,
    GenerateCancelView,
    GenerateDeleteView,
    GenerateJobDetailView,
    GenerateJobsView,
    GenerateMediaRefView,
    GeneratePreviewRequest,
    GeneratePreviewView,
    GenerateSubmitView,
    WorkflowSchemaView,
)
from manager.deploy_models import MachineInstanceRecord, MachineRecord
from manager.job_records import (
    IN_FLIGHT,
    JobMeta,
    entry_node,
    int_or_none,
    job_view,
    job_views,
    media_path,
    media_ref,
    meta_of,
    route_info,
    view_url,
)
from manager.local_comfy import LOCAL_ID, LocalComfy
from manager.proxy import Upstream
from manager.routes import RoutesSnapshot, RouteTarget, not_ready_reason
from manager.workflow_schema import WorkflowSchemaError, build_schema, fill, max_upload_bytes

OLD_DEPLOYMENT = "由旧版本部署，重新部署后可用"
NO_ENTRY_WORKFLOW = "此模型没有带入口的内置工作流，可打开 ComfyUI 使用"
WORKFLOW_UPDATED = "本机内置工作流已更新，重新部署后可用"
NOT_THIS_MODEL = "这条记录不是这个模型的生成页任务"
NOT_FINISHED = "任务还没有完成，完成后才能复用"
RECORDS_ONLY_CLOUD = "只删除了任务记录：这台机器由旧版本部署，它的 ComfyUI 不能删除输出文件，文件随机器释放一起删除（重新部署后删除记录会一并删除文件）"
RECORDS_ONLY_LOCAL = "只删除了任务记录：本机 ComfyUI 加载的 colab_routers 是旧版本，不能删除输出文件，文件仍在它的 output 目录（重启本机 ComfyUI 后删除记录会一并删除文件）"
REFUSED_SHOWN = 3  # refused files named in a delete's reason; the rest are counted
JOB_LIST_LIMIT = 50
DETAIL_CACHE_SIZE = 2000  # finished jobs whose record has been read
DETAIL_WORKERS = 4
DETAIL_TIMEOUT_S = 5.0  # one record read for the list
LIST_READS_DEADLINE_S = 5.0  # how long a list waits for all the records it reads

class GenerateDeploy(Protocol):
    """What 生成 reads from the deployment side (DeployManager implements it)."""

    def get_record(self, machine_id: str) -> MachineRecord: ...
    def routes(self) -> RoutesSnapshot: ...


@dataclass(frozen=True)
class Target:
    """What a request acts on: where it goes, whether it is offered (and why not), and the workflow to run."""

    key: tuple[str, str]  # (machine id or "local", entry id)
    upstream: Upstream | None  # None: cannot be reached now
    reason: str | None  # why it is not offered; None = offered
    workflow_name: str | None = None
    workflow: dict[str, Any] | None = None
    entry: EntryRef | None = None
    max_upload_bytes: int | None = None
    unavailable: Mapping[str, str] = field(default_factory=dict)  # role -> what the target lacks of it


def _upstream_error(what: str, exc: Exception) -> ApiError:
    """A failed call to the instance; one it did not answer in time has its own code (upstream_timeout,
    504), so a caller can tell a busy instance from a broken answer and ask again."""
    code = ErrorCode.upstream_timeout if isinstance(exc, InstanceTimeout) else ErrorCode.upstream
    return ApiError(code, f"{what}：{exc}")


def _deleted_view(results: list[DeletedRecord]) -> GenerateDeleteView:
    refused = [f"{file}（{why}）" for r in results for file, why in r.refused]
    reason = None
    if refused:
        more = "等" if len(refused) > REFUSED_SHOWN else ""
        reason = f"{len(refused)} 个输出文件未删除：{'、'.join(refused[:REFUSED_SHOWN])}{more}"
    return GenerateDeleteView(
        deleted=sum(r.record for r in results), files_deleted=sum(len(r.deleted) for r in results), records_only=False, reason=reason
    )


def _check_job_id(job_id: str) -> None:
    if not re.match(JOB_ID_PATTERN, job_id):
        raise ApiError(ErrorCode.invalid_request, f"无效的任务 ID：{job_id}")


class GenerateService:
    def __init__(
        self,
        *,
        deploy: GenerateDeploy,
        project_root: Path,
        local: LocalComfy,
        api: Any = comfy_api,
    ) -> None:
        self._deploy = deploy
        self._root = project_root
        self._local = local
        self._api = api  # the calls to the instance (manager/comfy_api.py)
        self._meta: OrderedDict[tuple[tuple[str, str], str], JobMeta] = OrderedDict()
        self._reading: dict[tuple[tuple[str, str], str], Future[JobMeta | None]] = {}  # record reads now running
        self._meta_lock = threading.Lock()  # both of the above
        self._pool = ThreadPoolExecutor(max_workers=DETAIL_WORKERS, thread_name_prefix="colab-job-record")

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

    def _offer(self, rec: MachineRecord, inst: MachineInstanceRecord, snap: RoutesSnapshot) -> Target:
        key = (rec.id, inst.entry_id)
        route = self.target(rec, inst, snap)
        if route is None or not route.forwardable:
            return Target(key, None, not_ready_reason(route))
        sock = route.sock_path
        if rec.workflow_sha256 is None:
            return Target(key, sock, OLD_DEPLOYMENT)
        plan_entry = self._plan_entry(rec, inst.entry_id)
        for wf in (plan_entry.get("engine_args") or {}).get("workflows") or []:
            found = load_entry_workflow(self._root, str(wf.get("source") or ""))
            if found is None:
                continue
            raw, doc, entry = found
            if hashlib.sha256(raw).hexdigest() != rec.workflow_sha256.get(str(wf.get("name"))):
                return Target(key, sock, WORKFLOW_UPDATED)
            return Target(key, sock, None, str(wf.get("name")), doc, entry, max_upload_bytes(plan_entry))
        return Target(key, sock, NO_ENTRY_WORKFLOW)

    @staticmethod
    def _plan_entry(rec: MachineRecord, entry_id: str) -> Mapping[str, Any]:
        for inst in (rec.plan or {}).get("instances") or []:
            if inst.get("entry_id") == entry_id:
                return inst.get("entry") or {}
        return {}

    def _local_target(self, entry_id: str) -> Target:
        local = self._local.target(entry_id)
        return Target(
            (LOCAL_ID, entry_id), local.upstream, local.reason, local.workflow_name, local.workflow, local.entry, None, local.unavailable
        )

    def _require(self, machine_id: str, entry_id: str, *, offered: bool) -> Target:
        """409 not_offered with the reason unless the target is reachable (and offered, when asked)."""
        if machine_id == LOCAL_ID:
            target = self._local_target(entry_id)
        else:
            rec = self._deploy.get_record(machine_id)
            inst = next((i for i in rec.instances if i.entry_id == entry_id), None)
            if inst is None or inst.kind not in GENERATE_KINDS:
                raise ApiError(ErrorCode.not_found, f"机器 {machine_id} 上没有图像/视频实例 {entry_id}")
            target = self._offer(rec, inst, self._deploy.routes())
        if target.upstream is None or (offered and target.reason is not None):
            raise ApiError(ErrorCode.not_offered, target.reason or "实例不可用")
        return target

    def stream_upstream(self, machine_id: str, entry_id: str, *, offered: bool) -> Upstream:
        target = self._require(machine_id, entry_id, offered=offered)
        assert target.upstream is not None
        return target.upstream

    # ---------------------------------------------------------------- schema / preview / submit

    def schema(self, machine_id: str, entry_id: str) -> WorkflowSchemaView:
        return self._schema(self._require(machine_id, entry_id, offered=True))

    def _schema(self, target: Target) -> WorkflowSchemaView:
        assert target.upstream and target.entry and target.workflow is not None and target.workflow_name
        try:
            info = self._api.object_info(target.upstream, target.entry.class_type)
            return build_schema(
                target.workflow_name,
                target.workflow,
                info,
                max_upload_bytes=target.max_upload_bytes,
                unavailable=target.unavailable,
            )
        except (ComfyApiError, WorkflowSchemaError) as exc:
            raise _upstream_error("读取实例的入口节点定义失败", exc) from exc

    @staticmethod
    def _describe(
        entry: EntryRef, params: Mapping[str, Any], media_sizes: Mapping[str, Sequence[tuple[int, int]]] | None = None
    ) -> dict[str, Any] | None:
        """What the entry node's own rule says of these values (mode, picture size, ignored params), or None for an
        entry node without modes. A request the node would refuse is `invalid_request` with its reason."""
        describe = DESCRIBERS.get(entry.class_type)
        if describe is None:
            return None
        try:
            # media params arrive as lists of file names; the entry node reads them encoded
            return describe({k: join_specs(v) if isinstance(v, list) else v for k, v in params.items()}, media_sizes)
        except RouterError as exc:
            raise ApiError(ErrorCode.invalid_request, str(exc)) from exc

    def preview(self, machine_id: str, entry_id: str, req: GeneratePreviewRequest) -> GeneratePreviewView:
        """The mode and picture size a request would have; computed here from the entry node's own rule, no call to the instance."""
        target = self._require(machine_id, entry_id, offered=True)
        assert target.entry is not None
        shown = self._describe(target.entry, req.params, req.media_sizes)
        if shown is None:
            return GeneratePreviewView(mode=None, mode_label=None, width=None, height=None, summary=None)
        return GeneratePreviewView(**shown)

    def submit(
        self,
        machine_id: str,
        entry_id: str,
        client_id: str,
        params: dict[str, Any],
        source_id: str | None = None,
    ) -> GenerateSubmitView:
        target = self._require(machine_id, entry_id, offered=True)  # re-checks the recorded hash
        schema = self._schema(target)
        assert target.workflow is not None and target.upstream is not None and target.entry is not None
        shown = self._describe(target.entry, params)
        try:
            graph = fill(target.workflow, schema, params, ignored=shown["ignored"] if shown else ())
        except WorkflowSchemaError as exc:
            raise ApiError(ErrorCode.invalid_request, str(exc)) from exc
        extra_data: dict[str, Any] = {"colab_page": True}
        if source_id is not None:
            extra_data["colab_source"] = source_id
        try:
            result = self._api.submit_prompt(target.upstream, graph, client_id, extra_data=extra_data)
        except PromptRejected as exc:
            raise ApiError(ErrorCode.upstream_rejected, "实例拒绝了这次生成", details={"reasons": exc.reasons}) from exc
        except ComfyApiError as exc:
            raise _upstream_error("提交到实例失败", exc) from exc
        return GenerateSubmitView(prompt_id=result.prompt_id, number=result.number)

    # ---------------------------------------------------------------- jobs

    def jobs(self, machine_id: str, entry_id: str) -> GenerateJobsView:
        target = self._require(machine_id, entry_id, offered=False)
        assert target.upstream is not None
        try:
            jobs = self._api.list_jobs(target.upstream, limit=JOB_LIST_LIMIT)
        except ComfyApiError as exc:
            raise _upstream_error("读取实例任务列表失败", exc) from exc
        base = media_path(machine_id, entry_id)
        return GenerateJobsView(jobs=job_views(jobs, lambda ref: view_url(base, ref), self._metas(target, jobs)))

    def _metas(self, target: Target, jobs: list[dict[str, Any]]) -> dict[str, JobMeta]:
        """What the records of the finished jobs say: from the cache, or read now (a few at a time, joining a read
        another list already started), for as long as the deadline allows."""
        if target.entry is None:
            return {}
        finished = [str(j["id"]) for j in jobs if j.get("status") not in IN_FLIGHT and not vm.is_smoke_job(j)]
        known: dict[str, JobMeta] = {}
        reads: dict[Future[JobMeta | None], str] = {}
        with self._meta_lock:
            for job_id in finished:
                key = (target.key, job_id)
                if key in self._meta:
                    known[job_id] = self._meta[key]
                    continue
                read = self._reading.get(key)
                if read is None:
                    read = self._reading[key] = self._pool.submit(self._read_meta, target, job_id)
                reads[read] = job_id
        done, _still_reading = wait(reads, timeout=LIST_READS_DEADLINE_S)
        for read in done:
            meta = read.result()
            if meta is not None:  # None: not readable now, shown without and asked again at the next look
                known[reads[read]] = meta
        return known

    def _read_meta(self, target: Target, job_id: str) -> JobMeta | None:
        """Read one record and keep what it says in the cache, whether or not a list still waits for it."""
        key = (target.key, job_id)
        meta: JobMeta | None = None
        try:
            meta = self._record_meta(target, job_id)
        finally:
            with self._meta_lock:
                del self._reading[key]
                if meta is not None:
                    self._meta[key] = meta
                    while len(self._meta) > DETAIL_CACHE_SIZE:
                        self._meta.popitem(last=False)
        return meta

    def _record_meta(self, target: Target, job_id: str) -> JobMeta | None:
        assert target.upstream is not None
        try:
            job = self._api.get_job(target.upstream, job_id, timeout=DETAIL_TIMEOUT_S)
        except ComfyApiError:
            return None  # not readable now: listed without, asked again at the next look
        workflow = job.get("workflow") or {}
        return meta_of(target.entry, workflow.get("prompt"), workflow.get("extra_data"))

    def job_detail(self, machine_id: str, entry_id: str, job_id: str) -> GenerateJobDetailView:
        """One record: what was submitted (when it is known), what the run used, and what can be done with it."""
        target = self._require(machine_id, entry_id, offered=False)
        assert target.upstream is not None
        _check_job_id(job_id)
        job, prompt, extra_data, ahead = self._read_job(target, job_id)
        if vm.is_smoke_job(job):
            raise ApiError(ErrorCode.not_found, f"任务 {job_id} 不存在")  # self-tests are not listed either
        base = media_path(machine_id, entry_id)
        outputs = job.get("outputs") or {}
        found = entry_node(prompt, target.entry)
        meta = meta_of(target.entry, prompt, extra_data)
        view = job_view(job, lambda ref: view_url(base, ref), ahead, meta)
        route = route_info(outputs.get(found[0])) if found is not None else {}
        out = vm.job_media_output(job)
        return GenerateJobDetailView(
            job=view,
            params=self._params_of(target, found[1]["inputs"], base) if found is not None and target.reason is None else None,
            reusable=self._reusable(target, view.status, found),
            seed=int_or_none(route.get("seed")),
            width=int_or_none(route.get("width")),
            height=int_or_none(route.get("height")),
            steps=int_or_none(route.get("steps")),
            submitter="page" if isinstance(extra_data, dict) and extra_data.get("colab_page") else "other",
            output=(
                GenerateMediaRefView(spec=output_spec(out["filename"], out["subfolder"]), url=view_url(base, out))
                if out is not None and out["type"] == "output"
                else None
            ),
        )

    def _read_job(self, target: Target, job_id: str) -> tuple[dict[str, Any], Any, Any, int | None]:
        """The job with its submitted graph and extra_data (None when unknown) and, while queued or running,
        its place in the queue. A finished job's record has them; a queued or running one is looked up in the queue."""
        assert target.upstream is not None
        try:
            job = self._api.get_job(target.upstream, job_id)
            if job.get("status") in IN_FLIGHT:
                queue = self._api.queue(target.upstream)
                waiting = [*queue.running, *queue.pending]
                item = next((q for q in waiting if q.id == job_id), None)
                if item is not None:
                    ahead = 0 if job.get("status") == "in_progress" else waiting.index(item)
                    return job, item.prompt, item.extra_data, ahead
                job = self._api.get_job(target.upstream, job_id)  # it ended between the two looks
        except JobNotFound as exc:
            raise ApiError(ErrorCode.not_found, f"任务 {job_id} 不存在（可能已被删除）") from exc
        except ComfyApiError as exc:
            raise _upstream_error("读取任务失败", exc) from exc
        workflow = job.get("workflow") or {}
        return job, workflow.get("prompt"), workflow.get("extra_data"), None

    def _params_of(self, target: Target, inputs: Mapping[str, Any], base: str) -> dict[str, Any]:
        """The entry node's inputs as submitted, for the params of the current schema; media as refs to preview and reuse.
        An input that cannot be a value of the form is left out (the form keeps its own): one wired to another node,
        or a media list that cannot be read (typed by hand elsewhere, e.g. `[a.png`)."""
        params: dict[str, Any] = {}
        for param in self._schema(target).params:
            value = inputs.get(param.name)
            if param.name not in inputs or is_link(value):
                continue
            if param.type != "media":
                params[param.name] = value
                continue
            try:
                specs = split_specs(value if isinstance(value, str) else "")
            except RouterError:
                continue
            params[param.name] = [media_ref(spec, base).model_dump() for spec in specs]
        return params

    @staticmethod
    def _reusable(target: Target, status: str, found: tuple[str, dict[str, Any]] | None) -> ActionView:
        if status in IN_FLIGHT:
            return ActionView(allowed=False, reason=NOT_FINISHED)
        if target.reason is not None:
            return ActionView(allowed=False, reason=target.reason)
        if found is None:
            return ActionView(allowed=False, reason=NOT_THIS_MODEL)
        return ActionView(allowed=True)

    def cancel(self, machine_id: str, entry_id: str, job_id: str) -> GenerateCancelView:
        """Interrupt a running job or dequeue a pending one; cancelled is false when it had already ended."""
        target = self._require(machine_id, entry_id, offered=False)
        assert target.upstream is not None
        _check_job_id(job_id)
        try:
            return GenerateCancelView(cancelled=self._api.cancel_job(target.upstream, job_id))
        except ComfyApiError as exc:
            raise _upstream_error("取消任务失败", exc) from exc

    def delete_jobs(self, machine_id: str, entry_id: str, ids: list[str]) -> GenerateDeleteView:
        """Drop these finished jobs and the files they saved; an id that is queued, running, or unknown is left alone."""
        target = self._require(machine_id, entry_id, offered=False)
        return self._delete(
            target, "删除任务记录失败", lambda up: self._api.delete_with_outputs(up, ids), lambda up: self._api.delete_history(up, ids)
        )

    def clear_jobs(self, machine_id: str, entry_id: str) -> GenerateDeleteView:
        """Drop every finished job and the files they saved; queued and running jobs stay."""
        target = self._require(machine_id, entry_id, offered=False)
        return self._delete(target, "清空任务记录失败", self._api.clear_with_outputs, self._api.clear_history)

    def _delete(
        self,
        target: Target,
        what: str,
        with_files: Callable[[Upstream], list[DeletedRecord]],
        records: Callable[[Upstream], None],
    ) -> GenerateDeleteView:
        """With the files, where the target's colab_routers can; else the records only, and the view says why."""
        assert target.upstream is not None
        try:
            try:
                return _deleted_view(with_files(target.upstream))
            except RouteMissing:
                records(target.upstream)
        except ComfyApiError as exc:
            raise _upstream_error(what, exc) from exc
        reason = RECORDS_ONLY_LOCAL if target.key[0] == LOCAL_ID else RECORDS_ONLY_CLOUD
        return GenerateDeleteView(deleted=None, files_deleted=0, records_only=True, reason=reason)
