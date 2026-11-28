"""A ComfyUI instance's JSON API in memory: what GenerateService calls (its `api` seam), with a queue, a history,
node definitions, and a record of what was sent. Jobs are given as ComfyUI reports them: the list shape of
`GET /api/jobs`, and for a finished one the submitted graph, its extra_data, and its outputs of `GET /api/jobs/{id}`.
Deleting a finished job with its files reports the files its outputs name (the routes' own rule, colab_routers
history.saved_outputs) as deleted, except those in `refuse`; without `files_route` the instance has no such route.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Any

from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from comfy_assets.custom_nodes.colab_routers.history import DELETE_PATH, saved_outputs
from manager.comfy_api import DeletedRecord, JobNotFound, PromptRejected, QueueItem, QueueState, RouteMissing, SubmitResult

IN_FLIGHT = ("pending", "in_progress")


@dataclass
class FakeJob:
    listing: dict[str, Any]  # the item of GET /api/jobs
    prompt: dict[str, Any] | None = None  # the submitted graph
    extra_data: dict[str, Any] | None = None
    outputs: dict[str, Any] | None = None  # node id -> ui / saved outputs (a finished job)


class FakeInstance:
    def __init__(self) -> None:
        self.jobs: list[FakeJob] = []  # newest first
        self.submitted: list[tuple[dict[str, Any], str, dict[str, Any] | None]] = []
        self.reject: list[str] | None = None
        self.cancelled: list[str] = []
        self.cancel_result = True
        self.deleted: list[str] = []
        self.cleared = 0
        self.files_route = True  # its colab_routers has the routes that delete records with their files
        self.refuse: dict[str, str] = {}  # saved file ("<subfolder/>name") -> why the instance leaves it in place
        self.calls: list[str] = []  # the name of every call made, in order
        self.detail_reads: list[str] = []  # job ids asked for by get_job
        self.fail_detail: set[str] = set()  # job ids whose record cannot be read (JobNotFound)
        self.hold: dict[str, threading.Event] = {}  # job id -> a read of its record answers once this is set

    def add(self, listing: dict[str, Any], **record: Any) -> FakeJob:
        job = FakeJob(listing=listing, **record)
        self.jobs.append(job)
        return job

    # ---------------------------------------------------------------- the api seam

    def object_info(self, _upstream: Any, class_type: str, **_kw: Any) -> dict[str, Any]:
        self.calls.append("object_info")
        return json.loads(json.dumps({"input": NODE_CLASS_MAPPINGS[class_type].INPUT_TYPES()}))

    def submit_prompt(
        self, _upstream: Any, graph: dict[str, Any], client_id: str, *, extra_data: dict[str, Any] | None = None, **_kw: Any
    ) -> SubmitResult:
        self.calls.append("submit_prompt")
        if self.reject is not None:
            raise PromptRejected(self.reject)
        self.submitted.append((graph, client_id, extra_data))
        return SubmitResult(prompt_id="p-9", number=4)

    def list_jobs(self, _upstream: Any, *, limit: int, **_kw: Any) -> list[dict[str, Any]]:
        self.calls.append("list_jobs")
        return [j.listing for j in self.jobs][:limit]

    def get_job(self, _upstream: Any, job_id: str, **_kw: Any) -> dict[str, Any]:
        self.calls.append("get_job")
        self.detail_reads.append(job_id)
        if job_id in self.hold and not self.hold[job_id].wait(timeout=30):
            raise AssertionError(f"the read of {job_id} was held for 30 s and never let go")
        job = next((j for j in self.jobs if j.listing["id"] == job_id), None)
        if job is None or job_id in self.fail_detail:
            raise JobNotFound(f"实例上没有任务 {job_id}")
        if job.listing["status"] in IN_FLIGHT:
            return dict(job.listing)  # a queued or running job has neither its prompt nor its outputs here
        return {
            **job.listing,
            "outputs": job.outputs or {},
            "workflow": {"prompt": job.prompt, "extra_data": job.extra_data},
        }

    def queue(self, _upstream: Any, **_kw: Any) -> QueueState:
        self.calls.append("queue")
        def items(status: str) -> tuple[QueueItem, ...]:
            return tuple(
                QueueItem(j.listing["id"], j.prompt or {}, j.extra_data or {}) for j in self.jobs if j.listing["status"] == status
            )

        return QueueState(running=items("in_progress"), pending=items("pending"))

    def cancel_job(self, _upstream: Any, job_id: str, **_kw: Any) -> bool:
        self.calls.append("cancel_job")
        self.cancelled.append(job_id)
        return self.cancel_result

    def delete_history(self, _upstream: Any, ids: list[str], **_kw: Any) -> None:
        self.calls.append("delete_history")
        self.deleted.extend(ids)
        self.jobs = [j for j in self.jobs if j.listing["id"] not in ids]

    def clear_history(self, _upstream: Any, **_kw: Any) -> None:
        self.calls.append("clear_history")
        self.cleared += 1
        self.jobs = [j for j in self.jobs if j.listing["status"] in IN_FLIGHT]

    def delete_with_outputs(self, _upstream: Any, ids: list[str], **_kw: Any) -> list[DeletedRecord]:
        self.calls.append("delete_with_outputs")
        return self._drop_with_files(ids)

    def clear_with_outputs(self, _upstream: Any, **_kw: Any) -> list[DeletedRecord]:
        self.calls.append("clear_with_outputs")
        self.cleared += 1
        return self._drop_with_files([j.listing["id"] for j in self.jobs if j.listing["status"] not in IN_FLIGHT])

    def _drop_with_files(self, ids: list[str]) -> list[DeletedRecord]:
        if not self.files_route:
            raise RouteMissing(f"实例没有 POST {DELETE_PATH}（HTTP 405）")
        results = []
        for job_id in ids:
            job = next((j for j in self.jobs if j.listing["id"] == job_id and j.listing["status"] not in IN_FLIGHT), None)
            if job is None:  # queued, running, or unknown: no record to delete
                results.append(DeletedRecord(job_id, False, (), (), ()))
                continue
            names = [f"{sub}/{name}" if sub else name for sub, name in saved_outputs({"outputs": job.outputs or {}})]
            self.jobs.remove(job)
            self.deleted.append(job_id)
            kept = tuple((n, self.refuse[n]) for n in names if n in self.refuse)
            results.append(DeletedRecord(job_id, True, tuple(n for n in names if n not in self.refuse), (), kept))
        return results
