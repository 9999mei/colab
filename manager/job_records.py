"""Reading ComfyUI's job records for 生成 (logic): the views of a job list, what a finished job's record says of its
request (mode, the record it was made from), the entry node of a submitted graph and what a run reports of itself,
and the addresses of media. Pure functions of the records; no call to an instance and no rule of what may be done."""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from comfy_assets.custom_nodes.colab_routers import DESCRIBERS
from comfy_assets.custom_nodes.colab_routers.media import RouterError, split_annotation
from comfy_assets.workflows.workflow_format import EntryRef
from manager import vm
from manager.contract import GenerateJobView, GenerateMediaRefView, GenerateMediaView

IN_FLIGHT = ("pending", "in_progress")

_MEDIA_KINDS: dict[str, str] = {
    **dict.fromkeys(("png", "jpg", "jpeg", "webp", "gif", "bmp", "avif"), "image"),
    **dict.fromkeys(("mp4", "webm", "mov", "mkv", "avi"), "video"),
    **dict.fromkeys(("wav", "mp3", "flac", "ogg", "m4a", "aac", "opus"), "audio"),
}


@dataclass(frozen=True)
class JobMeta:
    """What a finished job's record says of the request: its mode, and the record it was made from."""

    mode: str | None
    mode_label: str | None
    source_id: str | None


def media_kind(filename: str) -> str:
    return _MEDIA_KINDS.get(PurePosixPath(filename).suffix.lower().lstrip("."), "other")


def media_path(machine_id: str, entry_id: str) -> str:
    return f"/api/generate/{urllib.parse.quote(machine_id, safe='')}/{urllib.parse.quote(entry_id, safe='')}/media"


def view_url(base: str, ref: Mapping[str, str]) -> str:
    return f"{base}?{urllib.parse.urlencode(dict(ref))}"


def _job_error(job: Mapping[str, Any]) -> str | None:
    err = job.get("execution_error")
    if isinstance(err, Mapping):
        return str(err.get("exception_message") or err.get("exception_type") or json.dumps(err, ensure_ascii=False))
    return str(err) if err else None


def _seconds(ms: int | float | None) -> float | None:
    """ComfyUI's job times are Unix milliseconds; the contract's times are Unix seconds."""
    return None if ms is None else ms / 1000


def job_view(
    job: Mapping[str, Any], media_url: Callable[[Mapping[str, str]], str], ahead: int | None, meta: JobMeta | None = None
) -> GenerateJobView:
    status = job.get("status")
    ref = vm.job_media_output(dict(job))
    return GenerateJobView(
        id=str(job.get("id")),
        status=status,
        ahead=ahead,
        create_time=_seconds(job.get("create_time")),
        start_time=_seconds(job.get("execution_start_time")),
        end_time=_seconds(job.get("execution_end_time")),
        error=_job_error(job) if status == "failed" else None,
        media=GenerateMediaView(url=media_url(ref), kind=media_kind(ref["filename"])) if ref else None,
        mode=meta.mode if meta else None,
        mode_label=meta.mode_label if meta else None,
        source_id=meta.source_id if meta else None,
    )


def job_views(
    jobs: list[dict[str, Any]],
    media_url: Callable[[Mapping[str, str]], str],
    meta: Mapping[str, JobMeta] | None = None,
) -> list[GenerateJobView]:
    """The instance's jobs (newest first) without self-test jobs; `ahead` counts every queued job
    (self-tests included) before a pending one; `meta` holds what is known of the finished ones' records."""
    queue = sorted(
        (j for j in jobs if j.get("status") in IN_FLIGHT),
        key=lambda j: (j.get("status") != "in_progress", j.get("priority", 0)),
    )
    position = {j.get("id"): i for i, j in enumerate(queue)}
    views = []
    for job in jobs:
        if vm.is_smoke_job(job):
            continue
        status = job.get("status")
        ahead = 0 if status == "in_progress" else position.get(job.get("id")) if status == "pending" else None
        views.append(job_view(job, media_url, ahead, (meta or {}).get(str(job.get("id")))))
    return views


def entry_node(prompt: Any, entry: EntryRef | None) -> tuple[str, dict[str, Any]] | None:
    """The entry node of a submitted graph: the bundled workflow's own node, else the first of its class."""
    if entry is None or not isinstance(prompt, dict):
        return None
    own = prompt.get(entry.node_id)
    if isinstance(own, dict) and own.get("class_type") == entry.class_type and isinstance(own.get("inputs"), dict):
        return entry.node_id, own
    for node_id, node in prompt.items():
        if isinstance(node, dict) and node.get("class_type") == entry.class_type and isinstance(node.get("inputs"), dict):
            return str(node_id), node
    return None


def route_info(ui: Any) -> dict[str, Any]:
    """The entry node's ui output of a finished job (what it actually ran with): its first item."""
    if isinstance(ui, dict):
        for items in ui.values():
            if isinstance(items, list) and items and isinstance(items[0], dict):
                return items[0]
    return {}


def int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def media_ref(spec: str, base: str) -> GenerateMediaRefView:
    """A media value as the page can use it: the value itself and an address to preview it."""
    if spec.startswith(("http://", "https://", "data:")):
        return GenerateMediaRefView(spec=spec, url=spec)
    kind, name = split_annotation(spec)
    subfolder, _, filename = name.rpartition("/")
    return GenerateMediaRefView(spec=spec, url=view_url(base, {"filename": filename, "subfolder": subfolder, "type": kind}))


def meta_of(entry: EntryRef | None, prompt: Any, extra_data: Any) -> JobMeta:
    """What a record says of its request: the mode the entry node's own rule gives its inputs (None for an entry
    node without modes, a graph of another model, or inputs it would have refused), and the record it was made
    from (`extra_data.colab_source`, when it is an id)."""
    found = entry_node(prompt, entry)
    mode = label = None
    describe = DESCRIBERS.get(entry.class_type) if entry is not None else None
    if found is not None and describe is not None:
        try:
            # only text values: a graph made elsewhere may wire an input to another node
            shown = describe({k: v for k, v in found[1]["inputs"].items() if isinstance(v, str)})
            mode, label = shown["mode"], shown["mode_label"]
        except RouterError:
            pass  # a request the entry node would have refused: no mode
    source = extra_data.get("colab_source") if isinstance(extra_data, dict) else None
    return JobMeta(mode=mode, mode_label=label, source_id=source if isinstance(source, str) else None)
