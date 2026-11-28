"""Deleting finished jobs together with the files they saved: `POST /colab/history/delete {"ids": [...]}` and
`POST /colab/history/clear` on ComfyUI's own server (registered by this package's __init__ when ComfyUI imports it;
ComfyUI serves them under /api as well).

ComfyUI's own `POST /history` drops records only; what a job saved stays in the output folder. Here each record's
saved outputs (the ui items of type "output" its nodes report, the files /view serves; never an input or a temp
file) are deleted first, each checked to stay inside the output folder, and then the record. A file already gone is
"missing"; one that resolves outside the output folder, is not a regular file, or cannot be removed is "refused"
with the reason and stays where it is. Queued and running jobs have no record yet and are not touched; a job that
finishes while a clear runs keeps its record and its files.

Answer: {"results": [{"id", "record": bool (a record of this id was there and is deleted), "deleted": [name],
"missing": [name], "refused": [{"file": name, "reason": str}]}, ...]}, one item per id in the order asked (a clear:
every record there was); name = "<subfolder/>filename". A delete body that is not {"ids": [non-empty strings]} is
answered 400 {"error": reason}.

Standard library at top level (the manager and the unit tests import this package); aiohttp is ComfyUI's.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from .media import MediaResolver, RouterError, output_spec

DELETE_PATH = "/colab/history/delete"
CLEAR_PATH = "/colab/history/clear"


class History(Protocol):
    """What the routes use of ComfyUI's PromptQueue (execution.py)."""

    def get_history(self, prompt_id: str | None = None) -> dict[str, Any]: ...
    def delete_history_item(self, id_to_delete: str) -> None: ...


def saved_outputs(record: Mapping[str, Any]) -> list[tuple[str, str]]:
    """(subfolder, filename) of each file a record's nodes saved to the output folder, once each, in node order."""
    found: list[tuple[str, str]] = []
    for ui in (record.get("outputs") or {}).values():
        for items in ui.values() if isinstance(ui, Mapping) else ():
            for item in items if isinstance(items, (list, tuple)) else ():
                if not isinstance(item, Mapping) or item.get("type") != "output" or not isinstance(item.get("filename"), str):
                    continue
                saved = (str(item.get("subfolder") or ""), item["filename"])
                if saved not in found:
                    found.append(saved)
    return found


def _delete_saved(record: Mapping[str, Any], resolver: MediaResolver) -> dict[str, Any]:
    deleted: list[str] = []
    missing: list[str] = []
    refused: list[dict[str, str]] = []
    for subfolder, filename in saved_outputs(record):
        name = f"{subfolder}/{filename}" if subfolder else filename
        try:
            path = resolver.local_path(output_spec(filename, subfolder))
        except RouterError as exc:
            refused.append({"file": name, "reason": str(exc)})
            continue
        if not os.path.lexists(path):
            missing.append(name)
            continue
        if not os.path.isfile(path):
            refused.append({"file": name, "reason": "not a regular file"})
            continue
        try:
            os.remove(path)
        except FileNotFoundError:
            missing.append(name)
        except OSError as exc:
            refused.append({"file": name, "reason": str(exc)})
        else:
            deleted.append(name)
    return {"deleted": deleted, "missing": missing, "refused": refused}


def delete_records(history: History, ids: Sequence[str], resolver: MediaResolver) -> list[dict[str, Any]]:
    """Each record's saved outputs, then the record; an id without a record is reported and left alone."""
    results: list[dict[str, Any]] = []
    for job_id in ids:
        record = history.get_history(prompt_id=job_id).get(job_id)
        if record is None:
            results.append({"id": job_id, "record": False, "deleted": [], "missing": [], "refused": []})
            continue
        files = _delete_saved(record, resolver)
        history.delete_history_item(job_id)
        results.append({"id": job_id, "record": True, **files})
    return results


def clear_records(history: History, resolver: MediaResolver) -> list[dict[str, Any]]:
    """Every record there is now, with its saved outputs."""
    return delete_records(history, list(history.get_history()), resolver)


def _ids_of(body: Any) -> list[str]:
    ids = body.get("ids") if isinstance(body, dict) else None
    if not isinstance(ids, list) or not all(isinstance(i, str) and i for i in ids):
        raise RouterError(f'the body must be {{"ids": [job id, ...]}}, got {str(body)[:200]}')
    return ids


def register(server: Any) -> None:
    """Add the routes to ComfyUI's PromptServer; it must run before ComfyUI builds its app, as custom nodes are
    imported. Each answer is computed without yielding to the event loop, so two requests never interleave."""
    from aiohttp import web

    from .media import comfy_resolver

    @server.routes.post(DELETE_PATH)
    async def delete(request: Any) -> Any:
        try:
            ids = _ids_of(await request.json())
        except ValueError as exc:  # not JSON (JSONDecodeError), or not {"ids": [...]} (RouterError)
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response({"results": delete_records(server.prompt_queue, ids, comfy_resolver())})

    @server.routes.post(CLEAR_PATH)
    async def clear(_request: Any) -> Any:
        return web.json_response({"results": clear_records(server.prompt_queue, comfy_resolver())})
