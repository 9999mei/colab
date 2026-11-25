"""Weight file names a workflow's loader nodes use, read from the model's catalog entry by role.

The builders take names from here instead of repeating them; the catalog validator then checks every
built workflow's loader names against the same entry (manager/catalog_comfy.py). The raw models.json
is read on purpose: a builder must run while the workflow file it regenerates is still out of date.
Stdlib only.
"""

from __future__ import annotations

import json
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parents[2] / "models.json"


def _loader_name(target: str) -> str:
    """"vae/x.safetensors" -> "x.safetensors": loaders name files below their models folder."""
    _folder, sep, name = target.partition("/")
    if not sep or not name:
        raise ValueError(f"weight target {target!r} has no models folder")
    return name


def weight_names(model_id: str, catalog_path: Path = CATALOG_PATH) -> dict[str, str]:
    """role -> loader file name; a converted file replaces the name of its source role."""
    doc = json.loads(catalog_path.read_text(encoding="utf-8"))
    entries = [m for m in doc["models"] if m.get("id") == model_id]
    if len(entries) != 1:
        raise ValueError(f"{catalog_path} has {len(entries)} entries with id {model_id!r}")
    args = entries[0]["engine_args"]
    names = {f["role"]: _loader_name(f["target"]) for f in args["files"]}
    for conv in args.get("convert", []):
        names[conv["source"]] = _loader_name(conv["target"])
    return names
