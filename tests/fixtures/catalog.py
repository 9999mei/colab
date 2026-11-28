"""Single-source catalog test fixture derived from the repository's real models.json."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
REAL_CATALOG_PATH = PROJECT_ROOT / "models.json"


def load_real_catalog_dict() -> dict[str, Any]:
    """Read and deep-copy the real models.json as the single source for catalog fixtures."""
    return copy.deepcopy(json.loads(REAL_CATALOG_PATH.read_text(encoding="utf-8")))


def write_catalog_copy(target: Path, mutate: Any = None) -> Path:
    """Write a copy of models.json to target, optionally mutating the dict first."""
    data = load_real_catalog_dict()
    if mutate is not None:
        mutate(data)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def own_names(catalog: Any) -> dict[str, str]:
    """Every entry under its own served name: placement.instance_plan's `served` for a machine whose models no other
    machine serves."""
    return {e.id: e.served_name for e in catalog.models.values()}
