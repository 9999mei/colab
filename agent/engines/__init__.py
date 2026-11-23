"""VM engine registry (stdlib only; Phase 1 registers vLLM, Phase 2 adds ComfyUI)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from agent.plan import InstancePlan


class Engine(ABC):
    name: str

    @abstractmethod
    def steps(self, instances: list[InstancePlan]) -> list[dict[str, Any]]:
        """Derive ordered step items for status.json."""

    @abstractmethod
    def install(
        self, run_fn: Callable[..., None], log_fn: Callable[[str], None]
    ) -> None:
        """Install engine runtime packages once per machine."""

    @abstractmethod
    def download(
        self,
        inst: InstancePlan,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
    ) -> Path:
        """Download weights for inst and return local model directory."""

    @abstractmethod
    def start(
        self,
        inst: InstancePlan,
        model_dir: Path,
        log_path: Path,
        popen_fn: Callable[..., Any],
    ) -> Any:
        """Launch engine server process for inst."""

    @abstractmethod
    def is_healthy(self, inst: InstancePlan) -> bool:
        """Return True if instance HTTP health endpoint responds 200."""

    @abstractmethod
    def measure(self, inst: InstancePlan) -> dict[str, Any]:
        """Return {busy: bool, activity: str, view: dict} for watchdog and status."""


ENGINE_REGISTRY: dict[str, type[Engine]] = {}


def register_engine(cls: type[Engine]) -> type[Engine]:
    ENGINE_REGISTRY[cls.name] = cls
    return cls


def get_engine(name: str) -> Engine:
    # Ensure built-in Phase 1 engine is loaded on first lookup.
    if not ENGINE_REGISTRY:
        from agent.engines import vllm as _vllm  # noqa: F401
    cls = ENGINE_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unsupported VM engine: {name!r}")
    return cls()
