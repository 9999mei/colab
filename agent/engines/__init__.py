"""VM engine registry (stdlib only; registers vLLM and ComfyUI)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

from agent.plan import InstancePlan


class DeterministicFailure(RuntimeError):
    """Non-recoverable VM failure triggering 30s grace + immediate unassign()."""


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

    # --- Phase 2 backward-compatible lifecycle hooks ---

    def install_for(
        self,
        instances: list[InstancePlan],
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
    ) -> None:
        """Install engine runtime with access to target instances and progress updates."""
        del instances, progress_fn
        self.install(run_fn, log_fn)

    def download_for(
        self,
        inst: InstancePlan,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
    ) -> Path:
        """Download weights with optional step progress updates."""
        del progress_fn
        return self.download(inst, run_fn, log_fn)

    def convert(
        self,
        inst: InstancePlan,
        model_dir: Path,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
    ) -> None:
        """Optional weight conversion phase after download and before start."""
        del inst, model_dir, run_fn, log_fn, progress_fn

    def can_reuse(
        self,
        inst: InstancePlan,
        log_fn: Callable[[str], None] = lambda _m: None,
    ) -> bool:
        """Return True if an already-running healthy process on inst.port matches this instance.

        Engines overriding this must raise RuntimeError when inst.port is occupied by a
        different model/instance instead of silently adopting or spawning a duplicate.
        """
        del log_fn
        return self.is_healthy(inst)

    def smoke(
        self,
        inst: InstancePlan,
        model_dir: Path,
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
        *,
        timeout_s: float | None = None,
        log_path: Path | None = None,
        reused: bool = False,
    ) -> None:
        """Optional post-start smoke verification executed before marking instance ready."""
        del inst, model_dir, log_fn, progress_fn, timeout_s, log_path, reused

    def stop(
        self,
        inst: InstancePlan,
        proc: Any,
        log_fn: Callable[[str], None] = lambda _m: None,
    ) -> None:
        """Stop a spawned engine process cleanly."""
        del inst
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except Exception:  # noqa: BLE001
                    proc.kill()
                    proc.wait(timeout=5.0)
        except Exception as exc:  # noqa: BLE001
            log_fn(f"停止引擎子进程时忽略异常：{exc}")


ENGINE_REGISTRY: dict[str, type[Engine]] = {}


def register_engine(cls: type[Engine]) -> type[Engine]:
    ENGINE_REGISTRY[cls.name] = cls
    return cls


def get_engine(name: str) -> Engine:
    # Lazily load built-in engines whenever a requested name is not yet registered.
    if name not in ENGINE_REGISTRY:
        from agent.engines import vllm as _vllm  # noqa: F401
        from agent.engines import comfy as _comfy  # noqa: F401
    cls = ENGINE_REGISTRY.get(name)
    if cls is None:
        raise ValueError(f"unsupported VM engine: {name!r}")
    return cls()
