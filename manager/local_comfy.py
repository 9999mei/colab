"""本机 ComfyUI (business): the local connection of 生成, and what it offers.

The user may run a ComfyUI on this PC (or on a machine of their own network) and generate on it, as on a cloud
instance. This module owns that connection:

- Its settings, in `local_comfy.json` of the manager's config folder (atomic, 0600): whether it is on, its
  address, and which local file the user chose for a role of a model's weights (`weights`: model id -> role ->
  file). Off by default. The address is a bare `http://host:port` whose host is `localhost` or an IPv4 literal
  that is loopback or private (10/8, 172.16/12, 192.168/16): the page may be open to the LAN without a
  password, so the manager never becomes a proxy to other hosts.
- One immutable snapshot of what the ComfyUI there answers, refreshed by a background thread so that no request
  waits for it: every 3 s whether it answers (`GET /queue`, with the counts) and its device with its memory
  (`GET /system_stats`); and when it becomes reachable, when the settings are saved, and every 30 s, the definition
  of every entry class and every loader class of the bundled workflows (`GET /object_info/{class}`), whose combo
  inputs list the files it has. A snapshot names the address it was taken at: one of another address (the settings
  changed while the look ran) is never shown for the new one, which is "connecting" until its own look.
- What it offers: the catalog models of kind image / video with a bundled workflow that marks an entry node.
  Per model one row per marked loader (`LocalWeightView`), and the workflow to run: the bundled one with the
  chosen files, and without the loaders of the optional roles that have no file. A role is optional when a
  param of the entry node names it in `colab_requires`; the others are required. A model is not offered, with
  the reason, when the ComfyUI is not reachable, lacks the entry node, lacks a required file, or has less
  memory than the catalog says the model needs (in that order).
- The project's own runtime (manager/local_runtime.py): each look also sees whether it is set up and whether its
  process runs, whether or not the connection is on. The page may start and stop it (`runtime.controls`) when it is
  set up and the address is this PC's on the port it runs or would run on, and nothing else answers there. With such
  an address, no answer is "stopped" while its process does not run and "connecting" while it starts. The connection's
  switch is the runtime's too: a save that turns it off stops the runtime, and one that turns it on starts it, where
  the page may; the settings are kept whether or not that succeeds. Its memory can be freed without stopping it
  (`POST /free`, any connected ComfyUI).
- The GPU memory it shows: each look also reads this PC's GPU (manager/gpu_memory.py, nvidia-smi), whether or not the
  connection is on, so that it is seen freed once the runtime is stopped. With an address of this PC the figures are
  that reading, and what the runtime's process holds of it; otherwise, or without a reading, what the connected
  ComfyUI reports of its device; with neither, none.

Everything else of a generation (schema, submit, jobs, streams) is `manager/generate.py`, with this module
as its target for the machine id "local".
"""

from __future__ import annotations

import sys
import threading
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from comfy_assets.workflows.workflow_format import (
    EntryRef,
    WeightRef,
    WorkflowFormatError,
    prune_roles,
    weights,
    with_weights,
)
from manager import comfy_api, local_access
from manager.catalog import CatalogStore, ModelEntry
from manager.catalog_comfy import load_entry_workflow
from manager.comfy_api import ComfyApiError, DeviceInfo, NodeMissing
from manager.contract import (
    GENERATE_KINDS,
    ActionView,
    ApiError,
    ErrorCode,
    LocalComfyRequest,
    LocalComfyStatus,
    LocalComfyTestView,
    LocalComfyView,
    LocalModelView,
    LocalRuntimeView,
    LocalWeightView,
)
from manager.gpu_memory import GpuMemory
from manager.local_runtime import RUN_LOG, LocalRuntime, RuntimeProcess
from manager.page_access import StoredSettingError
from manager.proxy import TcpUpstream
from manager.store import JsonStore
from manager.workflow_schema import WorkflowSchemaError, build_schema, missing_weights_reason

LOCAL_ID = "local"  # the {m} of /api/generate/{m}/{e}/...; a machine id is a 16-digit hex token, so none equals it
DEFAULT_URL = "http://127.0.0.1:8188"
QUEUE_INTERVAL_S = 3.0  # how often the ComfyUI is asked whether it answers
DETAIL_INTERVAL_S = 30.0  # how often its node definitions are read again
PROBE_TIMEOUT_S = 5.0
CONNECTING = "正在连接本机 ComfyUI"
NOT_ENABLED = "本机 ComfyUI 未启用"
STOPPED = "本机 ComfyUI 已关闭"
STARTING = "本机 ComfyUI 已启动（pid {pid}），等待它应答；输出见 " + str(RUN_LOG)
NOT_SET_UP = "本机运行时未安装：先运行 python3 scripts/local_comfy.py setup"
NOT_THIS_PC = "地址 {url} 不是这台电脑（127.0.0.1 或 localhost）：管理器只能启停这台电脑上的本机运行时"
OTHER_PORT = "本机运行时正在端口 {port} 上运行（pid {pid}），不是地址 {url} 的端口：把地址改成 http://127.0.0.1:{port}"
OTHER_COMFY = "{url} 上应答的是另一个 ComfyUI，不是项目的本机运行时：管理器不能启停它"
SETTINGS_KEYS = frozenset({"enabled", "url", "weights"})
_GIB = 2**30


class LocalConfigError(StoredSettingError):
    """local_comfy.json cannot be used as it is; the manager cannot start on it."""


@dataclass(frozen=True)
class LocalConfig:
    enabled: bool = False
    url: str = DEFAULT_URL
    weights: Mapping[str, Mapping[str, str]] = field(default_factory=dict)  # model id -> role -> file

    def to_doc(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "url": self.url, "weights": {m: dict(r) for m, r in self.weights.items()}}


def parse_url(url: str) -> TcpUpstream:
    """The address of a local ComfyUI, or `invalid_request` with the reason it is not one."""
    try:
        upstream = TcpUpstream.from_url(url)
    except ValueError as exc:
        raise ApiError(ErrorCode.invalid_request, str(exc)) from exc
    host = upstream.host
    if host != "localhost" and not (local_access.is_loopback(host) or local_access.is_lan(host)):
        raise ApiError(
            ErrorCode.invalid_request,
            f"主机 {host} 不是本机或局域网地址：只接受 localhost、127.x.x.x、10.x.x.x、172.16–31.x.x、192.168.x.x",
        )
    return upstream


def _gib(total_bytes: int) -> float:
    return round(total_bytes / _GIB, 1)


def _config_from_doc(doc: Mapping[str, Any]) -> LocalConfig:
    """The stored settings; an empty document is the default. Raises ValueError naming what is wrong."""
    if not doc:
        return LocalConfig()
    unknown = sorted(set(doc) - SETTINGS_KEYS)
    if unknown:
        raise ValueError(f"没有这些设置项：{', '.join(unknown)}")
    enabled, url, files = doc.get("enabled"), doc.get("url"), doc.get("weights", {})
    if not isinstance(enabled, bool):
        raise ValueError(f"enabled 必须是 true 或 false，读到 {enabled!r}")
    if not isinstance(url, str):
        raise ValueError(f"url 必须是字符串，读到 {url!r}")
    if not isinstance(files, dict) or not all(
        isinstance(m, str)
        and isinstance(roles, dict)
        and all(isinstance(r, str) and isinstance(f, str) and f for r, f in roles.items())
        for m, roles in files.items()
    ):
        raise ValueError(f"weights 必须是 模型 → 角色 → 文件名 的对象，读到 {files!r}")
    try:
        canonical = parse_url(url).url
    except ApiError as exc:
        raise ValueError(f"url 无效：{exc.message}") from exc
    return LocalConfig(enabled=enabled, url=canonical, weights={m: dict(r) for m, r in files.items()})


@dataclass(frozen=True)
class RuntimeLook:
    """What a look saw on this PC: the project's own runtime, and the memory of the GPU (None: no reading)."""

    available: bool = False
    process: RuntimeProcess | None = None
    error: str | None = None  # its processes could not be listed
    gpu: GpuMemory | None = None


@dataclass(frozen=True)
class Snapshot:
    """What the local ComfyUI answered at the last look, and at which address (None: no look was made), with what
    the same look saw of the project's runtime. `infos` maps a node class to its definition, or to None when the
    ComfyUI has no such node."""

    status: LocalComfyStatus
    url: str | None = None
    reason: str | None = None
    running: int | None = None
    pending: int | None = None
    device: DeviceInfo | None = None
    infos: Mapping[str, Mapping[str, Any] | None] = field(default_factory=dict)
    runtime: RuntimeLook = RuntimeLook()


# Before any look (and while off): nothing is known of any address.
NO_LOOK = Snapshot("disabled")


def _on_this_pc(url: str) -> bool:
    host = TcpUpstream.from_url(url).host
    return host == "localhost" or local_access.is_loopback(host)


def _runtime_view(url: str, seen: Snapshot) -> LocalRuntimeView:
    """Whether the page may start and stop the project's runtime for the address `url`, and why not."""
    look, address = seen.runtime, TcpUpstream.from_url(url)
    process = look.process
    reason = None
    if look.error is not None:
        reason = look.error
    elif not look.available:
        reason = NOT_SET_UP
    elif not _on_this_pc(url):
        reason = NOT_THIS_PC.format(url=url)
    elif process is not None and process.port != address.port:
        reason = OTHER_PORT.format(port=process.port, pid=process.pid, url=url)
    elif process is None and seen.url == url and seen.status == "connected":
        reason = OTHER_COMFY.format(url=url)
    return LocalRuntimeView(
        available=look.available, controls=reason is None, running=process is not None,
        pid=process.pid if process is not None else None, reason=reason,
    )


def _memory_view(url: str, seen: Snapshot) -> dict[str, Any]:
    """LocalComfyView's GPU fields for the address `url`: this PC's reading when the address is this PC's, with what
    the runtime's process holds of it; otherwise, or without that reading, the connected ComfyUI's device (total −
    free); none when neither is known."""
    card, process = seen.runtime.gpu, seen.runtime.process
    if card is not None and _on_this_pc(url):
        held = card.by_pid.get(process.pid) if process is not None else None
        return {
            "gpu": card.name, "vram_gib": _gib(card.vram_total), "vram_used_gib": _gib(card.vram_used),
            "comfy_vram_gib": None if held is None else _gib(held), "vram_source": "nvidia-smi",
        }
    device = seen.device
    if device is None:
        return {}
    return {
        "gpu": device.name, "vram_gib": _gib(device.vram_total), "vram_used_gib": _gib(device.vram_total - device.vram_free),
        "vram_source": "comfyui",
    }


@dataclass(frozen=True)
class _Bundle:
    """A catalog model that 生成 can offer: its bundled workflow and what that workflow loads."""

    entry: ModelEntry
    workflow_name: str
    workflow: dict[str, Any]
    entry_ref: EntryRef
    refs: list[WeightRef]
    targets: list[str]  # every file path the catalog declares for the model (folder/name)

    def folder_of(self, file_name: str) -> str:
        """The models folder of a file the workflow names: first segment of the catalog target with that name."""
        for target in self.targets:
            if PurePosixPath(target).name == file_name:
                return target.split("/", 1)[0]
        return ""


@dataclass(frozen=True)
class LocalModel:
    """One model as the local ComfyUI offers it now."""

    bundle: _Bundle
    reason: str | None  # why it is not offered; None = it is
    rows: list[LocalWeightView] = field(default_factory=list)
    workflow: dict[str, Any] | None = None  # what to run (reason None): chosen files, optional roles without a file dropped
    unavailable: Mapping[str, str] = field(default_factory=dict)  # role -> what is missing, for the optional roles without a file

    def view(self) -> LocalModelView:
        entry = self.bundle.entry
        return LocalModelView(
            entry_id=entry.id,
            name=entry.name,
            kind=entry.kind,
            served_name=entry.served_name,
            generate=ActionView(allowed=self.reason is None, reason=self.reason),
            weights=self.rows,
        )


@dataclass(frozen=True)
class LocalTarget:
    """What a request for a local model acts on."""

    upstream: TcpUpstream | None  # None while the ComfyUI is not reachable
    reason: str | None  # why the model is not offered; None = it is
    workflow_name: str
    workflow: dict[str, Any] | None
    entry: EntryRef
    unavailable: Mapping[str, str]


def _requires_of(schema_params: Sequence[Any]) -> dict[str, list[str]]:
    """role -> the params whose requirements name it."""
    gates: dict[str, list[str]] = {}
    for param in schema_params:
        for req in param.requires:
            for role in req.roles:
                if param.name not in gates.setdefault(role, []):
                    gates[role].append(param.name)
    return gates


class LocalComfy:
    def __init__(
        self,
        *,
        store: JsonStore,
        catalog_store: CatalogStore,
        project_root: Path,
        runtime: LocalRuntime,
        queue_fn: Callable[..., tuple[int, int]] = comfy_api.queue_counts,
        stats_fn: Callable[..., DeviceInfo] = comfy_api.system_stats,
        info_fn: Callable[..., dict[str, Any]] = comfy_api.object_info,
        free_fn: Callable[..., None] = comfy_api.free_memory,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self._store = store
        self._catalog_store = catalog_store
        self._root = project_root
        self._runtime = runtime
        self._queue = queue_fn
        self._stats = stats_fn
        self._info = info_fn
        self._free = free_fn
        self._clock = clock_fn
        self._config = LocalConfig()  # in force; replaced whole, read without a lock
        self._snapshot = NO_LOOK  # the same
        self._lock = threading.Lock()  # settings: written under it
        self._probe_lock = threading.Lock()  # one look at the ComfyUI at a time
        self._control_lock = threading.Lock()  # one start or stop of the runtime at a time
        self._detail_at: float | None = None  # when `_detail_config`'s node definitions were read
        self._detail_config: LocalConfig | None = None
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- settings

    def load(self) -> None:
        """Read the stored settings (manager start); until then the connection is off."""
        try:
            config = _config_from_doc(self._store.read())
        except ValueError as exc:
            raise LocalConfigError(f"{self._store.path} 无法使用：{exc}") from exc
        look = self._look_at_runtime()
        with self._lock:
            self._config = config
            self._snapshot = replace(NO_LOOK, runtime=look)

    def save(self, req: LocalComfyRequest) -> LocalComfyView:
        """Store the settings and look at the ComfyUI again before answering. When the save switches the connection
        off or on, the project's runtime follows it where the page may start and stop it (`_follow_switch`); the
        settings stay saved when that fails, and the answer's reason says what failed."""
        upstream = parse_url(req.url)
        bundles = {b.entry.id: b for b in self._bundles()}
        with self._lock:
            was_enabled = self._config.enabled
            files = {m: dict(roles) for m, roles in self._config.weights.items()}
            for model_id, chosen in req.weights.items():
                bundle = bundles.get(model_id)
                if bundle is None:
                    raise ApiError(ErrorCode.invalid_request, f"本机没有可用于生成的模型 {model_id}")
                known = {ref.role for ref in bundle.refs}
                kept = files.setdefault(model_id, {})
                for role, file in chosen.items():
                    if role not in known:
                        raise ApiError(ErrorCode.invalid_request, f"模型 {model_id} 没有权重角色 {role}（有：{', '.join(sorted(known))}）")
                    if file is None:
                        kept.pop(role, None)
                    elif file.strip():
                        kept[role] = file
                    else:
                        raise ApiError(ErrorCode.invalid_request, f"权重 {model_id}/{role} 的文件名不能为空")
            config = LocalConfig(enabled=req.enabled, url=upstream.url, weights={m: r for m, r in files.items() if r})
            try:
                self._store.write(config.to_doc())
            except OSError as exc:
                raise ApiError(ErrorCode.internal, f"本机设置未能保存：{exc}") from exc
            self._config = config
            self._snapshot = replace(NO_LOOK, runtime=self._snapshot.runtime)
        if config.enabled == was_enabled:
            self.probe()
            return self.view()
        failed = self._follow_switch(config.enabled)
        view = self.view()
        return view if failed is None else view.model_copy(update={"reason": failed})

    def test(self, url: str) -> LocalComfyTestView:
        """Whether a ComfyUI answers at `url`, and on what device; nothing is stored."""
        upstream = parse_url(url)
        try:
            self._queue(upstream, timeout=PROBE_TIMEOUT_S)
            device = self._stats(upstream, timeout=PROBE_TIMEOUT_S)
        except ComfyApiError as exc:
            return LocalComfyTestView(ok=False, reason=_unreachable(upstream, exc))
        return LocalComfyTestView(ok=True, gpu=device.name, vram_gib=_gib(device.vram_total))

    # ---------------------------------------------------------------- the look at the ComfyUI

    def start(self) -> None:
        """Start the background loop (manager start); it looks only while the connection is on."""
        with self._lock:
            if self._thread is not None:
                return
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="colab-local-comfy", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            thread, self._thread = self._thread, None
        self._stop.set()
        self._wake.set()
        if thread is not None:
            thread.join(timeout=PROBE_TIMEOUT_S)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.probe()
            except Exception:  # noqa: BLE001 - a failed look must not end the loop
                print(f"[local-comfy] probe failed:\n{traceback.format_exc()}", file=sys.stderr)
            self._wake.wait(QUEUE_INTERVAL_S)
            self._wake.clear()

    def probe(self) -> None:
        """One look: the project's runtime and this PC's GPU; and, while on, does the address answer, with its device,
        and, when that is due, what nodes it has. Replaces the snapshot."""
        with self._probe_lock:
            look = self._look_at_runtime()
            config = self._config
            if not config.enabled:
                self._snapshot = replace(NO_LOOK, runtime=look)
                return
            upstream = TcpUpstream.from_url(config.url)
            previous = self._snapshot
            try:
                running, pending = self._queue(upstream, timeout=PROBE_TIMEOUT_S)
                device = self._stats(upstream, timeout=PROBE_TIMEOUT_S)  # each look: its memory changes as it runs
                now = self._clock()
                detail_due = (
                    previous.status != "connected"
                    or self._detail_config is not config
                    or self._detail_at is None
                    or now - self._detail_at >= DETAIL_INTERVAL_S
                )
                if detail_due:
                    infos = self._read_infos(upstream)
                    self._detail_at, self._detail_config = now, config
                else:
                    infos = previous.infos
            except ComfyApiError as exc:
                self._snapshot = Snapshot("unreachable", url=config.url, reason=_unreachable(upstream, exc), runtime=look)
                return
            self._snapshot = Snapshot(
                "connected", url=config.url, running=running, pending=pending, device=device, infos=infos, runtime=look
            )

    def _look_at_runtime(self) -> RuntimeLook:
        gpu = self._runtime.gpu()
        if not self._runtime.available():
            return RuntimeLook(available=False, gpu=gpu)
        try:
            return RuntimeLook(available=True, process=self._runtime.find(), gpu=gpu)
        except RuntimeError as exc:
            return RuntimeLook(available=True, error=f"无法读取本机进程列表：{exc}", gpu=gpu)

    # ---------------------------------------------------------------- the project's runtime

    def start_runtime(self) -> LocalComfyView:
        """Start the project's runtime on the address's port; the look then follows it from connecting to connected."""
        with self._control_lock:
            self.probe()
            _config, _seen, runtime = self._now()
            if not runtime.controls:
                raise ApiError(ErrorCode.not_offered, runtime.reason or NOT_SET_UP)
            if runtime.running:
                raise ApiError(ErrorCode.not_offered, f"本机 ComfyUI 已在运行（pid {runtime.pid}）")
            self._spawn()
        return self.view()

    def stop_runtime(self) -> LocalComfyView:
        """End the project's runtime (its queued and running jobs end with it); the look then says it is stopped."""
        with self._control_lock:
            self.probe()
            _config, _seen, runtime = self._now()
            if not runtime.controls:
                raise ApiError(ErrorCode.not_offered, runtime.reason or NOT_SET_UP)
            if not runtime.running:
                raise ApiError(ErrorCode.not_offered, "本机 ComfyUI 没有在运行")
            self._end()
        return self.view()

    def _follow_switch(self, enabled: bool) -> str | None:
        """After a save switched the connection: stop the project's runtime (off) or start it (on) where the page may
        and it is not so already; anything else is left as it is. What failed, or None."""
        with self._control_lock:
            self.probe()
            _config, _seen, runtime = self._now()
            if not runtime.controls or runtime.running == enabled:
                return None
            try:
                if enabled:
                    self._spawn()
                else:
                    self._end()
            except ApiError as exc:
                return exc.message
        return None

    def _spawn(self) -> None:
        """Start the runtime on the address's port and look again (the control lock held; it may and does not run)."""
        port = TcpUpstream.from_url(self._config.url).port
        if self._runtime.port_in_use(port):
            raise ApiError(ErrorCode.not_offered, f"127.0.0.1:{port} 已被另一个程序占用：本机 ComfyUI 不能在这个端口启动")
        try:
            self._runtime.spawn(port)
        except RuntimeError as exc:
            raise ApiError(ErrorCode.internal, f"本机 ComfyUI 没有启动：{exc}") from exc
        self.probe()

    def _end(self) -> None:
        """End the runtime and look again (the control lock held; it may and does run)."""
        try:
            ended = self._runtime.end()
        except RuntimeError as exc:
            raise ApiError(ErrorCode.internal, f"没能关闭本机 ComfyUI：{exc}") from exc
        if ended.remaining:
            pids = "、".join(str(pid) for pid in ended.remaining)
            raise ApiError(ErrorCode.internal, f"本机 ComfyUI（pid {pids}）在 SIGTERM 与 SIGKILL 之后仍在运行")
        self.probe()

    def free(self) -> None:
        """Ask the ComfyUI at the address to unload its models and free their memory, without stopping it."""
        config, seen, _runtime = self._now()
        if seen.status != "connected":
            raise ApiError(ErrorCode.not_offered, seen.reason or (CONNECTING if config.enabled else NOT_ENABLED))
        try:
            self._free(TcpUpstream.from_url(config.url), timeout=PROBE_TIMEOUT_S)
        except ComfyApiError as exc:
            raise ApiError(ErrorCode.upstream, f"释放本机 ComfyUI 的显存失败：{exc.message}") from exc

    def _read_infos(self, upstream: TcpUpstream) -> dict[str, dict[str, Any] | None]:
        classes = sorted(
            {c for b in self._bundles() for c in [b.entry_ref.class_type, *(r.class_type for r in b.refs)]}
        )
        infos: dict[str, dict[str, Any] | None] = {}
        for class_type in classes:
            try:
                infos[class_type] = self._info(upstream, class_type, timeout=PROBE_TIMEOUT_S)
            except NodeMissing:
                infos[class_type] = None
        return infos

    # ---------------------------------------------------------------- what it offers

    def _bundles(self) -> list[_Bundle]:
        catalog = self._catalog_store.last_good
        if catalog is None:
            return []
        bundles = []
        for model_id in catalog.model_order:
            entry = catalog.models[model_id]
            if entry.kind not in GENERATE_KINDS:
                continue
            for wf in entry.engine_args.get("workflows") or []:
                found = load_entry_workflow(self._root, str(wf.get("source") or ""))
                if found is None:
                    continue
                _raw, workflow, entry_ref = found
                try:
                    refs = weights(workflow)
                except WorkflowFormatError:
                    continue  # marks that cannot be read: not a workflow to offer
                targets = [f["target"] for f in entry.engine_args.get("files") or []]
                targets += [c["target"] for c in entry.engine_args.get("convert") or []]
                bundles.append(_Bundle(entry, str(wf.get("name")), workflow, entry_ref, refs, targets))
                break  # a model declares at most one entry workflow
        return bundles

    def _resolve(self, bundle: _Bundle, config: LocalConfig, snapshot: Snapshot) -> LocalModel:
        if snapshot.status != "connected":
            return LocalModel(bundle, reason=snapshot.reason or CONNECTING)
        info = snapshot.infos.get(bundle.entry_ref.class_type)
        if info is None:
            return LocalModel(
                bundle,
                reason=f"本机 ComfyUI 没有入口节点 {bundle.entry_ref.class_type}：先运行 python3 scripts/local_comfy.py setup",
            )
        try:
            gates = _requires_of(
                build_schema(bundle.workflow_name, bundle.workflow, info, max_upload_bytes=None).params
            )
        except WorkflowSchemaError as exc:
            return LocalModel(bundle, reason=f"本机 ComfyUI 上的入口节点定义无法使用：{exc}")

        chosen = config.weights.get(bundle.entry.id, {})
        rows = []
        for ref in bundle.refs:
            options = comfy_api.combo_options(snapshot.infos.get(ref.class_type) or {}, ref.input) or []
            selected = chosen.get(ref.role)
            current = selected if selected in options else ref.expected if ref.expected in options else None
            rows.append(
                LocalWeightView(
                    role=ref.role,
                    label=ref.label,
                    optional=ref.role in gates,
                    gates=gates.get(ref.role, []),
                    folder=bundle.folder_of(ref.expected),
                    expected=ref.expected,
                    selected=selected,
                    current=current,
                    options=options,
                )
            )
        missing = [r for r in rows if not r.optional and r.current is None]
        if missing:
            return LocalModel(bundle, rows=rows, reason=missing_weights_reason([f"{r.label}需要 {r.expected}" for r in missing]))
        device = snapshot.device
        if device is not None and bundle.entry.vram_gib > device.vram_total / _GIB:
            return LocalModel(
                bundle,
                rows=rows,
                reason=f"需要约 {bundle.entry.vram_gib:g} GB 显存，本机 {device.name} 只有 {_gib(device.vram_total):g} GB",
            )
        absent = {r.role: f"{r.label}需要 {r.expected}" for r in rows if r.current is None}
        try:
            workflow = with_weights(bundle.workflow, {r.role: r.current for r in rows if r.current is not None})
            workflow = prune_roles(workflow, set(absent)) if absent else workflow
        except WorkflowFormatError as exc:
            return LocalModel(bundle, rows=rows, reason=f"本机缺少权重，无法组装这个模型的工作流：{exc}")
        return LocalModel(bundle, reason=None, rows=rows, workflow=workflow, unavailable=absent)

    def _now(self) -> tuple[LocalConfig, Snapshot, LocalRuntimeView]:
        """The settings in force, what the ComfyUI at their address answered, and the project's runtime for it:
        "disabled" while they are off, "connecting" until a look was made at their address (a look at an earlier one
        does not count); with an address the page starts and stops, no answer is "connecting" while the runtime's
        process runs and "stopped" while it does not."""
        config, seen = self._config, self._snapshot
        runtime = _runtime_view(config.url, seen)
        if not config.enabled:
            return config, replace(NO_LOOK, runtime=seen.runtime), runtime
        if seen.url != config.url:
            return config, Snapshot("connecting", url=config.url, runtime=seen.runtime), runtime
        if seen.status == "unreachable" and runtime.controls:
            if runtime.running:
                return config, replace(seen, status="connecting", reason=STARTING.format(pid=runtime.pid)), runtime
            return config, replace(seen, status="stopped", reason=STOPPED), runtime
        return config, seen, runtime

    def view(self) -> LocalComfyView:
        """The connection as the state shows it; models only while the connection is on."""
        config, snapshot, runtime = self._now()
        models = [self._resolve(b, config, snapshot).view() for b in self._bundles()] if config.enabled else []
        return LocalComfyView(
            enabled=config.enabled,
            url=config.url,
            status=snapshot.status,
            reason=snapshot.reason,
            running=snapshot.running,
            pending=snapshot.pending,
            models=models,
            runtime=runtime,
            **_memory_view(config.url, snapshot),
        )

    def target(self, entry_id: str) -> LocalTarget:
        """The local model `entry_id` and where it runs; `not_offered` while the connection is off, `not_found`
        for a model the local ComfyUI could never offer."""
        config, snapshot, _runtime = self._now()
        if not config.enabled:
            raise ApiError(ErrorCode.not_offered, NOT_ENABLED)
        bundle = next((b for b in self._bundles() if b.entry.id == entry_id), None)
        if bundle is None:
            raise ApiError(ErrorCode.not_found, f"本机没有可用于生成的模型 {entry_id}")
        model = self._resolve(bundle, config, snapshot)
        return LocalTarget(
            upstream=TcpUpstream.from_url(config.url) if snapshot.status == "connected" else None,
            reason=model.reason,
            workflow_name=bundle.workflow_name,
            workflow=model.workflow,
            entry=bundle.entry_ref,
            unavailable=model.unavailable,
        )


def _unreachable(upstream: TcpUpstream, exc: ComfyApiError) -> str:
    return f"无法连接 {upstream.url}：{exc.message}"
