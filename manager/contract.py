"""Authoritative frontend/backend API contract (models, enums, error codes, route prefixes)."""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, model_validator

IdleMinutes = Literal[0, 15, 30, 60]
ALLOWED_IDLE_MINUTES: tuple[int, ...] = (0, 15, 30, 60)


class ModelKind(StrEnum):
    llm = "llm"
    image = "image"
    video = "video"


class EngineName(StrEnum):
    vllm = "vllm"
    comfyui = "comfyui"


class AuthStatus(StrEnum):
    unknown = "unknown"
    ok = "ok"
    reauth_required = "reauth_required"


class ThresholdAction(StrEnum):
    remind = "remind"
    release = "release"


class MachinePhase(StrEnum):
    allocating = "allocating"
    alloc_failed = "alloc_failed"
    deploying = "deploying"
    running = "running"
    failed = "failed"
    releasing = "releasing"
    release_failed = "release_failed"
    ended = "ended"


TERMINAL_PHASES: frozenset[MachinePhase] = frozenset(
    {MachinePhase.alloc_failed, MachinePhase.ended}
)


class MachineAlert(StrEnum):
    forward_reconnecting = "forward_reconnecting"
    task_lost = "task_lost"
    vm_unreachable = "vm_unreachable"
    status_unknown = "status_unknown"
    switch_aborted = "switch_aborted"  # a model switch did not happen: the old models still run (message says why)


class InstanceState(StrEnum):
    pending = "pending"
    downloading = "downloading"
    starting = "starting"
    ready = "ready"
    failed = "failed"
    stopped = "stopped"
    unknown = "unknown"


class StepState(StrEnum):
    done = "done"
    current = "current"
    pending = "pending"
    failed = "failed"


class RouteState(StrEnum):
    available = "available"
    available_unknown = "available_unknown"
    allocating = "allocating"
    deploying = "deploying"
    reconnecting = "reconnecting"
    failed = "failed"
    releasing = "releasing"
    release_failed = "release_failed"
    not_running = "not_running"


FORWARDABLE_ROUTE_STATES: frozenset[RouteState] = frozenset(
    {RouteState.available, RouteState.available_unknown}
)


class PresetStatus(StrEnum):
    undeployed = "undeployed"
    allocating = "allocating"
    deploying = "deploying"
    running = "running"
    partial = "partial"
    releasing = "releasing"
    attention = "attention"


class TodoKind(StrEnum):
    low_balance = "low_balance"
    reauth_required = "reauth_required"
    release_failed = "release_failed"
    catalog_error = "catalog_error"
    unmanaged = "unmanaged"
    task_lost = "task_lost"
    deploy_failed = "deploy_failed"
    alloc_failed = "alloc_failed"
    switch_failed = "switch_failed"


class LogSource(StrEnum):
    local = "local"
    agent = "agent"
    engine = "engine"
    gateway = "gateway"


class FitReasonCode(StrEnum):
    catalog_error = "catalog_error"
    unknown_model = "unknown_model"
    unknown_account = "unknown_account"
    vram_over = "vram_over"
    disk_over = "disk_over"
    gpu_unknown = "gpu_unknown"
    gpu_ineligible = "gpu_ineligible"
    auth_required = "auth_required"
    balance_unknown = "balance_unknown"
    balance_low = "balance_low"
    account_facts_unknown = "account_facts_unknown"
    account_limit = "account_limit"  # the account's own cap (AccountView.max_machines) is reached
    model_duplicated = "model_duplicated"  # one machine lists the same model twice
    high_mem_unavailable = "high_mem_unavailable"  # high memory asked of a GPU the catalog does not offer it for


class ErrorCode(StrEnum):
    invalid_request = "invalid_request"
    invalid_code = "invalid_code"
    forbidden_origin = "forbidden_origin"
    not_found = "not_found"
    preset_busy = "preset_busy"
    deploy_refused = "deploy_refused"
    owns_machines = "owns_machines"
    not_running = "not_running"
    not_unmanaged = "not_unmanaged"
    reauth_email_mismatch = "reauth_email_mismatch"
    reauth_required = "reauth_required"
    auth_flow_expired = "auth_flow_expired"
    unsupported_media_type = "unsupported_media_type"
    internal = "internal"
    upstream = "upstream"
    upstream_timeout = "upstream_timeout"  # the instance did not answer within the manager's bound
    vm_unreachable = "vm_unreachable"
    catalog_changed = "catalog_changed"
    catalog_unavailable = "catalog_unavailable"
    model_in_use = "model_in_use"
    catalog_invalid = "catalog_invalid"
    not_offered = "not_offered"
    upstream_rejected = "upstream_rejected"
    inspection_required = "inspection_required"  # a take-over needs a fresh inspection of the machine


ERROR_STATUS: dict[ErrorCode, int] = {
    ErrorCode.invalid_request: 400,
    ErrorCode.invalid_code: 400,
    ErrorCode.forbidden_origin: 403,
    ErrorCode.not_found: 404,
    ErrorCode.preset_busy: 409,
    ErrorCode.deploy_refused: 409,
    ErrorCode.owns_machines: 409,
    ErrorCode.not_running: 409,
    ErrorCode.not_unmanaged: 409,
    ErrorCode.reauth_email_mismatch: 409,
    ErrorCode.reauth_required: 409,
    ErrorCode.auth_flow_expired: 410,
    ErrorCode.unsupported_media_type: 415,
    ErrorCode.internal: 500,
    ErrorCode.upstream: 502,
    ErrorCode.upstream_timeout: 504,
    ErrorCode.vm_unreachable: 503,
    ErrorCode.catalog_changed: 409,
    ErrorCode.catalog_unavailable: 409,
    ErrorCode.model_in_use: 409,
    ErrorCode.catalog_invalid: 422,
    ErrorCode.not_offered: 409,
    ErrorCode.upstream_rejected: 422,
    ErrorCode.inspection_required: 409,
}

ROUTE_PREFIX: dict[ModelKind, str] = {
    ModelKind.llm: "/v1",
    ModelKind.image: "/image",
    ModelKind.video: "/video",
}

# The kinds of model 生成 offers: the ComfyUI ones, on a cloud instance and on the local ComfyUI.
GENERATE_KINDS: frozenset[ModelKind] = frozenset({ModelKind.image, ModelKind.video})


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ApiError(Exception):
    """Typed management-API error carrying an ErrorCode and optional structured details."""

    def __init__(self, code: ErrorCode, message: str, details: Any = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    @property
    def status(self) -> int:
        return ERROR_STATUS[self.code]

    def to_response(self) -> ErrorResponse:
        return ErrorResponse(
            error=ErrorDetail(code=self.code, message=self.message, details=self.details)
        )


class ErrorDetail(ContractModel):
    code: ErrorCode
    message: str
    details: Any | None = None


class ErrorResponse(ContractModel):
    error: ErrorDetail


class PingView(ContractModel):
    ok: Literal[True] = True
    pid: int
    lan_url: str | None  # == StateView.page_access.lan_url; the start script's only source for its LAN line


class LogLineView(ContractModel):
    seq: int
    time: str
    src: LogSource
    tag: str
    text: str


class LogView(ContractModel):
    lines: list[LogLineView] = Field(default_factory=list)
    next: int
    truncated: bool = False


class OAuthStartRequest(ContractModel):
    reauth_email: str | None = None


class OAuthStartResponse(ContractModel):
    flow_id: str
    url: str


class AccountAddRequest(ContractModel):
    flow_id: str = Field(min_length=1)
    code: str = Field(min_length=1)


class AccountAddResponse(ContractModel):
    email: str


class AccountThresholdRequest(ContractModel):
    threshold: float = Field(ge=0.0)
    action: ThresholdAction


class AccountMaxMachinesRequest(ContractModel):
    """同时运行台数上限 of an account: null = 不限 (Colab itself decides)."""

    max_machines: StrictInt | None = Field(ge=1)


class PresetMachineDraft(ContractModel):
    account: str = Field(min_length=1)
    gpu: str = Field(min_length=1)
    models: list[str] = Field(min_length=1)
    high_mem: bool = False  # ask for the GPU's high-memory shape (`colab new --high-mem`; GpuView.high_mem_offered)


class PresetDraft(ContractModel):
    name: str = Field(min_length=1, max_length=40)
    idle_minutes: IdleMinutes
    machines: list[PresetMachineDraft] = Field(min_length=1)


class PresetCheckRequest(PresetDraft):
    source_preset_id: str | None = None
    update_preset: bool = False

    def to_draft(self) -> PresetDraft:
        return PresetDraft(
            name=self.name,
            idle_minutes=self.idle_minutes,
            machines=list(self.machines),
        )


class PresetCreateResponse(ContractModel):
    id: str


class DeployRequest(ContractModel):
    draft: PresetDraft
    source_preset_id: str | None = None
    update_preset: bool = False


class DeployResponse(ContractModel):
    machine_ids: list[str]
    preset_id: str | None = None


class ClearEndedResponse(ContractModel):
    cleared: int = Field(ge=0)


class IdleUpdateRequest(ContractModel):
    idle_minutes: IdleMinutes


class MachineSwitchRequest(ContractModel):
    """Replace the models of a running machine on the same VM (更换模型); its check uses the same body."""

    name: str = Field(min_length=1, max_length=40)  # the machine's name afterwards (as PresetDraft.name)
    idle_minutes: IdleMinutes  # in force once the new models are ready; nothing releases the machine before
    models: list[str] = Field(min_length=1)


class UnmanagedRef(ContractModel):
    """One machine of the unmanaged list: its release and its inspection."""

    account: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)


class TakeoverRequest(ContractModel):
    """Take over an inspected unmanaged machine and deploy `models` on it (its check uses the same body)."""

    account: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    name: str = Field(min_length=1, max_length=40)  # as PresetDraft.name
    idle_minutes: IdleMinutes
    models: list[str] = Field(min_length=1)


class UnmanagedReleaseResponse(ContractModel):
    released: Literal[True] = True


class GatewayKeyView(ContractModel):
    key: str


class GatewayTestRequest(ContractModel):
    served_name: str = Field(min_length=1)


class LlmTestResult(ContractModel):
    kind: Literal["llm"] = "llm"
    reply: str
    ttft_s: float
    tok_per_s: float


class ImageTestResult(ContractModel):
    kind: Literal["image"] = "image"
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    elapsed_s: float = Field(ge=0.0)


class VideoTestResult(ContractModel):
    kind: Literal["video"] = "video"
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    bytes_size: int = Field(gt=0)
    elapsed_s: float = Field(ge=0.0)


TestResult = Annotated[
    LlmTestResult | ImageTestResult | VideoTestResult, Field(discriminator="kind")
]


class FitReason(ContractModel):
    code: FitReasonCode
    message: str


class VramFitView(ContractModel):
    need: float
    have: float | None = None


class DiskFitView(ContractModel):
    need: float
    have: float | None = None
    estimated: bool = False


class MachineFitView(ContractModel):
    ok: bool
    vram: VramFitView
    disk: DiskFitView
    reasons: list[FitReason] = Field(default_factory=list)
    # A machine being started: the name each of its models will be served under (catalog entry id -> name), the
    # catalog's served name or, when another machine serves that, a numbered one (manager/served_names.py); empty
    # for a machine not being started.
    served_names: dict[str, str] = Field(default_factory=dict)


class FitView(ContractModel):
    ok: bool
    reasons: list[FitReason] = Field(default_factory=list)
    machines: list[MachineFitView] = Field(default_factory=list)


class CatalogReasonView(ContractModel):
    """One problem found in the catalog or in a draft; a weight row's problem carries its file_index."""

    message: str
    entry: str | None = None
    line: int | None = None
    file_index: int | None = None
    retryable: bool = False


class CatalogErrorView(ContractModel):
    reasons: list[CatalogReasonView]


class ActionView(ContractModel):
    allowed: bool
    reason: str | None = None


class PresetRefView(ContractModel):
    id: str
    name: str


class CatalogUsageView(ContractModel):
    """Who uses a model: machines that have not ended (labels as the gateway tab shows them), presets."""

    machines: list[str] = Field(default_factory=list)
    presets: list[PresetRefView] = Field(default_factory=list)


class GpuView(ContractModel):
    id: str
    vram_gib: float
    disk_gib: float
    disk_estimated: bool = False
    high_mem_offered: bool = False  # a machine of it may ask for its high-memory shape (PresetMachineDraft.high_mem)


class CatalogModelView(ContractModel):
    id: str
    name: str
    kind: ModelKind
    engine: EngineName
    served_name: str
    route_prefix: str
    vram_gib: float
    disk_gib: float
    note: str | None = None
    usage: CatalogUsageView
    edit: ActionView
    delete: ActionView


class CatalogView(ContractModel):
    path: str
    fingerprint: str | None = None
    error: CatalogErrorView | None = None
    gpus: list[GpuView] = Field(default_factory=list)
    models: list[CatalogModelView] = Field(default_factory=list)


# ---------------------------------------------------------------- catalog editing (mapping §4.0, §4.2)


class RuntimeView(ContractModel):
    name: str
    repo: str
    ref: str
    python: str
    torch_index: str
    torch_packages: list[str]
    extra_packages: list[str]
    used_by: list[str]


class WorkflowOptionView(ContractModel):
    name: str
    entry_class: str | None = None


class CatalogOptionsView(ContractModel):
    runtimes: list[RuntimeView]
    custom_nodes: list[str]
    workflows: list[WorkflowOptionView]
    target_folders: list[str]


class FileResolutionView(ContractModel):
    """A weight row that is resolved; a row absent from `files` has no resolution (see reasons)."""

    index: int
    revision: str
    bytes: int
    sha256: str
    target: str


class RevisionView(ContractModel):
    revision: str


class ConversionView(ContractModel):
    source: str
    target: str
    bytes: int
    sha256: str
    remove_source: bool


# Drafts: every field may be missing or null; an empty required field is a reason at check/save.
class CatalogFileDraft(ContractModel):
    role: str | None = None
    repo: str | None = None
    path: str | None = None
    folder: str | None = None
    revision: str | None = None


class VllmDraft(ContractModel):
    repo: str | None = None
    revision: str | None = None
    max_model_len: int | None = None
    env: dict[str, str] | None = None
    extra_args: list[str] | None = None


class ComfySmokeDraft(ContractModel):
    timeout_s: int | float | None = None
    graph: dict[str, Any] | None = None


class ComfyDraft(ContractModel):
    runtime: str | None = None
    max_run_minutes: int | float | None = None
    max_upload_mb: int | None = None
    files: list[CatalogFileDraft] | None = None
    custom_nodes: list[str] | None = None
    workflows: list[str] | None = None
    smoke: ComfySmokeDraft | None = None


class CatalogEntryDraft(ContractModel):
    id: str | None = None
    name: str | None = None
    kind: str | None = None
    engine: str | None = None
    served_name: str | None = None
    vram_gib: int | float | None = None
    disk_gib: int | float | None = None
    note: str | None = None
    deploy_deadline_minutes: int | float | None = None
    vllm: VllmDraft | None = None
    comfyui: ComfyDraft | None = None


class CatalogCheckRequest(ContractModel):
    draft: dict[str, Any]
    editing_id: str | None = None


class CatalogSaveRequest(ContractModel):
    draft: dict[str, Any]
    fingerprint: str


class CatalogDeleteRequest(ContractModel):
    fingerprint: str


class CatalogCheckView(ContractModel):
    ok: bool
    reasons: list[CatalogReasonView]
    files: list[FileResolutionView]
    vllm_revision: RevisionView | None = None
    total_bytes: int
    fingerprint: str | None = None


class CatalogModelDetailView(ContractModel):
    id: str
    draft: CatalogEntryDraft
    files: list[FileResolutionView]
    convert: list[ConversionView]
    locked_file_indexes: list[int]


class AccountGpuView(ContractModel):
    id: str
    eligible: bool
    vram_gib: float | None = None


class AccountView(ContractModel):
    email_masked: str
    email: str
    auth: AuthStatus
    balance: float | None = None
    rate_hourly: float | None = None
    hours_left: float | None = None
    threshold: float = 0.0
    action: ThresholdAction = ThresholdAction.remind
    below_threshold: bool = False
    max_machines: int | None = None  # 同时运行台数上限; null = 不限
    gpus: list[AccountGpuView] = Field(default_factory=list)
    machines_count: int = 0
    deletable: bool = True
    delete_reason: str | None = None


class PresetMachineView(ContractModel):
    index: int
    account: str
    gpu: str
    models: list[str]
    high_mem: bool = False
    machine_id: str | None = None


class PresetDeployActionView(ContractModel):
    allowed: bool
    reason: str | None = None
    starts: list[int] = Field(default_factory=list)


class PresetView(ContractModel):
    id: str
    name: str
    idle_minutes: IdleMinutes
    status: PresetStatus
    machines: list[PresetMachineView]
    fit: FitView
    deploy: PresetDeployActionView
    edit: ActionView


class MachineAlertView(ContractModel):
    kind: MachineAlert
    message: str


class AllocationWaitReason(StrEnum):
    """Why the allocation is waiting for its next attempt (manager/allocation.py run_allocation)."""

    no_capacity = "no_capacity"  # the last attempt was answered 503: no machine of that kind free
    network = "network"  # the last attempt failed underneath HTTP (reset, refused, DNS, TLS, timeout)
    server_error = "server_error"  # the last attempt was answered 502 or 504: the server's "try again later"


class AllocatingView(ContractModel):
    attempt: int
    next_retry_at: float | None = None  # Unix timestamp (seconds); set while waiting for the next attempt
    deadline_at: float  # Unix timestamp (seconds)
    wait_reason: AllocationWaitReason | None = None  # set exactly while waiting (next_retry_at set)

    @model_validator(mode="after")
    def _reason_while_waiting(self) -> AllocatingView:
        if (self.next_retry_at is None) != (self.wait_reason is None):
            raise ValueError("wait_reason is set exactly while next_retry_at is (waiting for the next attempt)")
        return self


class StepView(ContractModel):
    key: str
    label: str
    state: StepState
    progress: str | None = None


class ComfyUiView(ContractModel):
    """The native ComfyUI interface of one instance: `port` whenever its listener is open, `allowed`
    only while it forwards, `reason` (non-empty) whenever it is not allowed."""

    port: int | None = None
    allowed: bool
    reason: str | None = None


class InstanceView(ContractModel):
    entry_id: str
    name: str
    kind: ModelKind
    served_name: str
    state: InstanceState
    progress: str | None = None
    error: str | None = None
    compute_backend: str | None = None
    images_done: int | None = None
    running: int | None = None
    pending: int | None = None
    # generate and comfy_ui are null exactly for instances that are not ComfyUI instances (llm)
    generate: ActionView | None = None
    comfy_ui: ComfyUiView | None = None


class ResourcesView(ContractModel):
    vram_used_gib: float
    vram_total_gib: float
    ram_used_gib: float
    ram_total_gib: float
    disk_used_gib: float
    disk_total_gib: float
    cpu_percent: float | None = Field(default=None, ge=0.0, le=100.0, allow_inf_nan=False)
    cpu_cores: int | None = Field(default=None, ge=1)
    at: float  # Unix timestamp (seconds)


class IdleView(ContractModel):
    minutes: int
    idle_seconds: float | None = None
    release_at: float | None = None  # Unix timestamp (seconds)
    busy: bool = False


class SpendView(ContractModel):
    value: float
    includes_others: bool = False
    final: bool = False


class FailureKind(StrEnum):
    deploy = "deploy"
    switch = "switch"  # the failure belongs to a model switch (更换模型) of the machine


class FailureView(ContractModel):
    message: str
    deterministic: bool = False
    auto_release_at: float | None = None  # Unix timestamp (seconds)
    kind: FailureKind
    # phase failed and nothing will release the machine automatically: it is kept and bills until it is stopped
    # or its models are switched
    kept_billing: bool


class SwitchStep(StrEnum):
    stopping = "stopping"  # the old models are being ended on the machine (the VM is kept)
    deploying = "deploying"  # the new models are being deployed; MachineView.steps are the new deployment's


class SwitchView(ContractModel):
    """A machine whose models are being switched (MachineView.switching)."""

    from_models: list[str]  # model names before the switch
    to_models: list[str]  # model names after it
    step: SwitchStep
    started_at: float  # Unix timestamp (seconds)
    idle_minutes: IdleMinutes  # chosen in the dialog: in force once the new models are ready (0 until then)


class SwitchDefaultsView(ContractModel):
    """The last 更换模型 request of a machine whose switch failed: what a retry starts from."""

    name: str = Field(min_length=1, max_length=40)
    idle_minutes: IdleMinutes
    models: list[str] = Field(min_length=1)  # catalog entry ids, in the machine's plan order


class EndedView(ContractModel):
    reason: str


class TakeoverView(ContractModel):
    """A machine taken over from the Colab web page: its hardware as the inspection measured it."""

    gpu_name: str
    vram_gib: float  # measured total
    ram_gib: float
    disk_free_gib: float  # at the inspection
    inspected_at: float  # Unix timestamp (seconds)


class MachineView(ContractModel):
    id: str
    label: str  # as the gateway tab shows the machine
    preset_id: str | None = None
    preset_name: str
    index: int
    account: str
    gpu: str
    high_mem: bool = False  # requested in the GPU's high-memory shape
    session_name: str
    phase: MachinePhase
    alert: MachineAlertView | None = None
    allocating: AllocatingView | None = None
    steps: list[StepView] = Field(default_factory=list)
    instances: list[InstanceView] = Field(default_factory=list)
    resources: ResourcesView | None = None
    idle: IdleView | None = None
    started_at: float | None = None  # Unix timestamp (seconds)
    data_at: float | None = None  # Unix timestamp (seconds)
    ended_at: float | None = None  # Unix timestamp (seconds)
    spend: SpendView | None = None
    failure: FailureView | None = None
    release_error: str | None = None
    ended: EndedView | None = None
    takeover: TakeoverView | None = None  # set only for a machine taken over from the web page
    switch: ActionView  # 更换模型: offered, or why not (manager/switch.py)
    switching: SwitchView | None = None  # set exactly while a model switch is in progress (phase deploying)
    # set exactly while the machine is a failed switch (phase failed, failure.kind switch); null otherwise
    switch_defaults: SwitchDefaultsView | None = None


class BaseUrlsView(ContractModel):
    llm: str
    image: str
    video: str


class RouteView(ContractModel):
    prefix: str
    served_name: str
    kind: ModelKind
    machine_id: str | None = None
    machine_label: str | None = None
    state: RouteState
    detail: str | None = None


class GatewayView(ContractModel):
    lan_url: str | None = None
    local_url: str
    key_masked: str
    base_urls: BaseUrlsView
    routes: list[RouteView] = Field(default_factory=list)


class PageAccessView(ContractModel):
    """局域网访问管理页 as in force now (manager/page_access.py is its one producer)."""

    lan_enabled: bool
    # "http://<10.x | 172.16-31.x | 192.168.x IPv4>:<page port>"; null when off, while the page server does not
    # serve, when no LAN address is found, or when the address found is not one the admission rule serves.
    lan_url: str | None


class PageAccessRequest(ContractModel):
    lan_enabled: StrictBool


class UnmanagedView(ContractModel):
    account: str
    accelerator: str
    endpoint: str
    takeover: ActionView  # offered for take-over, or why not (decided from the account list alone)


class InspectionView(ContractModel):
    """What the inspection of an unmanaged machine measured, and whether it can be taken over."""

    account: str
    endpoint: str
    accelerator: str  # as the account list carries it
    gpu_name: str | None  # null when no NVIDIA GPU answered
    gpu_count: int = Field(ge=0)
    vram_total_gib: float | None  # of the first GPU; null when no GPU answered
    vram_used_gib: float | None
    ram_total_gib: float
    disk_total_gib: float
    disk_free_gib: float
    # an agent holds its lock (the kernel's lock table): its status file's deployment id; null when no agent
    # holds it, or its status file names none (the refusal says an agent runs either way)
    agent_deployment_id: str | None
    leftovers: list[str]  # non-empty among /content/colab-agent, /content/models, /content/comfy-*
    inspected_at: float  # Unix timestamp (seconds)
    expires_at: float  # inspected_at + 600
    refusal: str | None  # why it cannot be taken over; null = it can


class TodoView(ContractModel):
    kind: TodoKind
    message: str
    anchor: str


# ---------------------------------------------------------------- 本机 ComfyUI (the local connection of 生成)

# stopped: the project's local runtime is set up for the address and its ComfyUI is not running (closed on purpose,
# or never started); unreachable: what is at the address does not answer, and it is not that.
LocalComfyStatus = Literal["disabled", "connecting", "connected", "unreachable", "stopped"]
# Where LocalComfyView's GPU figures come from: this PC's nvidia-smi (the address is this PC's), or the connected
# ComfyUI's own report of its device (GET /system_stats).
VramSource = Literal["nvidia-smi", "comfyui"]


class LocalRuntimeView(ContractModel):
    """The project's own local ComfyUI runtime (.pp/comfy-local, scripts/local_comfy.py), which the page may start
    and stop when the connection's address is that runtime's."""

    available: bool  # set up (python3 scripts/local_comfy.py setup)
    controls: bool  # the page may start / stop it: set up, and the address is this PC's, on the port it runs or would run on
    running: bool  # its ComfyUI process runs (whoever started it)
    pid: int | None = None
    reason: str | None = None  # why controls is false


class LocalWeightView(ContractModel):
    """One loader file of a model's workflow, and what the local ComfyUI has for it."""

    role: str
    label: str
    optional: bool  # a missing optional weight only switches the features that need it off
    gates: list[str] = Field(default_factory=list)  # the bool params this optional role enables (e.g. ["enhance"])
    folder: str  # the models folder the file belongs in (first segment of the catalog target)
    expected: str  # the file the bundled workflow names
    selected: str | None = None  # the saved choice of the user
    current: str | None = None  # the file used: selected if listed, else expected if listed, else None
    options: list[str] = Field(default_factory=list)  # the files the local ComfyUI lists for this loader


class LocalModelView(ContractModel):
    entry_id: str  # the catalog id; the {e} of the model's /api/generate/local/{e}/... endpoints
    name: str
    kind: ModelKind
    served_name: str
    generate: ActionView
    weights: list[LocalWeightView] = Field(default_factory=list)


class LocalComfyView(ContractModel):
    enabled: bool
    url: str
    status: LocalComfyStatus
    # why it is not connected; in the answer to a save that switched the connection, what failed when the project's
    # runtime was started or stopped with it (the settings are saved all the same)
    reason: str | None = None
    running: int | None = None
    pending: int | None = None
    # The GPU at the address, every figure in GiB (one decimal) and from `vram_source`: "nvidia-smi" (the address is
    # this PC's) is the whole card, every process, sampled while the connection is off or stopped too, with
    # `comfy_vram_gib` what the project's runtime holds of it (None while it does not run, or nvidia-smi gives no figure
    # for its process); "comfyui" is what the connected ComfyUI reports of its device (total − free). All None when
    # neither is known.
    gpu: str | None = None
    vram_gib: float | None = None
    vram_used_gib: float | None = None
    comfy_vram_gib: float | None = None
    vram_source: VramSource | None = None
    models: list[LocalModelView] = Field(default_factory=list)
    runtime: LocalRuntimeView


class LocalComfyRequest(ContractModel):
    enabled: StrictBool
    url: str
    weights: dict[str, dict[str, str | None]] = Field(default_factory=dict)  # model id -> role -> file (None clears)


class LocalComfyTestRequest(ContractModel):
    url: str


class LocalComfyTestView(ContractModel):
    ok: bool
    reason: str | None = None
    gpu: str | None = None
    vram_gib: float | None = None


class StateView(ContractModel):
    catalog: CatalogView
    accounts: list[AccountView] = Field(default_factory=list)
    presets: list[PresetView] = Field(default_factory=list)
    machines: list[MachineView] = Field(default_factory=list)
    gateway: GatewayView
    page_access: PageAccessView
    unmanaged: list[UnmanagedView] = Field(default_factory=list)
    todo: list[TodoView] = Field(default_factory=list)
    local_comfy: LocalComfyView


# ---------------------------------------------------------------- 生成 (mapping §4.0)

ParamType = Literal["string", "int", "float", "bool", "enum", "media"]
MediaKind = Literal["image", "video", "audio", "mask"]
# A job id (ComfyUI's prompt id, a UUID) and what the page sends as `source_id`: letters, digits, "_" and "-".
JOB_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"


class ParamOptionView(ContractModel):
    value: Any
    label: str


class ParamMediaView(ContractModel):
    kind: MediaKind
    max: int
    base: str | None = None  # kind "mask": the image media param whose first item it is drawn on
    # how the prompt names item n (1-based) of this param: the text with "{n}" replaced by n, e.g. "<image{n}>" ->
    # "<image2>"; null = not declared (the form offers no insert key for it)
    tag: str | None = None


class ParamRequireView(ContractModel):
    """The weights a bool param needs on this target, and when that need applies."""

    roles: list[str]
    media_param: str | None = None  # applies only when this media param ...
    media_present: bool | None = None  # ... has items (True) / has none (False); None = always applies
    reason: str | None = None  # None = available on this target; otherwise why not


class ParamView(ContractModel):
    """One input of a workflow's entry node, as the instance itself defines it."""

    name: str
    label: str
    type: ParamType
    default: Any
    min: int | float | None = None
    max: int | float | None = None
    step: int | float | None = None
    multiline: bool = False
    tooltip: str | None = None
    advanced: bool = False
    options: list[ParamOptionView] | None = None
    media: ParamMediaView | None = None
    requires: list[ParamRequireView] = Field(default_factory=list)
    seed: bool = False  # this int param is the generation seed: its `min` (-1) means random; a record's `seed` is the value to write back
    steps: bool = False  # this int param is the sampling step count: its `min` (0) means the workflow's own (auto)


class WorkflowSchemaView(ContractModel):
    workflow: str
    entry_node: str
    entry_class: str
    params: list[ParamView]
    stages: list[str]
    node_stages: dict[str, int]
    max_upload_bytes: int | None = None


class GenerateSubmitRequest(ContractModel):
    client_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    params: dict[str, Any]
    source_id: str | None = Field(default=None, pattern=JOB_ID_PATTERN)  # the record this one is made from


class GenerateSubmitView(ContractModel):
    prompt_id: str
    number: int


JobStatusName = Literal["pending", "in_progress", "completed", "failed", "cancelled"]
JobMediaKind = Literal["image", "video", "audio", "other"]


class GenerateMediaView(ContractModel):
    url: str  # the ready manager media address of the job's output
    kind: JobMediaKind


class GenerateJobView(ContractModel):
    id: str
    status: JobStatusName
    ahead: int | None = None
    create_time: float | None = None  # Unix timestamp (seconds)
    start_time: float | None = None  # Unix timestamp (seconds)
    end_time: float | None = None  # Unix timestamp (seconds)
    error: str | None = None
    media: GenerateMediaView | None = None
    # mode and source, from the job's own record: in the job list only for finished jobs whose record has been read
    # (a queued or running one has none there yet); in a job's detail for queued and running jobs too (read from the
    # queue). null for an entry node without modes, a graph of another model, or a request the entry node refuses.
    mode: str | None = None
    mode_label: str | None = None
    source_id: str | None = None


class GenerateJobsView(ContractModel):
    jobs: list[GenerateJobView]


class GenerateMediaRefView(ContractModel):
    spec: str  # the value to put back into a media param
    url: str  # the manager media address (preview)


class GenerateJobDetailView(ContractModel):
    job: GenerateJobView
    params: dict[str, Any] | None  # the entry inputs as submitted; media params are lists of GenerateMediaRefView; null when unknown
    reusable: ActionView
    seed: int | None = None  # what the run actually used (a random seed is written out)
    width: int | None = None
    height: int | None = None
    steps: int | None = None  # the sampling steps the run used (an automatic choice is written out)
    submitter: Literal["page", "other"]
    output: GenerateMediaRefView | None = None  # spec "<subfolder/>name [output]" + url


class GenerateIdsRequest(ContractModel):
    ids: list[Annotated[str, Field(pattern=JOB_ID_PATTERN)]] = Field(min_length=1, max_length=200)


class GenerateCancelView(ContractModel):
    cancelled: bool


class GenerateDeleteView(ContractModel):
    """What a delete or a clear of finished jobs did. The target's colab_routers deletes each record with the files it
    saved; a target whose package predates that (a machine deployed by an older manager, a local ComfyUI not
    restarted since) drops the records only, and their files stay."""

    deleted: int | None  # records deleted; null when records_only (ComfyUI's own delete does not say which it had)
    files_deleted: int  # saved output files deleted
    records_only: bool  # the target cannot delete files: the records went, their files stay
    reason: str | None = None  # why output files stay (records_only, or files the target refused); null when none do


class GeneratePreviewRequest(ContractModel):
    params: dict[str, Any]
    media_sizes: dict[str, list[tuple[int, int]]] = Field(default_factory=dict)  # media param -> (width, height) of each item


class GeneratePreviewView(ContractModel):
    mode: str | None
    mode_label: str | None
    width: int | None
    height: int | None
    summary: str | None
    ignored: list[str] = Field(default_factory=list)  # params of the entry node that have no effect in this mode
    # the image media param whose first item is the canvas the picture is made on in this mode (edit, inpaint: the
    # base image); null when no item is (t2i, reference, an entry node without modes)
    base: str | None = None
