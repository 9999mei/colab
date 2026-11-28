"""Business tests for manager/generate.py: the offer and its reason order, schema, preview, submit (re-checks the
recorded hash, refuses what the target cannot run), the job list with the mode and source of finished jobs, a job's
record, cancel / delete / clear, for a cloud instance and for the local ComfyUI alike."""

from __future__ import annotations

import hashlib
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from comfy_assets.custom_nodes.colab_routers.media import join_specs, output_spec
from comfy_assets.workflows import build_qwen_image_workflow
from manager import generate
from manager.catalog import CatalogStore, load_catalog
from manager.comfy_api import ComfyApiError, InstanceTimeout
from manager.contract import (
    ApiError,
    ErrorCode,
    GenerateDeleteView,
    GeneratePreviewRequest,
    InstanceState,
    MachineAlert,
    MachinePhase,
    ModelKind,
    RouteState,
)
from manager.deploy_models import MachineInstanceRecord, MachineRecord
from manager.generate import (
    NO_ENTRY_WORKFLOW,
    NOT_FINISHED,
    NOT_THIS_MODEL,
    OLD_DEPLOYMENT,
    RECORDS_ONLY_CLOUD,
    RECORDS_ONLY_LOCAL,
    WORKFLOW_UPDATED,
    GenerateService,
)
from manager.job_records import job_views, media_kind
from manager.local_comfy import LOCAL_ID, LocalComfy
from manager.proxy import TcpUpstream
from manager.routes import InstanceRouteInput, MachineRouteInput, RoutesSnapshot, build_routes_snapshot, not_ready_text
from manager.store import JsonStore
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH
from tests.fixtures.fake_instance import FakeInstance
from tests.fixtures.local_pc import USER_PC_CHOICES, USER_PC_FILES, LocalPc, PcRuntime, connect

WORKFLOW_FILE = PROJECT_ROOT / "comfy_assets" / "workflows" / "qwen_image_auto_api.json"
WORKFLOW_SHA = hashlib.sha256(WORKFLOW_FILE.read_bytes()).hexdigest()
H3_SHA = hashlib.sha256((PROJECT_ROOT / "comfy_assets" / "workflows" / "h3_auto_api.json").read_bytes()).hexdigest()
QWEN = "qwen-image-2.1-uc"
ROUTER_DEFAULTS = build_qwen_image_workflow.router_defaults()


def _plan_entry(model_id: str = QWEN) -> dict[str, Any]:
    return load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT).models[model_id].to_plan_entry()


def _record(*, hashes: dict[str, str] | None, plan_entry: dict[str, Any] | None = None) -> MachineRecord:
    entry = plan_entry or _plan_entry()
    return MachineRecord(
        id="m1", deployment_id="d1", preset_id=None, preset_name="p", index=0, account="a1@example.test",
        gpu="G4", session_name="s", idle_minutes=30, phase=MachinePhase.running,
        instances=[
            MachineInstanceRecord(
                index=0, entry_id=entry["id"], name=entry["name"], kind=ModelKind(entry["kind"]),
                served_name=entry["served_name"], port=8001, state=InstanceState.ready, forward_ready=True,
                sock_path="/unused.sock",
            )
        ],
        plan={"instances": [{"entry_id": entry["id"], "entry": entry}]},
        workflow_sha256=hashes,
    )


class _Deploy:
    def __init__(self, rec: MachineRecord, *, alert: MachineAlert | None = None, forward_ready: bool = True) -> None:
        self.rec = rec
        inst = rec.instances[0]
        self.snap: RoutesSnapshot = build_routes_snapshot(
            [
                MachineRouteInput(
                    machine_id=rec.id, label="机器 1", phase=rec.phase, alert=alert, started_at=1.0,
                    instances=(
                        InstanceRouteInput(
                            entry_id=inst.entry_id, served_name=inst.served_name, kind=inst.kind, state=inst.state,
                            forward_ready=forward_ready, sock_path=Path("/tmp-instance.sock"),
                        ),
                    ),
                )
            ],
            None,
        )

    def get_record(self, machine_id: str) -> MachineRecord:
        if machine_id != self.rec.id:
            raise ApiError(ErrorCode.not_found, machine_id)
        return self.rec

    def routes(self) -> RoutesSnapshot:
        return self.snap


class _Case(unittest.TestCase):
    """A scratch folder, and a service over the fake instance (cloud: `deploy`, local: `local`)."""

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.td = Path(self._td.name)
        self.addCleanup(self._td.cleanup)
        self.store = CatalogStore(REAL_CATALOG_PATH, PROJECT_ROOT)
        self.store.reload()
        self.instance = FakeInstance()

    def disabled_local(self) -> LocalComfy:
        local = LocalComfy(store=JsonStore(self.td / "off.json"), catalog_store=self.store, project_root=PROJECT_ROOT, runtime=PcRuntime())
        local.load()
        return local

    def user_pc(self, **pc: Any) -> LocalComfy:
        return connect(self.td, LocalPc(USER_PC_FILES, **pc), self.store, PROJECT_ROOT, weights=USER_PC_CHOICES)

    def cloud(self, deploy: _Deploy, root: Path = PROJECT_ROOT) -> GenerateService:
        return GenerateService(deploy=deploy, project_root=root, local=self.disabled_local(), api=self.instance)

    def local(self, **pc: Any) -> GenerateService:
        return GenerateService(deploy=None, project_root=PROJECT_ROOT, local=self.user_pc(**pc), api=self.instance)  # type: ignore[arg-type]

    def finished(self, job_id: str, inputs: dict[str, Any], *, status: str = "completed", extra: dict[str, Any] | None = None, **listing: Any) -> None:
        """A finished job of this model in the instance's history, submitted from the page unless `extra` says otherwise."""
        graph = {"router": {"class_type": "QwenImageRouter", "inputs": {**ROUTER_DEFAULTS, **inputs}}}
        outputs = {"router": {"qwen_image_route": [{"mode": "x", "seed": 4242, "width": 2368, "height": 1760}]}}
        self.instance.add(
            {"id": job_id, "status": status, "priority": 1, "create_time": 1700000000000, **listing},
            prompt=graph, extra_data={"colab_page": True} if extra is None else extra, outputs=outputs,
        )


def _defaults(schema: Any) -> dict[str, Any]:
    return {p.name: ([] if p.type == "media" else p.default) for p in schema.params}


class TestCloudTarget(_Case):
    def test_reasons_in_order_not_ready_first_then_old_no_entry_updated(self) -> None:
        current = {"qwen_image_auto_api.json": WORKFLOW_SHA}
        cases = [
            # A machine still deploying has no hashes yet and must not be called old.
            (_Deploy(_record(hashes=None), forward_ready=False), not_ready_text(RouteState.deploying)),
            (_Deploy(_record(hashes=current), alert=MachineAlert.forward_reconnecting), not_ready_text(RouteState.reconnecting)),
            (_Deploy(_record(hashes=None)), OLD_DEPLOYMENT),
            (_Deploy(_record(hashes={"qwen_image_auto_api.json": "0" * 64})), WORKFLOW_UPDATED),
            (_Deploy(_record(hashes=current)), None),
        ]
        no_workflow = _plan_entry()
        del no_workflow["engine_args"]["workflows"]
        cases.append((_Deploy(_record(hashes={}, plan_entry=no_workflow)), NO_ENTRY_WORKFLOW))
        for deploy, reason in cases:
            with self.subTest(reason=reason):
                action = self.cloud(deploy).instance_action(deploy.rec, deploy.rec.instances[0])
                self.assertEqual((action.allowed, action.reason), (reason is None, reason))

    def test_llm_instances_are_not_generate_instances(self) -> None:
        deploy = _Deploy(_record(hashes={}))
        llm = MachineInstanceRecord(index=1, entry_id="q", name="q", kind=ModelKind.llm, served_name="q", port=8002)
        self.assertIsNone(self.cloud(deploy).instance_action(deploy.rec, llm))

    def test_not_offered_endpoints_answer_409_with_the_reason(self) -> None:
        deploy = _Deploy(_record(hashes=None))
        service = self.cloud(deploy)
        for call in (
            lambda: service.schema("m1", QWEN),
            lambda: service.submit("m1", QWEN, "tab", {}),
            lambda: service.preview("m1", QWEN, GeneratePreviewRequest(params={})),
            lambda: service.stream_upstream("m1", QWEN, offered=True),
        ):
            with self.assertRaises(ApiError) as ctx:
                call()
            self.assertEqual((ctx.exception.code, ctx.exception.message), (ErrorCode.not_offered, OLD_DEPLOYMENT))
        service.jobs("m1", QWEN)  # forwardable: the list, the records, and the stream still work
        self.assertEqual(service.stream_upstream("m1", QWEN, offered=False), Path("/tmp-instance.sock"))
        self.finished("job-1", {})
        self.assertEqual(service.job_detail("m1", QWEN, "job-1").reusable.reason, OLD_DEPLOYMENT)  # the record shows; reusing it needs the form
        self.assertIsNone(service.job_detail("m1", QWEN, "job-1").params)
        service.cancel("m1", QWEN, "job-1")
        service.delete_jobs("m1", QWEN, ["job-1"])
        self.instance.files_route = False  # a machine deployed before the routes that delete the files
        self.assertEqual(service.clear_jobs("m1", QWEN), GenerateDeleteView(deleted=None, files_deleted=0, records_only=True, reason=RECORDS_ONLY_CLOUD))
        with self.assertRaises(ApiError) as ctx:
            service.schema("m1", "unknown-entry")
        self.assertEqual(ctx.exception.code, ErrorCode.not_found)
        with self.assertRaises(ApiError) as ctx:
            service.schema("m2", QWEN)
        self.assertEqual(ctx.exception.code, ErrorCode.not_found)

    def test_schema_and_submit_fill_only_the_entry_node(self) -> None:
        deploy = _Deploy(_record(hashes={"qwen_image_auto_api.json": WORKFLOW_SHA}))
        service = self.cloud(deploy)
        schema = service.schema("m1", QWEN)
        self.assertEqual((schema.workflow, schema.entry_class), ("qwen_image_auto_api.json", "QwenImageRouter"))
        self.assertIsNone(schema.max_upload_bytes)  # the stored plan sets no limit
        self.assertTrue(all(r.reason is None for p in schema.params for r in p.requires))  # a cloud instance has every weight
        params = _defaults(schema) | {"prompt": "a quiet harbor", "images": ["[draft].png"], "enhance": True, "upscale_4k": True}
        res = service.submit("m1", QWEN, "tab-1", params)
        self.assertEqual((res.prompt_id, res.number), ("p-9", 4))
        graph, client_id, extra = self.instance.submitted[0]
        self.assertEqual((client_id, extra), ("tab-1", {"colab_page": True}))  # marked as from the page, with no source
        deployed = build_qwen_image_workflow.build()
        self.assertEqual({k for k in deployed if graph[k] != deployed[k]}, {"router"})
        service.submit("m1", QWEN, "tab-1", params, source_id="6a1f0c2e-0001")
        self.assertEqual(self.instance.submitted[1][2], {"colab_page": True, "colab_source": "6a1f0c2e-0001"})

        with self.assertRaises(ApiError) as ctx:
            service.submit("m1", QWEN, "tab-1", {"prompt": "x"})
        self.assertEqual(ctx.exception.code, ErrorCode.invalid_request)
        self.instance.reject = ["Prompt outputs failed validation", "节点 router：steps 999 > 100"]
        with self.assertRaises(ApiError) as ctx:
            service.submit("m1", QWEN, "tab-1", params)
        self.assertEqual(ctx.exception.code, ErrorCode.upstream_rejected)
        self.assertEqual(ctx.exception.details, {"reasons": self.instance.reject})

    def test_submit_rechecks_the_recorded_hash(self) -> None:
        root = self.td / "root"
        wf_dir = root / "comfy_assets" / "workflows"
        wf_dir.mkdir(parents=True)
        (wf_dir / "qwen_image_auto_api.json").write_bytes(WORKFLOW_FILE.read_bytes())
        deploy = _Deploy(_record(hashes={"qwen_image_auto_api.json": WORKFLOW_SHA}))
        service = self.cloud(deploy, root)
        params = _defaults(service.schema("m1", QWEN))
        # The bundled workflow changes after the page loaded the schema (e.g. a pull).
        doc = build_qwen_image_workflow.build()
        doc["sample"]["_meta"]["title"] = "changed after deploy"
        (wf_dir / "qwen_image_auto_api.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        with self.assertRaises(ApiError) as ctx:
            service.submit("m1", QWEN, "tab-1", params)
        self.assertEqual((ctx.exception.code, ctx.exception.message), (ErrorCode.not_offered, WORKFLOW_UPDATED))
        self.assertEqual(self.instance.submitted, [])

    def test_an_entry_node_without_modes_previews_nothing(self) -> None:
        h3 = _plan_entry("minimax-h3")
        service = self.cloud(_Deploy(_record(hashes={"h3_auto_api.json": H3_SHA}, plan_entry=h3)))
        view = service.preview("m1", "minimax-h3", GeneratePreviewRequest(params={"prompt": "x"}))
        self.assertEqual(view.model_dump(), {"mode": None, "mode_label": None, "width": None, "height": None, "summary": None, "ignored": [], "base": None})
        schema = service.schema("m1", "minimax-h3")
        self.assertEqual((schema.entry_class, schema.max_upload_bytes), ("H3AutoRouter", 512 * 1024 * 1024))

    def test_media_kind_and_upstream_errors(self) -> None:
        self.assertEqual(
            [media_kind(n) for n in ("a.PNG", "b.mp4", "c.flac", "d.glb", "e")],
            ["image", "video", "audio", "other", "other"],
        )
        self.assertEqual(job_views([{"id": "x", "status": "completed"}], lambda r: "")[0].media, None)
        service = self.cloud(_Deploy(_record(hashes={})))

        def unreachable(*_a: Any, **_k: Any) -> Any:
            raise ComfyApiError("connection refused")

        self.instance.list_jobs = unreachable  # type: ignore[method-assign]
        with self.assertRaises(ApiError) as ctx:
            service.jobs("m1", QWEN)
        self.assertEqual(ctx.exception.code, ErrorCode.upstream)

        def busy(*_a: Any, **_k: Any) -> Any:
            raise InstanceTimeout("实例 15 秒内未应答（GET /api/jobs）")

        self.instance.list_jobs = busy  # type: ignore[method-assign]
        with self.assertRaises(ApiError) as ctx:
            service.jobs("m1", QWEN)
        self.assertEqual((ctx.exception.code, ctx.exception.status), (ErrorCode.upstream_timeout, 504))
        self.assertEqual(ctx.exception.message, "读取实例任务列表失败：实例 15 秒内未应答（GET /api/jobs）")


class TestJobList(_Case):
    def _service(self) -> GenerateService:
        return self.cloud(_Deploy(_record(hashes={"qwen_image_auto_api.json": WORKFLOW_SHA})))

    def test_the_list_excludes_self_tests_and_carries_ready_media_urls(self) -> None:
        add = self.instance.add
        add({"id": "j4", "status": "pending", "priority": 12, "create_time": 1700000004000})
        add({"id": "s1", "status": "pending", "priority": 11, "workflow_id": "consolesmoke_0a1b2c3d"})
        add({"id": "j3", "status": "in_progress", "priority": 10, "workflow_id": "user"})
        add({"id": "j2", "status": "failed", "execution_error": {"exception_message": "CUDA out of memory"}})
        add({
            "id": "j1", "status": "completed", "execution_start_time": 1700000005000, "execution_end_time": 1700000009500,
            "preview_output": {"filename": "QwenImage/t2i_00001_.png", "subfolder": "", "type": "output"},
        })
        add({"id": "s0", "status": "completed", "preview_output": {"filename": "agentsmoke_ab12cd34_00001_.png"}})
        jobs = self._service().jobs("m1", QWEN).jobs
        self.assertEqual([j.id for j in jobs], ["j4", "j3", "j2", "j1"])
        by_id = {j.id: j for j in jobs}
        self.assertEqual((by_id["j4"].ahead, by_id["j3"].ahead, by_id["j1"].ahead), (2, 0, None))
        self.assertEqual(by_id["j2"].error, "CUDA out of memory")
        media = by_id["j1"].media
        self.assertEqual(media.kind, "image")
        self.assertEqual(
            media.url,
            "/api/generate/m1/qwen-image-2.1-uc/media?filename=QwenImage%2Ft2i_00001_.png&subfolder=&type=output",
        )
        # ComfyUI's millisecond times arrive as the contract's seconds
        self.assertEqual((by_id["j4"].create_time, by_id["j1"].start_time, by_id["j1"].end_time), (1700000004.0, 1700000005.0, 1700000009.5))
        self.assertIsNone(by_id["j3"].start_time)
        self.assertEqual(self.instance.detail_reads.count("s0") + self.instance.detail_reads.count("s1"), 0)  # self-tests are not read

    def test_a_finished_jobs_mode_and_source_come_from_its_record_read_once(self) -> None:
        self.instance.add({"id": "queued", "status": "pending", "priority": 5})  # in flight: its record has no graph, so no look
        self.finished("inpaint", {"images": join_specs(["a.png"]), "mask": join_specs(["m.png"])}, extra={"colab_page": True, "colab_source": "src-9"})
        self.finished("failed-edit", {"images": join_specs(["a.png"])}, status="failed")
        self.finished("reference", {"images": join_specs(["a.png", "b.png"]), "ref_mode": "reference"}, extra={"client_id": "gateway"})
        self.finished("t2i", {})
        self.instance.add({"id": "elsewhere", "status": "completed"}, prompt={"9": {"class_type": "SaveImage", "inputs": {}}}, extra_data={}, outputs={})
        self.instance.add({"id": "odd", "status": "completed"}, prompt={"router": {"class_type": "QwenImageRouter", "inputs": {"images": ["8", 0], "mask": "m.png", "ref_mode": "reference"}}}, extra_data={"colab_source": 5}, outputs={})
        service = self._service()
        views = {j.id: j for j in service.jobs("m1", QWEN).jobs}
        self.assertEqual(
            {i: (v.mode, v.mode_label, v.source_id) for i, v in views.items()},
            {
                "queued": (None, None, None),
                "inpaint": ("inpaint", "局部重绘", "src-9"),
                "failed-edit": ("edit", "编辑", None),  # a failed job has no output, but its request says what it was
                "reference": ("reference", "参考生成", None),
                "t2i": ("t2i", "文生图", None),
                "elsewhere": (None, None, None),  # another graph: not this model's request
                # a graph made elsewhere may wire an input to another node (here the images): only the text inputs are
                # read, so the mask has nothing to be drawn on and is ignored; and a source that is not an id is no source
                "odd": ("t2i", "文生图", None),
            },
        )
        reads = list(self.instance.detail_reads)
        self.assertEqual(sorted(reads), sorted(["inpaint", "failed-edit", "reference", "t2i", "elsewhere", "odd"]))  # each record once; none for the queued job
        service.jobs("m1", QWEN)
        self.assertEqual(self.instance.detail_reads, reads)  # the second list asks for nothing: it is all cached

    def test_a_record_that_cannot_be_read_is_listed_without_and_asked_again(self) -> None:
        self.finished("ok", {})
        self.finished("flaky", {})
        self.instance.fail_detail = {"flaky"}
        service = self._service()
        views = {j.id: j.mode for j in service.jobs("m1", QWEN).jobs}
        self.assertEqual(views, {"flaky": None, "ok": "t2i"})
        self.instance.fail_detail = set()
        self.assertEqual({j.id: j.mode for j in service.jobs("m1", QWEN).jobs}, {"flaky": "t2i", "ok": "t2i"})
        self.assertEqual(self.instance.detail_reads, ["ok", "flaky", "flaky"])  # "ok" was cached; "flaky" read again

    def test_the_cache_of_records_is_bounded_and_per_target(self) -> None:
        for i in range(3):
            self.finished(f"job-{i}", {})
        deploy = _Deploy(_record(hashes={"qwen_image_auto_api.json": WORKFLOW_SHA}))
        service = GenerateService(deploy=deploy, project_root=PROJECT_ROOT, local=self.user_pc(), api=self.instance)
        with mock.patch.object(generate, "DETAIL_CACHE_SIZE", 2):
            service.jobs("m1", QWEN)
            self.assertEqual(len(self.instance.detail_reads), 3)
            self.instance.detail_reads.clear()
            service.jobs("m1", QWEN)
            self.assertEqual(len(self.instance.detail_reads), 1)  # only the one the bound pushed out is read again
        # the same job ids on another target (here the local ComfyUI) are other records: read for that target
        self.instance.detail_reads.clear()
        self.assertEqual([j.mode for j in service.jobs(LOCAL_ID, QWEN).jobs], ["t2i"] * 3)
        self.assertEqual(sorted(self.instance.detail_reads), ["job-0", "job-1", "job-2"])

    def test_the_list_waits_for_records_only_so_long_and_reads_each_once(self) -> None:
        self.finished("slow", {})
        self.finished("quick", {})
        release = self.instance.hold["slow"] = threading.Event()
        self.addCleanup(release.set)
        service = self._service()
        with mock.patch.object(generate, "LIST_READS_DEADLINE_S", 0.2):
            first = {j.id: j.mode for j in service.jobs("m1", QWEN).jobs}
            again = {j.id: j.mode for j in service.jobs("m1", QWEN).jobs}
        self.assertIsNone(first["slow"])  # its read still runs: listed without its mode, not waited for
        self.assertIsNone(again["slow"])
        # the second list joined the read that was running instead of asking again
        self.assertEqual((self.instance.detail_reads.count("slow"), self.instance.detail_reads.count("quick")), (1, 1))
        release.set()
        self.assertEqual({j.id: j.mode for j in service.jobs("m1", QWEN).jobs}, {"slow": "t2i", "quick": "t2i"})
        self.assertEqual(sorted(self.instance.detail_reads), ["quick", "slow"])  # the late read filled the cache


class TestRecord(_Case):
    def setUp(self) -> None:
        super().setUp()
        self.service = self.local()
        self.base = f"/api/generate/{LOCAL_ID}/{QWEN}/media"

    def test_a_finished_record_has_what_was_submitted_what_the_run_used_and_what_can_be_done(self) -> None:
        params = {"prompt": "把窗外换成花丛", "images": [output_spec("t2i_00001_.png", "QwenImage"), "ref (1).png"], "mask": ["mask.png"], "seed": -1}
        schema = self.service.schema(LOCAL_ID, QWEN)
        self.service.submit(LOCAL_ID, QWEN, "tab-1", {**_defaults(schema), **params}, source_id="src-1")
        graph, _client, extra = self.instance.submitted.pop()
        self.instance.add(
            {"id": "job-1", "status": "completed", "priority": 1, "create_time": 1700000001000, "execution_start_time": 1700000002000, "execution_end_time": 1700000012000,
             "preview_output": {"filename": "inpaint_00001_.png", "subfolder": "QwenImage", "type": "output"}},
            prompt=graph, extra_data=extra,
            outputs={"router": {"qwen_image_route": [{"mode": "inpaint", "seed": 884213, "width": 2368, "height": 1760, "steps": 25}]},
                     "save": {"images": [{"filename": "inpaint_00001_.png", "subfolder": "QwenImage", "type": "output"}]}},
        )
        detail = self.service.job_detail(LOCAL_ID, QWEN, "job-1")
        self.assertEqual((detail.job.id, detail.job.status, detail.job.mode, detail.job.mode_label, detail.job.source_id), ("job-1", "completed", "inpaint", "局部重绘", "src-1"))
        self.assertEqual((detail.job.start_time, detail.job.end_time), (1700000002.0, 1700000012.0))
        self.assertEqual((detail.reusable.allowed, detail.reusable.reason), (True, None))
        self.assertEqual((detail.seed, detail.width, detail.height, detail.steps, detail.submitter), (884213, 2368, 1760, 25, "page"))  # what the run used, not -1
        self.assertEqual(detail.params["prompt"], "把窗外换成花丛")
        self.assertEqual(detail.params["seed"], -1)  # what was submitted
        self.assertEqual(
            detail.params["images"],
            [
                {"spec": "QwenImage/t2i_00001_.png [output]", "url": f"{self.base}?filename=t2i_00001_.png&subfolder=QwenImage&type=output"},
                {"spec": "ref (1).png", "url": f"{self.base}?filename=ref+%281%29.png&subfolder=&type=input"},
            ],
        )
        self.assertEqual(detail.params["mask"], [{"spec": "mask.png", "url": f"{self.base}?filename=mask.png&subfolder=&type=input"}])
        self.assertEqual(set(detail.params), {p.name for p in schema.params})
        self.assertEqual(
            (detail.output.spec, detail.output.url),
            ("QwenImage/inpaint_00001_.png [output]", f"{self.base}?filename=inpaint_00001_.png&subfolder=QwenImage&type=output"),  # usable as a media value
        )

    def test_a_record_made_elsewhere_or_for_another_model_is_shown_for_what_is_known(self) -> None:
        graph = build_qwen_image_workflow.build()
        graph["router"]["inputs"].update(prompt="a lighthouse", images=join_specs(["https://example.test/ref.png", "data:image/png;base64,AAAA"]), steps=12)
        self.instance.add({"id": "foreign", "status": "completed", "priority": 1}, prompt=graph, extra_data={"client_id": "gateway", "colab_source": "x"}, outputs={})
        detail = self.service.job_detail(LOCAL_ID, QWEN, "foreign")
        self.assertEqual((detail.submitter, detail.reusable.allowed, detail.seed, detail.output), ("other", True, None, None))  # no ui output, no saved file
        self.assertEqual([m["url"] for m in detail.params["images"]], ["https://example.test/ref.png", "data:image/png;base64,AAAA"])  # a link or a data URI is its own preview
        self.assertEqual((detail.params["steps"], detail.job.source_id), (12, "x"))

        # inputs that are wired to another node cannot be reused as values: left out, the form keeps its own
        graph["router"]["inputs"]["prompt"] = ["9", 0]
        self.instance.add({"id": "wired", "status": "completed", "priority": 1}, prompt=graph, extra_data={}, outputs={})
        self.assertNotIn("prompt", self.service.job_detail(LOCAL_ID, QWEN, "wired").params)

        # a media list typed by hand in the native interface that cannot be read: left out the same way, the rest shown
        graph["router"]["inputs"].update(prompt="typed", images="[a.png")
        self.instance.add({"id": "typed", "status": "failed", "priority": 1}, prompt=graph, extra_data={}, outputs={})
        typed = self.service.job_detail(LOCAL_ID, QWEN, "typed")
        self.assertNotIn("images", typed.params)
        self.assertEqual((typed.params["prompt"], typed.params["mask"], typed.job.mode), ("typed", [], None))  # a request it would refuse has no mode

        self.instance.add({"id": "native", "status": "completed", "priority": 1}, prompt={"9": {"class_type": "SaveImage", "inputs": {}}}, extra_data={}, outputs={})
        native = self.service.job_detail(LOCAL_ID, QWEN, "native")
        self.assertEqual((native.params, native.reusable.allowed, native.reusable.reason, native.job.mode), (None, False, NOT_THIS_MODEL, None))

        # an older router without the newer inputs: what it has, and the rest left to the form's defaults
        old = {"router": {"class_type": "QwenImageRouter", "inputs": {"prompt": "old", "images": "", "aspect_ratio": "3:2", "removed_since": 1}}}
        self.instance.add({"id": "old", "status": "completed", "priority": 1}, prompt=old, extra_data={"colab_page": True}, outputs={})
        self.assertEqual(self.service.job_detail(LOCAL_ID, QWEN, "old").params, {"prompt": "old", "images": [], "aspect_ratio": "3:2"})

    def test_a_job_in_flight_is_read_from_the_queue_and_cannot_be_reused_yet(self) -> None:
        self.service.submit(LOCAL_ID, QWEN, "tab-1", {**_defaults(self.service.schema(LOCAL_ID, QWEN)), "prompt": "排队中"}, source_id="src-2")
        graph, _client, extra = self.instance.submitted.pop()
        self.instance.add({"id": "running", "status": "in_progress", "priority": 1}, prompt=graph, extra_data=extra)
        self.instance.add({"id": "waiting", "status": "pending", "priority": 2}, prompt=graph, extra_data={"client_id": "elsewhere"})
        running = self.service.job_detail(LOCAL_ID, QWEN, "running")
        self.assertEqual((running.job.status, running.job.ahead, running.job.mode, running.job.source_id, running.submitter), ("in_progress", 0, "t2i", "src-2", "page"))
        self.assertEqual((running.reusable.allowed, running.reusable.reason, running.params["prompt"]), (False, NOT_FINISHED, "排队中"))
        self.assertEqual((running.seed, running.width, running.height, running.steps, running.output), (None, None, None, None, None))
        waiting = self.service.job_detail(LOCAL_ID, QWEN, "waiting")
        self.assertEqual((waiting.job.ahead, waiting.submitter, waiting.reusable.reason), (1, "other", NOT_FINISHED))

    def test_a_record_that_is_not_there_or_not_a_record(self) -> None:
        self.instance.add({"id": "smoke", "status": "completed", "workflow_id": "agentsmoke_ab12cd34"}, prompt={}, extra_data={}, outputs={})
        for job_id, code, message in (
            ("missing", ErrorCode.not_found, "任务 missing 不存在（可能已被删除）"),
            ("smoke", ErrorCode.not_found, "任务 smoke 不存在"),  # a self-test is not listed, nor shown
            ("bad id/..", ErrorCode.invalid_request, "无效的任务 ID：bad id/.."),
            ("x" * 65, ErrorCode.invalid_request, "无效的任务 ID"),
        ):
            with self.subTest(job=job_id):
                with self.assertRaises(ApiError) as ctx:
                    self.service.job_detail(LOCAL_ID, QWEN, job_id)
                self.assertEqual(ctx.exception.code, code)
                self.assertIn(message, ctx.exception.message)

    def test_cancel_delete_and_clear_go_to_the_instance(self) -> None:
        self.assertEqual(self.service.cancel(LOCAL_ID, QWEN, "job-1").cancelled, True)
        self.instance.cancel_result = False
        self.assertEqual(self.service.cancel(LOCAL_ID, QWEN, "job-2").cancelled, False)  # nothing to cancel: not an error
        self.assertEqual(self.instance.cancelled, ["job-1", "job-2"])

        def saved(*names: str) -> dict[str, Any]:
            return {"save": {"images": [{"filename": n, "subfolder": "QwenImage", "type": "output"} for n in names]}}

        for job_id, names in (("a", ["a.png"]), ("b", ["b.png", "b2.png"]), ("c", [f"c{i}.png" for i in range(4)]), ("d", [])):
            self.instance.add({"id": job_id, "status": "completed"}, prompt={}, extra_data={}, outputs=saved(*names))
        self.instance.add({"id": "live", "status": "in_progress"})
        # the records go with the files they saved; a running job has no record yet and is left alone
        self.assertEqual(
            self.service.delete_jobs(LOCAL_ID, QWEN, ["a", "b", "live"]), GenerateDeleteView(deleted=2, files_deleted=3, records_only=False)
        )
        self.instance.refuse = {f"QwenImage/c{i}.png": "path escapes the output directory" for i in range(4)}
        shown = "、".join(f"QwenImage/c{i}.png（path escapes the output directory）" for i in range(3))
        self.assertEqual(
            self.service.clear_jobs(LOCAL_ID, QWEN),
            GenerateDeleteView(deleted=2, files_deleted=0, records_only=False, reason=f"4 个输出文件未删除：{shown}等"),
        )
        self.assertEqual(([j.listing["id"] for j in self.instance.jobs], self.instance.deleted), (["live"], ["a", "b", "c", "d"]))
        # a ComfyUI whose colab_routers predates the routes: the records only, and the view says so
        self.instance.files_route = False
        self.instance.add({"id": "e", "status": "completed"}, prompt={}, extra_data={}, outputs=saved("e.png"))
        records_only = GenerateDeleteView(deleted=None, files_deleted=0, records_only=True, reason=RECORDS_ONLY_LOCAL)
        self.assertEqual(self.service.delete_jobs(LOCAL_ID, QWEN, ["e"]), records_only)
        self.assertEqual(self.service.clear_jobs(LOCAL_ID, QWEN), records_only)
        self.assertEqual(self.instance.calls[-4:], ["delete_with_outputs", "delete_history", "clear_with_outputs", "clear_history"])
        with self.assertRaises(ApiError) as ctx:
            self.service.cancel(LOCAL_ID, QWEN, "bad id")
        self.assertEqual(ctx.exception.code, ErrorCode.invalid_request)

        def broken(*_a: Any, **_k: Any) -> Any:
            raise ComfyApiError("boom")

        for name, call in (
            ("cancel_job", lambda: self.service.cancel(LOCAL_ID, QWEN, "x")),
            ("delete_with_outputs", lambda: self.service.delete_jobs(LOCAL_ID, QWEN, ["x"])),
            ("clear_with_outputs", lambda: self.service.clear_jobs(LOCAL_ID, QWEN)),
            ("delete_history", lambda: self.service.delete_jobs(LOCAL_ID, QWEN, ["x"])),  # the records-only fallback (files_route off above)
            ("clear_history", lambda: self.service.clear_jobs(LOCAL_ID, QWEN)),
        ):
            with self.subTest(call=name), mock.patch.object(self.instance, name, broken):
                with self.assertRaises(ApiError) as ctx:
                    call()
                self.assertEqual((ctx.exception.code, ctx.exception.status), (ErrorCode.upstream, 502))


class TestLocalTarget(_Case):
    def test_the_schema_reports_what_the_pc_lacks_and_submit_will_not_switch_it_on(self) -> None:
        service = self.local()
        schema = service.schema(LOCAL_ID, QWEN)
        self.assertEqual((schema.workflow, schema.entry_node, schema.max_upload_bytes), ("qwen_image_auto_api.json", "router", None))  # no upload limit locally
        requires = {p.name: [r.reason for r in p.requires] for p in schema.params if p.requires}
        self.assertEqual(
            requires,
            {
                "upscale_4k": ["本机缺少权重：4K 放大模型需要 seedvr2_3b_int8_convrot.safetensors（另有 1 项），可在本机设置里改选"],
                "enhance": [
                    "本机缺少权重：提示词增强 T2I需要 Qwen-Image-2.1-PE-T2I-Heretic-ARA-int8_convrot.safetensors，可在本机设置里改选",
                    "本机缺少权重：提示词增强 I2I需要 Qwen-Image-2.1-PE-I2I-Heretic-ARA-int8_convrot.safetensors，可在本机设置里改选",
                ],
            },
        )
        # the stages come from the graph that will run: the nodes of the enhancer and of the 4K model are not in it
        self.assertTrue({"router", "sample", "save"} <= set(schema.node_stages))
        self.assertFalse({"pe_t2i", "pe_i2i_clip", "up_unet", "up_sample"} & set(schema.node_stages))

        base = _defaults(schema) | {"prompt": "海边的灯塔"}
        for refused in ({"upscale_4k": True}, {"enhance": True}, {"enhance": True, "images": ["a.png"]}):
            with self.subTest(refused=refused):
                with self.assertRaises(ApiError) as ctx:
                    service.submit(LOCAL_ID, QWEN, "tab-1", {**base, **refused})
                self.assertEqual(ctx.exception.code, ErrorCode.invalid_request)
                self.assertTrue(ctx.exception.message.startswith("本机缺少权重："))
        self.assertEqual(self.instance.submitted, [])

        service.submit(LOCAL_ID, QWEN, "tab-1", base, source_id="src-3")
        graph, client_id, extra = self.instance.submitted[0]
        self.assertEqual((client_id, extra), ("tab-1", {"colab_page": True, "colab_source": "src-3"}))
        self.assertEqual(graph["unet"]["inputs"]["unet_name"], "qwen-image-2.1-UC-int8_convrot.safetensors")  # the user's file
        self.assertNotIn("up_unet", graph)  # the graph sent has no loader the ComfyUI cannot find
        self.assertEqual(graph["router"]["inputs"]["prompt"], "海边的灯塔")
        self.assertEqual(service.jobs(LOCAL_ID, QWEN).jobs, [])
        self.assertEqual(service.stream_upstream(LOCAL_ID, QWEN, offered=True), TcpUpstream("127.0.0.1", 8188))

    def test_a_param_without_effect_in_the_mode_does_not_hold_the_request_back(self) -> None:
        service = self.local()
        base = _defaults(service.schema(LOCAL_ID, QWEN)) | {"prompt": "x"}
        with self.assertRaises(ApiError):  # 4K needs weights this PC lacks
            service.submit(LOCAL_ID, QWEN, "tab-1", {**base, "upscale_4k": True})

        def describe(values: dict[str, Any], sizes: Any = None) -> dict[str, Any]:  # an entry node for which 4K has no effect
            return {"mode": "x", "mode_label": "x", "width": None, "height": None, "summary": "x", "ignored": ["upscale_4k"]}

        with mock.patch.dict(generate.DESCRIBERS, {"QwenImageRouter": describe}):
            service.submit(LOCAL_ID, QWEN, "tab-1", {**base, "upscale_4k": True})
        self.assertEqual(self.instance.submitted[0][0]["router"]["inputs"]["upscale_4k"], True)  # every input is sent as given
        # the entry node's own refusal comes back as invalid_request before anything is queued
        with self.assertRaises(ApiError) as ctx:
            service.submit(LOCAL_ID, QWEN, "tab-1", {**base, "images": ["p.png"], "mask": ["a.png", "b.png"]})
        self.assertEqual((ctx.exception.code, len(self.instance.submitted)), (ErrorCode.invalid_request, 1))
        self.assertIn("at most 1 mask", ctx.exception.message)
        service.submit(LOCAL_ID, QWEN, "tab-1", {**base, "mask": ["a.png", "b.png"]})  # without an image the mask is ignored, however many
        self.assertEqual(len(self.instance.submitted), 2)

    def test_a_local_target_that_cannot_be_used_answers_409_with_the_reason(self) -> None:
        down = self.local(reachable=False)
        for call in (
            lambda: down.schema(LOCAL_ID, QWEN),
            lambda: down.jobs(LOCAL_ID, QWEN),  # nothing to ask: the connection is not up
            lambda: down.job_detail(LOCAL_ID, QWEN, "x"),
            lambda: down.cancel(LOCAL_ID, QWEN, "x"),
            lambda: down.stream_upstream(LOCAL_ID, QWEN, offered=False),
        ):
            with self.assertRaises(ApiError) as ctx:
                call()
            self.assertEqual(ctx.exception.code, ErrorCode.not_offered)
            self.assertIn("无法连接 http://127.0.0.1:8188", ctx.exception.message)
        off = GenerateService(deploy=None, project_root=PROJECT_ROOT, local=self.disabled_local(), api=self.instance)  # type: ignore[arg-type]
        with self.assertRaises(ApiError) as ctx:
            off.jobs(LOCAL_ID, QWEN)
        self.assertEqual((ctx.exception.code, ctx.exception.message), (ErrorCode.not_offered, "本机 ComfyUI 未启用"))
        for model_id in ("nope", "qwen3-8b-fp8"):
            with self.assertRaises(ApiError) as ctx:
                self.local().schema(LOCAL_ID, model_id)
            self.assertEqual(ctx.exception.code, ErrorCode.not_found)

    def test_a_model_that_lacks_a_required_file_still_shows_its_history_but_makes_no_form(self) -> None:
        pc = LocalPc({**USER_PC_FILES, "vae": []})
        service = GenerateService(deploy=None, project_root=PROJECT_ROOT, local=connect(self.td, pc, self.store, PROJECT_ROOT, weights=USER_PC_CHOICES), api=self.instance)  # type: ignore[arg-type]
        self.finished_one()
        with self.assertRaises(ApiError) as ctx:
            service.schema(LOCAL_ID, QWEN)
        self.assertEqual(ctx.exception.code, ErrorCode.not_offered)
        self.assertIn("VAE需要 qwen_image_2.1_vae_bf16.safetensors", ctx.exception.message)
        self.assertEqual([j.mode for j in service.jobs(LOCAL_ID, QWEN).jobs], ["t2i"])  # the list still reads its records
        detail = service.job_detail(LOCAL_ID, QWEN, "job-1")
        self.assertEqual((detail.params, detail.reusable.allowed), (None, False))
        self.assertIn("VAE需要", detail.reusable.reason)

    def finished_one(self) -> None:
        graph = {"router": {"class_type": "QwenImageRouter", "inputs": dict(ROUTER_DEFAULTS)}}
        self.instance.add({"id": "job-1", "status": "completed", "priority": 1}, prompt=graph, extra_data={"colab_page": True}, outputs={})

    def test_a_preview_is_the_entry_nodes_own_rule_and_asks_the_instance_nothing(self) -> None:
        service = self.local()
        edit = service.preview(LOCAL_ID, QWEN, GeneratePreviewRequest(params={"images": ["a.png", "b.png"], "ref_mode": "edit", "mask": ["m.png"], "aspect_ratio": "16:9"}, media_sizes={"images": [(1664, 1248), (1024, 1024)]}))
        self.assertEqual(
            edit.model_dump(),
            {"mode": "inpaint", "mode_label": "局部重绘", "width": 2368, "height": 1760, "summary": "局部重绘 · 画面 2368×1760 跟随图1 · 图2 作参考", "ignored": ["aspect_ratio"],
             "base": "images"},
        )
        t2i = service.preview(LOCAL_ID, QWEN, GeneratePreviewRequest(params={"images": [], "aspect_ratio": "1:1"}))
        self.assertEqual((t2i.mode, t2i.width, t2i.height, t2i.ignored), ("t2i", 2048, 2048, ["ref_mode", "mask"]))  # missing inputs take the entry node's defaults
        unknown = service.preview(LOCAL_ID, QWEN, GeneratePreviewRequest(params={"images": ["a.png"]}))
        self.assertEqual((unknown.mode, unknown.width, unknown.height), ("edit", None, None))  # image 1's size is not known yet
        dropped = service.preview(LOCAL_ID, QWEN, GeneratePreviewRequest(params={"images": ["a.png"], "ref_mode": "reference", "mask": ["m.png"]}))
        self.assertEqual((dropped.mode, dropped.ignored), ("reference", ["mask"]))  # a mask beside the reference mode is no error
        for params, why in (
            ({"images": ["a.png"], "mask": ["m.png", "n.png"]}, "at most 1 mask"),
            ({"images": [""]}, "non-empty strings"),
            ({"images": 5}, "media list must be text"),
        ):
            with self.subTest(why=why):
                with self.assertRaises(ApiError) as ctx:
                    service.preview(LOCAL_ID, QWEN, GeneratePreviewRequest(params=params))
                self.assertEqual(ctx.exception.code, ErrorCode.invalid_request)
                self.assertIn(why, ctx.exception.message)
        self.assertEqual(self.instance.calls, [])  # nothing was asked of the instance


if __name__ == "__main__":
    unittest.main()
