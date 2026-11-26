"""Business tests for manager/generate.py: the offer and its reason order, schema, submit (re-checks
the recorded hash), and the job list without self-test jobs."""

from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

from comfy_assets.custom_nodes.colab_routers import NODE_CLASS_MAPPINGS
from comfy_assets.workflows import build_qwen_image_workflow
from manager.catalog import load_catalog
from manager.comfy_api import ComfyApiError, InstanceTimeout, PromptRejected, SubmitResult
from manager.contract import ApiError, ErrorCode, InstanceState, MachinePhase, MachineAlert, ModelKind
from manager.deploy_models import MachineInstanceRecord, MachineRecord
from manager.generate import (
    NO_ENTRY_WORKFLOW,
    OLD_DEPLOYMENT,
    WORKFLOW_UPDATED,
    GenerateService,
    job_views,
    media_kind,
)
from manager.routes import InstanceRouteInput, MachineRouteInput, RoutesSnapshot, build_routes_snapshot, not_ready_text
from manager.contract import RouteState
from tests.fixtures.catalog import PROJECT_ROOT, REAL_CATALOG_PATH

WORKFLOW_FILE = PROJECT_ROOT / "comfy_assets" / "workflows" / "qwen_image_auto_api.json"
WORKFLOW_SHA = hashlib.sha256(WORKFLOW_FILE.read_bytes()).hexdigest()


def _image_plan_entry() -> dict[str, Any]:
    return load_catalog(REAL_CATALOG_PATH, PROJECT_ROOT).models["qwen-image-2.1-uc"].to_plan_entry()


def _record(*, hashes: dict[str, str] | None, plan_entry: dict[str, Any] | None = None) -> MachineRecord:
    entry = plan_entry or _image_plan_entry()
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


class _Instance:
    """Stand-in for the instance's JSON API (object_info, prompt, jobs)."""

    def __init__(self) -> None:
        self.submitted: list[tuple[dict[str, Any], str]] = []
        self.reject: list[str] | None = None
        self.jobs: list[dict[str, Any]] = []

    def object_info(self, _sock: Path, class_type: str) -> dict[str, Any]:
        return json.loads(json.dumps({"input": NODE_CLASS_MAPPINGS[class_type].INPUT_TYPES()}))

    def submit(self, _sock: Path, graph: dict[str, Any], client_id: str) -> SubmitResult:
        if self.reject is not None:
            raise PromptRejected(self.reject)
        self.submitted.append((graph, client_id))
        return SubmitResult(prompt_id="p-9", number=4)

    def list_jobs(self, _sock: Path, *, limit: int) -> list[dict[str, Any]]:
        return self.jobs


def _service(deploy: _Deploy, instance: _Instance, root: Path = PROJECT_ROOT) -> GenerateService:
    return GenerateService(
        deploy=deploy, project_root=root, object_info_fn=instance.object_info,
        submit_fn=instance.submit, list_jobs_fn=instance.list_jobs,
    )


def _defaults(service: GenerateService) -> dict[str, Any]:
    return {p.name: ([] if p.type == "media" else p.default) for p in service.schema("m1", "qwen-image-2.1-uc").params}


class TestGenerate(unittest.TestCase):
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
        no_workflow = _image_plan_entry()
        del no_workflow["engine_args"]["workflows"]
        cases.append((_Deploy(_record(hashes={}, plan_entry=no_workflow)), NO_ENTRY_WORKFLOW))
        for deploy, reason in cases:
            with self.subTest(reason=reason):
                action = _service(deploy, _Instance()).instance_action(deploy.rec, deploy.rec.instances[0])
                self.assertEqual((action.allowed, action.reason), (reason is None, reason))

    def test_llm_instances_are_not_generate_instances(self) -> None:
        deploy = _Deploy(_record(hashes={}))
        llm = MachineInstanceRecord(index=1, entry_id="q", name="q", kind=ModelKind.llm, served_name="q", port=8002)
        self.assertIsNone(_service(deploy, _Instance()).instance_action(deploy.rec, llm))

    def test_not_offered_endpoints_answer_409_with_the_reason(self) -> None:
        deploy = _Deploy(_record(hashes=None))
        service = _service(deploy, _Instance())
        for call in (
            lambda: service.schema("m1", "qwen-image-2.1-uc"),
            lambda: service.submit("m1", "qwen-image-2.1-uc", "tab", {}),
        ):
            with self.assertRaises(ApiError) as ctx:
                call()
            self.assertEqual((ctx.exception.code, ctx.exception.message), (ErrorCode.not_offered, OLD_DEPLOYMENT))
        service.jobs("m1", "qwen-image-2.1-uc")  # forwardable: the list still works
        with self.assertRaises(ApiError) as ctx:
            service.schema("m1", "unknown-entry")
        self.assertEqual(ctx.exception.code, ErrorCode.not_found)

    def test_schema_and_submit_fill_only_the_entry_node(self) -> None:
        deploy = _Deploy(_record(hashes={"qwen_image_auto_api.json": WORKFLOW_SHA}))
        instance = _Instance()
        service = _service(deploy, instance)
        schema = service.schema("m1", "qwen-image-2.1-uc")
        self.assertEqual((schema.workflow, schema.entry_class), ("qwen_image_auto_api.json", "QwenImageRouter"))
        self.assertIsNone(schema.max_upload_bytes)  # the stored plan sets no limit
        params = _defaults(service) | {"prompt": "a quiet harbor", "images": ["[draft].png"]}
        res = service.submit("m1", "qwen-image-2.1-uc", "tab-1", params)
        self.assertEqual((res.prompt_id, res.number), ("p-9", 4))
        graph, client_id = instance.submitted[0]
        self.assertEqual(client_id, "tab-1")
        deployed = build_qwen_image_workflow.build()
        self.assertEqual({k for k in deployed if graph[k] != deployed[k]}, {"router"})

        with self.assertRaises(ApiError) as ctx:
            service.submit("m1", "qwen-image-2.1-uc", "tab-1", {"prompt": "x"})
        self.assertEqual(ctx.exception.code, ErrorCode.invalid_request)
        instance.reject = ["Prompt outputs failed validation", "节点 router：steps 999 > 100"]
        with self.assertRaises(ApiError) as ctx:
            service.submit("m1", "qwen-image-2.1-uc", "tab-1", params)
        self.assertEqual(ctx.exception.code, ErrorCode.upstream_rejected)
        self.assertEqual(ctx.exception.details, {"reasons": instance.reject})

    def test_submit_rechecks_the_recorded_hash(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            wf_dir = root / "comfy_assets" / "workflows"
            wf_dir.mkdir(parents=True)
            (wf_dir / "qwen_image_auto_api.json").write_bytes(WORKFLOW_FILE.read_bytes())
            deploy = _Deploy(_record(hashes={"qwen_image_auto_api.json": WORKFLOW_SHA}))
            instance = _Instance()
            service = _service(deploy, instance, root)
            params = _defaults(service)
            # The bundled workflow changes after the page loaded the schema (e.g. a pull).
            (wf_dir / "qwen_image_auto_api.json").write_text(render_changed(), encoding="utf-8")
            with self.assertRaises(ApiError) as ctx:
                service.submit("m1", "qwen-image-2.1-uc", "tab-1", params)
            self.assertEqual((ctx.exception.code, ctx.exception.message), (ErrorCode.not_offered, WORKFLOW_UPDATED))
            self.assertEqual(instance.submitted, [])

    def test_job_list_excludes_self_tests_and_carries_ready_media_urls(self) -> None:
        deploy = _Deploy(_record(hashes={}))
        instance = _Instance()
        instance.jobs = [
            {"id": "j4", "status": "pending", "priority": 12, "create_time": 1700000004000},
            {"id": "s1", "status": "pending", "priority": 11, "workflow_id": "consolesmoke_0a1b2c3d"},
            {"id": "j3", "status": "in_progress", "priority": 10, "workflow_id": "user"},
            {"id": "j2", "status": "failed", "execution_error": {"exception_message": "CUDA out of memory"}},
            {
                "id": "j1", "status": "completed", "execution_start_time": 1700000005000, "execution_end_time": 1700000009500,
                "preview_output": {"filename": "QwenImage/t2i_00001_.png", "subfolder": "", "type": "output"},
            },
            {"id": "s0", "status": "completed", "preview_output": {"filename": "agentsmoke_ab12cd34_00001_.png"}},
        ]
        jobs = _service(deploy, instance).jobs("m1", "qwen-image-2.1-uc").jobs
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

    def test_media_kind_and_upstream_errors(self) -> None:
        self.assertEqual(
            [media_kind(n) for n in ("a.PNG", "b.mp4", "c.flac", "d.glb", "e")],
            ["image", "video", "audio", "other", "other"],
        )
        self.assertEqual(job_views([{"id": "x", "status": "completed"}], lambda r: "")[0].media, None)
        deploy = _Deploy(_record(hashes={}))
        instance = _Instance()

        def unreachable(*_a: Any, **_k: Any) -> Any:
            raise ComfyApiError("connection refused")

        instance.list_jobs = unreachable  # type: ignore[method-assign]
        with self.assertRaises(ApiError) as ctx:
            _service(deploy, instance).jobs("m1", "qwen-image-2.1-uc")
        self.assertEqual(ctx.exception.code, ErrorCode.upstream)

        def busy(*_a: Any, **_k: Any) -> Any:
            raise InstanceTimeout("实例 15 秒内未应答（GET /api/jobs）")

        instance.list_jobs = busy  # type: ignore[method-assign]
        with self.assertRaises(ApiError) as ctx:
            _service(deploy, instance).jobs("m1", "qwen-image-2.1-uc")
        self.assertEqual((ctx.exception.code, ctx.exception.status), (ErrorCode.upstream_timeout, 504))
        self.assertEqual(ctx.exception.message, "读取实例任务列表失败：实例 15 秒内未应答（GET /api/jobs）")


def render_changed() -> str:
    doc = build_qwen_image_workflow.build()
    doc["sample"]["_meta"]["title"] = "changed after deploy"
    return json.dumps(doc, ensure_ascii=False, indent=1) + "\n"


if __name__ == "__main__":
    unittest.main()
