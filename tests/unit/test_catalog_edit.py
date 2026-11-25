"""Business tests for manager/catalog_edit.py: check, save (resolve before the lock), delete, the
catalog view's usage and actions, options, and model detail."""

from __future__ import annotations

import copy
import json
import socket
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from manager.accounts import AccountManager
from manager.catalog import CatalogStore
from manager.catalog_doc import render
from manager.catalog_edit import CHANGED_MESSAGE, CatalogEditor
from manager.colab_lib import CcuSnapshot
from manager.contract import ApiError, ErrorCode, PresetDraft, PresetMachineDraft
from manager.deploy import DeployManager
from manager.hf_resolve import FileMeta, ResolveError
from manager.oauth import OAuthManager
from manager.presets import PresetManager
from manager.ssh_link import SshLink
from manager.store import JsonStore
from tests.fixtures.catalog import PROJECT_ROOT, load_real_catalog_dict, write_catalog_copy
from tests.fixtures.fakes import FakeClock, FakeRunner, make_test_config

COMMIT = "c" * 40
VAE_PATH = "vae/qwen_image_2.1_vae_bf16.safetensors"


class _FakeResolver:
    """HuggingFace stand-in: a file resolves to COMMIT unless listed as failing."""

    def __init__(self, *, connect: bool = False) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.failing: dict[str, ResolveError] = {}
        self._connect = connect

    def _maybe_connect(self) -> None:
        if self._connect:  # reaches for the network as the real resolver does (offline in tests)
            try:
                socket.create_connection(("huggingface.co", 443), timeout=1)
            except OSError:
                pass

    def file(self, repo: str, path: str, revision: str | None) -> FileMeta:
        self.calls.append(("file", repo, path, revision or ""))
        self._maybe_connect()
        if path in self.failing:
            raise self.failing[path]
        return FileMeta(commit=revision if revision and len(revision) == 40 else COMMIT, size=1000 + len(path), sha256="d" * 64)

    def revision(self, repo: str, revision: str | None) -> str:
        self.calls.append(("revision", repo, revision or ""))
        self._maybe_connect()
        return COMMIT


class _Env:
    def __init__(self, td: Path, *, resolver: _FakeResolver | None = None, mutate: Any = None) -> None:
        self.cfg = make_test_config(td)
        self.path = write_catalog_copy(td / "models.json", mutate)
        self.store = CatalogStore(self.path, PROJECT_ROOT)
        self.store.reload()
        self.state = JsonStore(self.cfg.state_path, dict)
        clock = FakeClock()
        self.accounts = AccountManager(self.cfg, self.state, OAuthManager(clock_fn=clock.monotonic), clock_fn=clock.now)
        self.presets = PresetManager(self.state)
        self.deploy = DeployManager(
            config=self.cfg, store=self.state, catalog_store=self.store, accounts=self.accounts,
            presets=self.presets, ssh=SshLink(FakeRunner()), clock_fn=clock.now,
            list_fn=lambda _p: [], unassign_fn=lambda _p, _e: None, spawn_workers=False,
        )
        self.resolver = resolver or _FakeResolver()
        self.editor = CatalogEditor(
            store=self.store, writer=self.deploy, presets=self.presets, resolver=self.resolver, project_root=PROJECT_ROOT
        )

    def text(self) -> str:
        return self.path.read_text(encoding="utf-8")

    def start_machine_with(self, model_id: str) -> None:
        cred = self.cfg.account_cred_path("a1@example.test")
        cred.parent.mkdir(parents=True, exist_ok=True)
        cred.write_text('{"type": "authorized_user"}', encoding="utf-8")
        self.state.update(lambda d: d.setdefault("accounts", {}).__setitem__("a1@example.test", {"email": "a1@example.test", "threshold": 1.0, "action": "remind"}))
        self.accounts.record_facts("a1@example.test", ccu=CcuSnapshot(100.0, 0.0, 0, ("G4",), ()), assignments=[])
        pid = self.presets.create(
            PresetDraft(name="在用", idle_minutes=30, machines=[PresetMachineDraft(account="a1@example.test", gpu="G4", models=[model_id])])
        )
        self.deploy.start_preset(pid)


def _image_draft(**files_override: Any) -> dict[str, Any]:
    """A new image model whose rows are typed, not pinned (as a user adds one)."""
    return {
        "id": "new-image",
        "name": "新图像模型",
        "kind": "image",
        "engine": "comfyui",
        "served_name": "new-image",
        "vram_gib": 40,
        "disk_gib": 20,
        "comfyui": {
            "runtime": "comfyui-cu130",
            "max_run_minutes": 60,
            "files": [
                {"role": "unet", "repo": "org/unet", "path": "split/unet.safetensors", "folder": "diffusion_models"},
                {"role": "vae", "repo": "Comfy-Org/Qwen-Image-2.1", "path": VAE_PATH, "folder": "vae"},
            ],
            "smoke": {
                "timeout_s": 300,
                "graph": {
                    "u": {"class_type": "UNETLoader", "inputs": {"unet_name": "unet.safetensors"}},
                    "v": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"}},
                    "s": {"class_type": "SaveImage", "inputs": {"images": ["v", 0], "filename_prefix": ""}},
                },
            },
            **files_override,
        },
    }


def _pinned(check_files: list[Any], draft: dict[str, Any]) -> dict[str, Any]:
    """What the page sends to save: the draft with the commits check returned."""
    out = copy.deepcopy(draft)
    for f in check_files:
        out["comfyui"]["files"][f.index]["revision"] = f.revision
    return out


class TestCatalogEdit(unittest.TestCase):
    def test_check_resolves_rows_and_reports_every_reason_at_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.resolver.failing["split/unet.safetensors"] = ResolveError("429 Too Many Requests", retryable=True)
            draft = _image_draft()
            draft["comfyui"]["files"].append({"role": "lora", "repo": "", "path": None, "folder": "loras"})
            draft["vram_gib"] = None
            res = env.editor.check(draft, None)
        self.assertFalse(res.ok)
        self.assertEqual([f.index for f in res.files], [1])
        vae = res.files[0]
        self.assertEqual((vae.revision, vae.target, vae.sha256), (COMMIT, "vae/qwen_image_2.1_vae_bf16.safetensors", "d" * 64))
        self.assertEqual(res.total_bytes, vae.bytes)
        by_index = {r.file_index: r for r in res.reasons if r.file_index is not None}
        self.assertTrue(by_index[0].retryable)
        self.assertIn("429", by_index[0].message)
        self.assertIn("缺少 repo、path", by_index[2].message)
        messages = " | ".join(r.message for r in res.reasons)
        self.assertIn("vram_gib", messages)  # an empty required field is a reason, not a 400
        self.assertIn("unet_name='unet.safetensors'", messages)  # its row did not resolve, so no target
        self.assertEqual(res.fingerprint, env.store.fingerprint)

    def test_save_writes_only_the_new_entry_and_reloads(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            before = env.text()
            draft = _image_draft()
            checked = env.editor.check(draft, None)
            self.assertTrue(checked.ok, checked.reasons)
            view = env.editor.create(_pinned(checked.files, draft), checked.fingerprint)
            self.assertIn("new-image", [m.id for m in view.models])
            self.assertEqual(view.fingerprint, env.store.fingerprint)
            data = json.loads(env.text())
            self.assertEqual(env.text(), render(data))
            self.assertEqual(json.loads(before)["models"], data["models"][:-1])
            stored = data["models"][-1]
            self.assertEqual(stored["engine_args"]["files"][0]["target"], "diffusion_models/unet.safetensors")
            self.assertEqual(list(stored["engine_args"]), ["runtime", "max_run_minutes", "files", "smoke"])
            self.assertIn("new-image", env.store.last_good.models)

    def test_save_requires_pinned_commits_and_resolves_them_before_the_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            draft = _image_draft()
            with self.assertRaises(ApiError) as ctx:
                env.editor.create(draft, env.store.fingerprint)  # never checked
            self.assertEqual(ctx.exception.code, ErrorCode.catalog_invalid)
            self.assertEqual({r["file_index"] for r in ctx.exception.details["reasons"]}, {0, 1})

    def test_fingerprint_drift_blocks_save_and_delete(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            draft = _image_draft()
            checked = env.editor.check(draft, None)
            env.path.write_text(env.text() + "\n", encoding="utf-8")  # changed by hand after the check
            for call in (
                lambda: env.editor.create(_pinned(checked.files, draft), checked.fingerprint),
                lambda: env.editor.delete("qwen3-8b-fp8", checked.fingerprint),
            ):
                with self.assertRaises(ApiError) as ctx:
                    call()
                self.assertEqual((ctx.exception.code, ctx.exception.message), (ErrorCode.catalog_changed, CHANGED_MESSAGE))
            self.assertNotIn("new-image", env.text())

    def test_model_in_use_cannot_be_edited_or_deleted_even_when_a_launch_races(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            detail = env.editor.model_detail("qwen3-8b-fp8")
            draft = detail.draft.model_dump(mode="json")
            draft["note"] = "改备注"
            fingerprint = env.store.fingerprint
            env.start_machine_with("qwen3-8b-fp8")  # a launch between check and save
            view = env.editor.catalog_view()
            model = {m.id: m for m in view.models}["qwen3-8b-fp8"]
            self.assertEqual(model.usage.machines, ["机器 1 · G4 · a***"])  # as the gateway tab labels it
            self.assertEqual([p.name for p in model.usage.presets], ["在用"])
            self.assertFalse(model.edit.allowed)
            self.assertIn("机器 1 · G4 · a***", model.edit.reason)
            for call in (
                lambda: env.editor.update("qwen3-8b-fp8", draft, fingerprint),
                lambda: env.editor.delete("qwen3-8b-fp8", fingerprint),
            ):
                with self.assertRaises(ApiError) as ctx:
                    call()
                self.assertEqual(ctx.exception.code, ErrorCode.model_in_use)
            self.assertNotIn("改备注", env.text())

    def test_load_error_refuses_writes_and_last_model_cannot_be_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            env.path.write_text(env.text().replace('"disk_gib": 10,', '"disk_gib": -1,', 1), encoding="utf-8")
            env.store.reload()
            self.assertTrue(env.store.has_error)
            with self.assertRaises(ApiError) as ctx:
                env.editor.delete("qwen3-8b-fp8", env.store.fingerprint)
            self.assertEqual(ctx.exception.code, ErrorCode.catalog_unavailable)
            model = env.editor.catalog_view().models[0]
            self.assertFalse(model.edit.allowed)
            self.assertIn("models.json 读取失败", model.edit.reason)

        def only_one(d: dict[str, Any]) -> None:
            d["models"] = [m for m in d["models"] if m["id"] == "qwen3-8b-fp8"]
            d["engines"].pop("comfyui")

        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), mutate=only_one)
            self.assertFalse(env.editor.catalog_view().models[0].delete.allowed)
            with self.assertRaises(ApiError) as ctx:
                env.editor.delete("qwen3-8b-fp8", env.store.fingerprint)
            self.assertEqual(ctx.exception.code, ErrorCode.catalog_invalid)
            self.assertIn("缺少非空 models 列表", ctx.exception.details["reasons"][0]["message"])

    def test_edit_unchanged_round_trips_byte_for_byte_offline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            before = env.text()
            for model_id in [m["id"] for m in load_real_catalog_dict()["models"]]:
                with self.subTest(model=model_id):
                    detail = env.editor.model_detail(model_id)
                    draft = detail.draft.model_dump(mode="json")
                    self.assertTrue(env.editor.check(draft, model_id).ok)
                    env.editor.update(model_id, draft, env.store.fingerprint)
                    self.assertEqual(env.text(), before)
            self.assertEqual(env.resolver.calls, [])  # stored commits are reused, no network

    def test_conversion_source_row_is_locked(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            detail = env.editor.model_detail("qwen-image-2.1-uc")
            self.assertEqual(detail.locked_file_indexes, [0])
            self.assertEqual(detail.convert[0].source, "unet_gguf")
            draft = detail.draft.model_dump(mode="json")
            changed = copy.deepcopy(draft)
            changed["comfyui"]["files"][0]["path"] = "other.gguf"
            removed = copy.deepcopy(draft)
            del removed["comfyui"]["files"][0]
            for bad, expect in ((changed, "不能修改"), (removed, "不能删除")):
                res = env.editor.check(bad, "qwen-image-2.1-uc")
                self.assertTrue(any(expect in r.message for r in res.reasons), res.reasons)
                with self.assertRaises(ApiError) as ctx:
                    env.editor.update("qwen-image-2.1-uc", bad, env.store.fingerprint)
                self.assertEqual(ctx.exception.code, ErrorCode.catalog_invalid)
            renamed = copy.deepcopy(draft)
            renamed["id"] = "renamed"
            self.assertTrue(any("ID 创建后不能修改" in r.message for r in env.editor.check(renamed, "qwen-image-2.1-uc").reasons))

    def test_vllm_revision_is_resolved_to_a_commit_at_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td))
            draft = env.editor.model_detail("qwen3-8b-fp8").draft.model_dump(mode="json")
            draft.update(id="qwen3-8b-main", served_name="qwen3-8b-main")
            draft["vllm"]["revision"] = "main"
            res = env.editor.check(draft, None)
            self.assertTrue(res.ok, res.reasons)
            self.assertEqual(res.vllm_revision.revision, COMMIT)
            with self.assertRaises(ApiError) as ctx:
                env.editor.create(draft, res.fingerprint)  # the branch name itself is never saved
            self.assertEqual(ctx.exception.code, ErrorCode.catalog_invalid)
            draft["vllm"]["revision"] = res.vllm_revision.revision
            env.editor.create(draft, res.fingerprint)
            self.assertEqual(json.loads(env.text())["models"][-1]["revision"], COMMIT)

    def test_options_list_runtimes_assets_and_folders(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            options = _Env(Path(td)).editor.options()
        self.assertEqual([r.name for r in options.runtimes], ["comfyui-cu130"])
        self.assertEqual(sorted(options.runtimes[0].used_by), ["minimax-h3", "qwen-image-2.1-uc"])
        self.assertIn("colab_routers", options.custom_nodes)
        workflows = {w.name: w.entry_class for w in options.workflows}
        self.assertEqual(workflows["qwen_image_auto_api.json"], "QwenImageRouter")
        self.assertEqual(workflows["h3_auto_api.json"], "H3AutoRouter")
        self.assertIn("diffusion_models", options.target_folders)

    def test_no_network_call_while_the_launch_lock_is_held(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            env = _Env(Path(td), resolver=_FakeResolver(connect=True))
            draft = _image_draft()
            lock_held = threading.Event()
            attempts: list[tuple[str, bool]] = []
            real_write = env.deploy.run_catalog_write

            def marked_write(fn: Any) -> Any:
                def inside(in_use: Any) -> Any:
                    lock_held.set()
                    try:
                        return fn(in_use)
                    finally:
                        lock_held.clear()

                return real_write(inside)

            def blocked(name: str) -> Any:
                def call(*_args: Any, **_kwargs: Any) -> Any:
                    attempts.append((name, lock_held.is_set()))
                    raise OSError(f"offline test: {name}")

                return call

            with (
                mock.patch.object(env.deploy, "run_catalog_write", marked_write),
                mock.patch("socket.socket.connect", blocked("socket.connect")),
                mock.patch("socket.create_connection", blocked("socket.create_connection")),
                mock.patch("urllib.request.urlopen", blocked("urlopen")),
            ):
                checked = env.editor.check(draft, None)
                attempts.clear()
                env.editor.create(_pinned(checked.files, draft), checked.fingerprint)
            self.assertIn("new-image", env.text())
            self.assertTrue(attempts)  # save did resolve (and reach for the network) ...
            self.assertEqual([a for a in attempts if a[1]], [])  # ... but never while the lock was held


if __name__ == "__main__":
    unittest.main()
