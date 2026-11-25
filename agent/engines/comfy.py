"""ComfyUI VM engine (stdlib only, Decision #13 fixed shared paths & reuse-first)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from agent.convert import (
    ConvertError,
    compute_file_sha256,
    convert_gguf_bf16_to_safetensors,
    file_matches_verified,
    sha256_marker_path,
    write_sha256_marker,
)
from agent.engines import DeterministicFailure, Engine, register_engine
from agent.engines.comfy_assets import (
    argv_has_flag_value,
    check_started_assets_match,
    compute_custom_nodes_digest,
    parse_compute_backend,
    prepare_smoke_graph,
    read_proc_cmdline,
    read_reusable_smoke_backend,
    sync_custom_nodes,
    sync_workflows,
    terminate_verified_comfy_process,
    validate_smoke_media_bytes,
    write_smoke_marker,
    write_started_assets_marker,
)
from agent.plan import InstancePlan
from agent.protocol import (
    AGENT_DIR,
    COMFY_IO_ROOT,
    COMFY_MODELS_ROOT,
    COMFY_RUNTIME_ROOT,
    comfy_input_dir,
    comfy_io_dir,
    comfy_output_dir,
    comfy_temp_dir,
    comfy_user_dir,
    is_smoke_job,
    job_media_output,
    smoke_prompt_body,
)

_CUDA_CHECK_SCRIPT = (
    "import sys, torch\n"
    "ok = bool(torch.cuda.is_available() and torch.cuda.device_count() >= 1)\n"
    "print(f'cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}')\n"
    "sys.exit(0 if ok else 1)\n"
)


def _normalize_repo_url(repo: str) -> str:
    stripped = repo.strip()
    if stripped.startswith(("https://", "http://", "git@", "/")):
        return stripped
    return f"https://github.com/{stripped}.git"


def _default_cuda_check(venv_python: Path) -> tuple[bool, str]:
    proc = subprocess.run(
        [str(venv_python), "-c", _CUDA_CHECK_SCRIPT],
        capture_output=True,
        text=True,
        check=False,
    )
    detail = (proc.stdout + "\n" + proc.stderr).strip()
    return proc.returncode == 0, detail


def _default_git_head(repo_dir: Path) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise DeterministicFailure(
            f"无法核对 ComfyUI 提交哈希（code {proc.returncode}）：{(proc.stderr or proc.stdout).strip()}"
        )
    return proc.stdout.strip()


def _runtime_spec_from_entry(entry: dict[str, Any]) -> dict[str, Any]:
    args = entry["engine_args"]
    comfy = args["comfyui"]
    torch_cfg = args["torch"]
    return {
        "repo": _normalize_repo_url(str(comfy["repo"])),
        "ref": str(comfy["ref"]),
        "python": str(args["python"]),
        "torch": {
            "index": str(torch_cfg["index"]),
            "packages": list(torch_cfg["packages"]),
        },
        "extra_packages": list(args.get("extra_packages", [])),
    }


@register_engine
class ComfyEngine(Engine):
    name = "comfyui"

    def __init__(
        self,
        *,
        models_root: Path = Path(COMFY_MODELS_ROOT),
        runtime_root: Path = Path(COMFY_RUNTIME_ROOT),
        io_root: Path = Path(COMFY_IO_ROOT),
        bundle_root: Path = Path(AGENT_DIR),
        which_fn: Callable[[str], str | None] = shutil.which,
        urlopen_fn: Callable[..., Any] = urllib.request.urlopen,
        clock_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        convert_fn: Callable[..., tuple[int, str]] = convert_gguf_bf16_to_safetensors,
        cuda_check_fn: Callable[[Path], tuple[bool, str]] = _default_cuda_check,
        git_head_fn: Callable[[Path], str] = _default_git_head,
        read_proc_cmdline_fn: Callable[[int], list[str] | None] = read_proc_cmdline,
        kill_pid_fn: Callable[[int, int], None] = os.kill,
    ) -> None:
        self.models_root = Path(models_root)
        self.runtime_root = Path(runtime_root)
        self.io_root = Path(io_root)
        self.bundle_root = Path(bundle_root)
        self._which_fn = which_fn
        self._urlopen_fn = urlopen_fn
        self._clock_fn = clock_fn
        self._sleep_fn = sleep_fn
        self._convert_fn = convert_fn
        self._cuda_check_fn = cuda_check_fn
        self._git_head_fn = git_head_fn
        self._read_proc_cmdline_fn = read_proc_cmdline_fn
        self._kill_pid_fn = kill_pid_fn

        self._log_paths: dict[str, Path] = {}
        self._compute_backends: dict[str, str | None] = {}
        self._job_first_seen: dict[str, dict[str, float]] = {}

    def _sync_custom_nodes_or_fail(
        self, instances: list[InstancePlan], log_fn: Callable[[str], None]
    ) -> None:
        try:
            sync_custom_nodes(instances, self.bundle_root, self.comfy_dir, log_fn)
        except Exception as exc:  # noqa: BLE001
            raise DeterministicFailure(f"同步 custom_nodes 失败：{exc}") from exc

    def _custom_nodes_digest_or_fail(self, inst: InstancePlan) -> str:
        try:
            return compute_custom_nodes_digest(inst.entry, self.bundle_root)
        except Exception as exc:  # noqa: BLE001
            raise DeterministicFailure(f"计算 custom_nodes 摘要失败：{exc}") from exc

    def _sync_workflows_or_fail(
        self, inst: InstancePlan, user_dir: Path, log_fn: Callable[[str], None]
    ) -> None:
        try:
            sync_workflows(inst, self.bundle_root, user_dir, log_fn)
        except Exception as exc:  # noqa: BLE001
            raise DeterministicFailure(f"同步 workflows 失败：{exc}") from exc

    @property
    def venv_dir(self) -> Path:
        return self.runtime_root / "venv"

    @property
    def venv_python(self) -> Path:
        return self.venv_dir / "bin" / "python"

    @property
    def comfy_dir(self) -> Path:
        return self.runtime_root / "ComfyUI"

    @property
    def install_marker(self) -> Path:
        return self.runtime_root / "install.json"

    def _dep_id(self, inst: InstancePlan) -> str:
        dep = inst.deployment_id.strip()
        if not dep:
            raise DeterministicFailure(f"实例 {inst.entry_id} 缺少 deployment_id，无法隔离 ComfyUI 目录")
        return dep

    def io_dirs(self, inst: InstancePlan) -> dict[str, Path]:
        dep = self._dep_id(inst)
        root_str = str(self.io_root)
        return {
            "base": Path(comfy_io_dir(dep, inst.entry_id, root=root_str)),
            "user": Path(comfy_user_dir(dep, inst.entry_id, root=root_str)),
            "input": Path(comfy_input_dir(dep, inst.entry_id, root=root_str)),
            "output": Path(comfy_output_dir(dep, inst.entry_id, root=root_str)),
            "temp": Path(comfy_temp_dir(dep, inst.entry_id, root=root_str)),
        }

    def steps(self, instances: list[InstancePlan]) -> list[dict[str, Any]]:
        result = [{"key": "install:comfyui", "state": "pending", "progress": None}]
        for inst in instances:
            result.append(
                {"key": f"download:{inst.entry_id}", "state": "pending", "progress": None}
            )
        for inst in instances:
            if inst.entry.get("engine_args", {}).get("convert"):
                result.append(
                    {"key": f"convert:{inst.entry_id}", "state": "pending", "progress": None}
                )
        for inst in instances:
            result.append(
                {"key": f"start:{inst.entry_id}", "state": "pending", "progress": None}
            )
        for inst in instances:
            if inst.entry.get("engine_args", {}).get("smoke"):
                result.append(
                    {"key": f"smoke:{inst.entry_id}", "state": "pending", "progress": None}
                )
        return result

    def install(
        self, run_fn: Callable[..., None], log_fn: Callable[[str], None]
    ) -> None:
        raise DeterministicFailure("ComfyEngine.install 必须通过 install_for(instances, ...) 调用")

    def install_for(
        self,
        instances: list[InstancePlan],
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
    ) -> None:
        if not instances:
            return
        spec = _runtime_spec_from_entry(instances[0].entry)
        for inst in instances[1:]:
            other = _runtime_spec_from_entry(inst.entry)
            if other != spec:
                raise DeterministicFailure(
                    f"同机多个 ComfyUI 实例的运行时配置不一致（{instances[0].entry_id} vs {inst.entry_id}）"
                )

        # Decision #13: reuse fixed shared /content/comfy-runtime if spec + CUDA still valid.
        if (
            self.install_marker.is_file()
            and self.venv_python.is_file()
            and (self.comfy_dir / "main.py").is_file()
        ):
            try:
                existing = json.loads(self.install_marker.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                existing = None
            if existing == spec:
                cuda_ok, detail = self._cuda_check_fn(self.venv_python)
                if cuda_ok:
                    self._sync_custom_nodes_or_fail(instances, log_fn)
                    log_fn(f"复用固定共享 ComfyUI 运行时 {self.runtime_root}（ref={spec['ref'][:12]}），跳过重装")
                    if progress_fn:
                        progress_fn("复用共享运行时")
                    return
                raise DeterministicFailure(f"已安装 ComfyUI 运行时但 CUDA 不可用：{detail}")

        self.runtime_root.mkdir(parents=True, exist_ok=True)
        if not self._which_fn("uv"):
            log_fn("安装 uv")
            run_fn(["pip", "install", "-q", "-U", "uv"])

        if progress_fn:
            progress_fn(f"创建 Python {spec['python']} 环境")
        log_fn(f"创建共享 ComfyUI venv（Python {spec['python']}）-> {self.venv_dir}")
        run_fn(["uv", "venv", "--python", spec["python"], "--clear", str(self.venv_dir)])

        if progress_fn:
            progress_fn(f"拉取 ComfyUI@{spec['ref'][:12]}")
        log_fn(f"浅拉 ComfyUI {spec['repo']}@{spec['ref']}")
        self.comfy_dir.mkdir(parents=True, exist_ok=True)
        run_fn(["git", "init", str(self.comfy_dir)])
        run_fn(["git", "-C", str(self.comfy_dir), "fetch", "--depth", "1", spec["repo"], spec["ref"]])
        run_fn(["git", "-C", str(self.comfy_dir), "checkout", "--detach", "FETCH_HEAD"])
        head = self._git_head_fn(self.comfy_dir)
        if head != spec["ref"]:
            raise DeterministicFailure(
                f"ComfyUI 提交核对失败：期望 {spec['ref']}，实际 {head}"
            )

        if progress_fn:
            progress_fn("安装 PyTorch 与依赖")
        torch_cfg = spec["torch"]
        log_fn(f"安装 PyTorch 栈（index={torch_cfg['index']}）")
        run_fn(
            [
                "uv",
                "pip",
                "install",
                "--python",
                str(self.venv_python),
                "-q",
                "--index-url",
                torch_cfg["index"],
                *torch_cfg["packages"],
            ]
        )

        req_cmd = [
            "uv",
            "pip",
            "install",
            "--python",
            str(self.venv_python),
            "-q",
            "--extra-index-url",
            torch_cfg["index"],
            *torch_cfg["packages"],
        ]
        req_file = self.comfy_dir / "requirements.txt"
        has_extra = False
        if req_file.is_file():
            req_cmd.extend(["-r", str(req_file)])
            has_extra = True
        if spec["extra_packages"]:
            req_cmd.extend(spec["extra_packages"])
            has_extra = True
        if has_extra:
            log_fn("安装 ComfyUI requirements 与扩展包")
            run_fn(req_cmd)

        cuda_ok, detail = self._cuda_check_fn(self.venv_python)
        if not cuda_ok:
            raise DeterministicFailure(f"ComfyUI 栈安装完成但 CUDA 不可用：{detail}")

        tmp = self.install_marker.with_name(f"{self.install_marker.name}.tmp")
        tmp.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.install_marker)
        self._sync_custom_nodes_or_fail(instances, log_fn)

    def download(
        self,
        inst: InstancePlan,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
    ) -> Path:
        return self.download_for(inst, run_fn, log_fn)

    def _hf_executable(self) -> str:
        venv_hf = self.venv_dir / "bin" / "hf"
        if venv_hf.is_file():
            return str(venv_hf)
        found = self._which_fn("hf")
        return found or str(venv_hf)

    def download_for(
        self,
        inst: InstancePlan,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
    ) -> Path:
        args = inst.entry["engine_args"]
        files: list[dict[str, Any]] = list(args["files"])
        converts: list[dict[str, Any]] = list(args.get("convert", []))
        self.models_root.mkdir(parents=True, exist_ok=True)

        # Decision #13: if converted target already exists & verified, skip source GGUF download too.
        skip_roles: set[str] = set()
        for citem in converts:
            conv_target = self.models_root / citem["target"]
            ok, _, _ = file_matches_verified(
                conv_target,
                expected_bytes=int(citem["bytes"]),
                expected_sha256=str(citem["sha256"]),
            )
            if ok:
                skip_roles.add(str(citem["source"]))
                log_fn(
                    f"复用已校验转换产物 {citem['target']}，跳过源权重 {citem['source']} 下载与转换"
                )

        total_bytes = sum(int(f["bytes"]) for f in files)
        done_bytes = 0
        hf_bin = self._hf_executable()

        for idx, fitem in enumerate(files, start=1):
            role = str(fitem["role"])
            f_bytes = int(fitem["bytes"])
            f_sha = str(fitem["sha256"]).lower()
            dest = self.models_root / str(fitem["target"])

            if role in skip_roles:
                done_bytes += f_bytes
                if progress_fn:
                    progress_fn(
                        f"第 {idx}/{len(files)} 份（已转换跳过）· {done_bytes / (1024**3):.1f}/{total_bytes / (1024**3):.1f} GiB"
                    )
                continue

            ok, _, _ = file_matches_verified(
                dest, expected_bytes=f_bytes, expected_sha256=f_sha
            )
            if ok:
                done_bytes += f_bytes
                log_fn(f"复用固定共享权重 [{idx}/{len(files)}] {fitem['target']}，跳过下载")
                if progress_fn:
                    progress_fn(
                        f"第 {idx}/{len(files)} 份（缓存复用）· {done_bytes / (1024**3):.1f}/{total_bytes / (1024**3):.1f} GiB"
                    )
                continue

            if progress_fn:
                progress_fn(
                    f"下载第 {idx}/{len(files)} 份 {role} · {done_bytes / (1024**3):.1f}/{total_bytes / (1024**3):.1f} GiB"
                )

            verified = False
            last_err = ""
            for attempt in (1, 2):
                stage_dir = self.models_root / ".hf_dl" / f"{inst.entry_id}_{role}"
                if attempt > 1 and stage_dir.exists():
                    shutil.rmtree(stage_dir, ignore_errors=True)
                stage_dir.mkdir(parents=True, exist_ok=True)
                log_fn(
                    f"下载权重 [{idx}/{len(files)}] {fitem['repo']}@{str(fitem['revision'])[:12]}:{fitem['path']}（第 {attempt} 次）"
                )
                run_fn(
                    [
                        hf_bin,
                        "download",
                        str(fitem["repo"]),
                        str(fitem["path"]),
                        "--revision",
                        str(fitem["revision"]),
                        "--local-dir",
                        str(stage_dir),
                    ],
                    env_extra={"HF_HUB_DISABLE_PROGRESS_BARS": "1"},
                )
                staged = stage_dir / str(fitem["path"])
                if not staged.is_file():
                    last_err = f"下载后未找到目标文件 {staged}"
                    shutil.rmtree(stage_dir, ignore_errors=True)
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged, dest)
                shutil.rmtree(stage_dir, ignore_errors=True)
                actual_bytes, actual_sha = compute_file_sha256(dest)
                if actual_bytes == f_bytes and actual_sha == f_sha:
                    write_sha256_marker(dest, size=actual_bytes, sha256=actual_sha)
                    verified = True
                    break
                last_err = (
                    f"校验不匹配（bytes {actual_bytes}/{f_bytes}, sha256 {actual_sha[:12]}/{f_sha[:12]}）"
                )
                log_fn(f"权重 {fitem['target']} {last_err}，准备重试")
                dest.unlink(missing_ok=True)
                sha256_marker_path(dest).unlink(missing_ok=True)

            if not verified:
                raise DeterministicFailure(f"权重 {fitem['target']} 下载校验失败：{last_err}")

            done_bytes += f_bytes
            if progress_fn:
                progress_fn(
                    f"已完成 {idx}/{len(files)} 份 · {done_bytes / (1024**3):.1f}/{total_bytes / (1024**3):.1f} GiB"
                )

        return self.models_root

    def convert(
        self,
        inst: InstancePlan,
        model_dir: Path,
        run_fn: Callable[..., None],
        log_fn: Callable[[str], None],
        progress_fn: Callable[[str | None], None] | None = None,
    ) -> None:
        del run_fn
        args = inst.entry["engine_args"]
        converts = list(args.get("convert", []))
        if not converts:
            return
        files_by_role = {str(f["role"]): f for f in args["files"]}
        for citem in converts:
            src_rel = str(files_by_role[str(citem["source"])]["target"])
            src_path = model_dir / src_rel
            dst_path = model_dir / str(citem["target"])
            log_fn(f"检查/转换权重 {src_rel} -> {citem['target']}")
            try:
                self._convert_fn(
                    src_path,
                    dst_path,
                    venv_python=self.venv_python,
                    expected_bytes=int(citem["bytes"]),
                    expected_sha256=str(citem["sha256"]),
                    remove_source=bool(citem.get("remove_source", True)),
                    progress_fn=progress_fn,
                )
            except ConvertError as exc:
                raise DeterministicFailure(f"权重转换失败：{exc}") from exc

    def _fetch_json(self, url: str, *, data: bytes | None = None, timeout: float = 5.0) -> Any:
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(url, data=data, headers=headers)
        try:
            with self._urlopen_fn(req, timeout=timeout) as resp:
                if resp.status != 200:
                    snippet = resp.read()[:512].decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"HTTP {resp.status} from {url}: {snippet}")
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            try:
                snippet = exc.read(512).decode("utf-8", errors="replace").strip()
            except Exception:  # noqa: BLE001
                snippet = str(exc.reason)
            raise RuntimeError(f"HTTP {exc.code} from {url}: {snippet}") from exc

    def is_healthy(self, inst: InstancePlan) -> bool:
        try:
            with self._urlopen_fn(
                f"http://127.0.0.1:{inst.port}/system_stats", timeout=3
            ) as resp:
                return resp.status == 200
        except OSError:
            return False

    def can_reuse(
        self,
        inst: InstancePlan,
        log_fn: Callable[[str], None] = lambda _m: None,
    ) -> bool:
        try:
            with self._urlopen_fn(
                f"http://127.0.0.1:{inst.port}/system_stats", timeout=3
            ) as resp:
                if resp.status != 200:
                    return False
                stats = json.loads(resp.read().decode("utf-8", errors="replace"))
        except OSError:
            return False
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"端口 {inst.port} 已有服务响应但无法解析 /system_stats：{exc}"
            ) from exc

        argv = (stats.get("system") or {}).get("argv")
        if not isinstance(argv, list):
            raise RuntimeError(f"端口 {inst.port} 的 /system_stats 缺少 system.argv，拒绝复用")
        argv_str = [str(x) for x in argv]
        dirs = self.io_dirs(inst)
        models_ok = argv_has_flag_value(argv_str, "--models-directory", str(self.models_root))
        user_ok = argv_has_flag_value(argv_str, "--user-directory", str(dirs["user"]))
        if not (models_ok and user_ok):
            raise RuntimeError(
                f"端口 {inst.port} 已被其他 ComfyUI 实例占用（期望 --models-directory={self.models_root}, --user-directory={dirs['user']}）"
            )

        # B-1: verify custom_nodes_digest matches the running ComfyUI process; never silently run stale code.
        expected_digest = self._custom_nodes_digest_or_fail(inst)
        digest_matches, started_pid = check_started_assets_match(
            dirs["base"],
            entry_id=inst.entry_id,
            user_dir=dirs["user"],
            expected_digest=expected_digest,
        )
        if digest_matches:
            self._sync_workflows_or_fail(inst, dirs["user"], log_fn)
            log_fn(f"复用端口 {inst.port} 已运行的健康 ComfyUI 实例：{inst.entry_id}")
            return True

        terminate_verified_comfy_process(
            pid=started_pid,
            expected_user_dir=str(dirs["user"]),
            port=inst.port,
            is_healthy_fn=lambda: self.is_healthy(inst),
            read_cmdline_fn=self._read_proc_cmdline_fn,
            kill_fn=self._kill_pid_fn,
            clock_fn=self._clock_fn,
            sleep_fn=self._sleep_fn,
        )
        (dirs["base"] / ".smoke_ok.json").unlink(missing_ok=True)
        (dirs["base"] / ".started_assets.json").unlink(missing_ok=True)
        log_fn(
            f"custom_nodes 摘要变更，已安全终止旧 ComfyUI 进程 {started_pid} 并清除旧冒烟标记，准备重启与重跑冒烟"
        )
        return False

    def start(
        self,
        inst: InstancePlan,
        model_dir: Path,
        log_path: Path,
        popen_fn: Callable[..., Any],
    ) -> Any:
        dirs = self.io_dirs(inst)
        # B2: ComfyUI cli_args.py:248-266 requires --models-directory & --user-directory to exist.
        model_dir.mkdir(parents=True, exist_ok=True)
        for key in ("base", "user", "input", "output", "temp"):
            dirs[key].mkdir(parents=True, exist_ok=True)

        self._sync_workflows_or_fail(inst, dirs["user"], lambda _m: None)
        expected_digest = self._custom_nodes_digest_or_fail(inst)

        engine_args = inst.entry.get("engine_args", {})
        extra_args = list(engine_args.get("comfyui", {}).get("extra_args", []))
        # Only a model that sets a limit passes one; otherwise ComfyUI keeps its own default.
        upload_limit = (
            ["--max-upload-size", str(engine_args["max_upload_mb"])] if "max_upload_mb" in engine_args else []
        )
        cmd = [
            str(self.venv_python),
            str(self.comfy_dir / "main.py"),
            "--listen",
            "127.0.0.1",
            "--port",
            str(inst.port),
            "--models-directory",
            str(model_dir),
            "--user-directory",
            str(dirs["user"]),
            "--input-directory",
            str(dirs["input"]),
            "--output-directory",
            str(dirs["output"]),
            "--temp-directory",
            str(dirs["temp"]),
            "--disable-auto-launch",
            *upload_limit,
            *extra_args,
        ]
        self._log_paths[inst.entry_id] = Path(log_path)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_fp = open(log_path, "w", encoding="utf-8")
        try:
            proc = popen_fn(
                cmd,
                env=dict(os.environ),
                stdout=log_fp,
                stderr=log_fp,
                start_new_session=True,
            )
        finally:
            log_fp.close()

        write_started_assets_marker(
            dirs["base"],
            pid=getattr(proc, "pid", None),
            entry_id=inst.entry_id,
            user_dir=dirs["user"],
            custom_nodes_digest=expected_digest,
        )
        return proc

    def _refresh_backend_from_log(self, entry_id: str, log_path: Path | None = None) -> str | None:
        lp = log_path or self._log_paths.get(entry_id)
        if lp is not None and lp.is_file():
            try:
                parsed = parse_compute_backend(lp.read_text(encoding="utf-8", errors="replace"))
            except OSError:
                parsed = None
            if parsed is not None:
                self._compute_backends[entry_id] = parsed
        return self._compute_backends.get(entry_id)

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
        del model_dir
        smoke_cfg = inst.entry.get("engine_args", {}).get("smoke")
        if not isinstance(smoke_cfg, dict):
            return

        dirs = self.io_dirs(inst)
        expected_digest = self._custom_nodes_digest_or_fail(inst)
        if reused:
            can_skip, backend = read_reusable_smoke_backend(
                dirs["base"], entry_id=inst.entry_id, expected_digest=expected_digest
            )
            if can_skip:
                if backend is not None:
                    self._compute_backends[inst.entry_id] = backend
                self._refresh_backend_from_log(inst.entry_id, log_path)
                log_fn(f"复用已通过冒烟的 ComfyUI 实例 {inst.entry_id}，跳过重复冒烟")
                return

        prefix = f"agentsmoke_{uuid.uuid4().hex[:8]}"
        try:
            graph = prepare_smoke_graph(smoke_cfg["graph"], kind=inst.kind, prefix=prefix)
        except ValueError as exc:
            raise DeterministicFailure(str(exc)) from exc

        eff_timeout = float(timeout_s) if timeout_s is not None else float(smoke_cfg["timeout_s"])
        deadline = self._clock_fn() + max(1.0, eff_timeout)
        base_url = f"http://127.0.0.1:{inst.port}"

        log_fn(f"提交 ComfyUI 启动冒烟图（prefix={prefix}, timeout={eff_timeout:.0f}s）")
        if progress_fn:
            progress_fn("提交冒烟图")
        try:
            res = self._fetch_json(
                f"{base_url}/prompt",
                data=json.dumps(smoke_prompt_body(graph, prefix)).encode("utf-8"),
                timeout=30.0,
            )
        except Exception as exc:  # noqa: BLE001
            raise DeterministicFailure(f"提交冒烟图失败：{exc}") from exc

        prompt_id = res.get("prompt_id") if isinstance(res, dict) else None
        if not isinstance(prompt_id, str) or not prompt_id:
            raise DeterministicFailure(f"ComfyUI /prompt 未返回有效 prompt_id：{res!r}")

        job_data: dict[str, Any] | None = None
        while True:
            try:
                job = self._fetch_json(f"{base_url}/api/jobs/{prompt_id}", timeout=10.0)
            except Exception as exc:  # noqa: BLE001
                raise DeterministicFailure(f"轮询冒烟任务 {prompt_id} 失败：{exc}") from exc
            jstatus = job.get("status") if isinstance(job, dict) else None
            if jstatus == "completed":
                job_data = job
                break
            if jstatus in ("failed", "cancelled"):
                err_info = job.get("execution_error") or jstatus
                raise DeterministicFailure(f"ComfyUI 冒烟图执行失败：{err_info}")
            if self._clock_fn() >= deadline:
                raise DeterministicFailure(
                    f"ComfyUI 冒烟图超时（>{eff_timeout:.0f}s，job_id={prompt_id}）"
                )
            if progress_fn:
                progress_fn(f"冒烟推理中（{jstatus or 'running'}）")
            self._sleep_fn(1.0)

        out_info = job_media_output(job_data or {})
        if out_info is None:
            raise DeterministicFailure("ComfyUI 冒烟任务完成但未产生媒体输出")

        qs = urllib.parse.urlencode(out_info)
        try:
            with self._urlopen_fn(f"{base_url}/view?{qs}", timeout=15.0) as resp:
                if resp.status != 200:
                    raise DeterministicFailure(f"读取冒烟输出文件失败：HTTP {resp.status}")
                media_bytes = resp.read()
        except DeterministicFailure:
            raise
        except Exception as exc:  # noqa: BLE001
            raise DeterministicFailure(f"读取冒烟输出文件失败：{exc}") from exc

        media_err = validate_smoke_media_bytes(media_bytes, kind=inst.kind)
        if media_err is not None:
            raise DeterministicFailure(media_err)

        backend = self._refresh_backend_from_log(inst.entry_id, log_path)
        log_fn(f"ComfyUI 冒烟通过（{len(media_bytes)} B，compute_backend={backend or 'unknown'}）")

        # Clean up agentsmoke_* artifacts under isolated output directory (both .png and .mp4).
        out_dir = dirs["output"]
        if out_dir.is_dir():
            for child in out_dir.iterdir():
                if child.is_file() and child.name.startswith(prefix):
                    child.unlink(missing_ok=True)

        write_smoke_marker(
            dirs["base"],
            entry_id=inst.entry_id,
            compute_backend=backend,
            custom_nodes_digest=expected_digest,
        )

    def measure(self, inst: InstancePlan) -> dict[str, Any]:
        payload = self._fetch_json(f"http://127.0.0.1:{inst.port}/api/jobs", timeout=5.0)
        jobs = payload.get("jobs") if isinstance(payload, dict) else []
        if not isinstance(jobs, list):
            jobs = []

        running_ids: list[str] = []
        pending = 0
        images_done = 0
        for job in jobs:
            if not isinstance(job, dict):
                continue
            jstatus = job.get("status")
            jid = str(job.get("id") or "")
            if jstatus == "in_progress":
                running_ids.append(jid)
            elif jstatus == "pending":
                pending += 1
            elif jstatus == "completed" and not is_smoke_job(job):
                images_done += 1

        now = self._clock_fn()
        seen_map = self._job_first_seen.setdefault(inst.entry_id, {})
        active_set = set(running_ids)
        for stale in list(seen_map.keys()):
            if stale not in active_set:
                del seen_map[stale]
        for jid in running_ids:
            seen_map.setdefault(jid, now)

        max_run_min = float(inst.entry.get("engine_args", {}).get("max_run_minutes", 60))
        max_run_s = max_run_min * 60.0
        stuck_id: str | None = None
        for jid, first_ts in seen_map.items():
            if (now - first_ts) > max_run_s:
                stuck_id = jid
                break

        backend = self._refresh_backend_from_log(inst.entry_id)
        running = len(running_ids)
        is_video = inst.kind == "video"
        if stuck_id is not None:
            task_label = "视频任务" if is_video else "生图任务"
            err = f"{task_label} {stuck_id} 运行超过 {max_run_min:g} 分钟判定卡死"
            return {
                "busy": False,
                "failed": True,
                "error": err,
                "activity": f"{task_label}超时卡死（>{max_run_min:g}m）",
                "view": {
                    "compute_backend": backend,
                    "images_done": images_done,
                    "running": running,
                    "pending": pending,
                    "stuck": True,
                },
            }

        done_label = f"已出视频 {images_done}" if is_video else f"已出图 {images_done}"
        return {
            "busy": (running > 0) or (pending > 0),
            "activity": f"生成中 {running} | 排队 {pending} | {done_label}",
            "view": {
                "compute_backend": backend,
                "images_done": images_done,
                "running": running,
                "pending": pending,
                "stuck": False,
            },
        }

    def stop(
        self,
        inst: InstancePlan,
        proc: Any,
        log_fn: Callable[[str], None] = lambda _m: None,
    ) -> None:
        super().stop(inst, proc, log_fn)
        # Clean ONLY isolated per-deployment I/O dir; NEVER delete shared models/runtime cache.
        try:
            base = self.io_dirs(inst)["base"]
            if base.exists():
                shutil.rmtree(base, ignore_errors=True)
        except Exception as exc:  # noqa: BLE001
            log_fn(f"清理 ComfyUI 隔离目录失败（已忽略）：{exc}")
