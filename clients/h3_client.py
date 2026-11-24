"""Client for MiniMax H3 served behind the local Colab GPU Manager API Gateway.

Authenticates via `Authorization: Bearer <API Key>` against `/video/<served_name>/*`
(Decision #12). Fetches the server-side `h3_auto_api.json` workflow via `/api/userdata/...`
so model filenames always match the deployed VM.

Usage:
    from clients.h3_client import H3Client

    client = H3Client()  # defaults to http://127.0.0.1:8000/video/minimax-h3 + gateway.key
    res = client.generate("a cat surfing at sunset", seconds=5)
    print(res["files"], res["route"])

CLI:
    python3 clients/h3_client.py --prompt "..." [--image a.png ...] [--out h3_outputs]
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

import requests

DEFAULT_BASE_URL = "http://127.0.0.1:8000/video/minimax-h3"
WORKFLOW_PATH = "workflows%2Fh3_auto_api.json"
ROUTER_FIELDS = (
    "mode",
    "control_type",
    "seconds",
    "aspect_ratio",
    "megapixels",
    "upscale",
    "turbo",
    "sparse_attn",
    "fast_decode",
    "steps",
    "shift",
    "seed",
)


class H3Error(RuntimeError):
    """Raised on gateway/ComfyUI HTTP, auth, workflow, or transfer errors."""


def _default_key_file() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".config")
    return base / "colab-manager" / "gateway.key"


def resolve_api_key(
    api_key: str | None = None,
    *,
    key_file: str | os.PathLike[str] | None = None,
) -> str:
    """Resolve gateway API key: explicit arg -> COLAB_GATEWAY_KEY -> gateway.key file."""
    if api_key is not None and api_key.strip():
        return api_key.strip()
    env_key = os.environ.get("COLAB_GATEWAY_KEY", "").strip()
    if env_key:
        return env_key
    path = Path(key_file) if key_file is not None else _default_key_file()
    if path.is_file():
        file_key = path.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    raise H3Error(
        f"缺少网关 API Key：请传 --api-key、设置 COLAB_GATEWAY_KEY，或确认 {path} 存在且非空"
    )


def _extract_error_detail(resp: requests.Response) -> str:
    try:
        doc = resp.json()
        if isinstance(doc, dict):
            err = doc.get("error")
            if isinstance(err, dict) and err.get("message"):
                return str(err["message"])
            return json.dumps(doc, ensure_ascii=False)[:1000]
    except Exception:  # noqa: BLE001
        pass
    return (resp.text or "").strip()[:1000] or f"HTTP {resp.status_code}"


class H3Client:
    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        key_file: str | os.PathLike[str] | None = None,
        timeout: float = 60.0,
    ) -> None:
        raw_url = base_url if base_url is not None else os.environ.get("COLAB_GATEWAY_URL", DEFAULT_BASE_URL)
        self.base = raw_url.rstrip("/")
        self.api_key = resolve_api_key(api_key, key_file=key_file)
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {self.api_key}"})
        self.timeout = timeout
        self._workflow: dict[str, Any] | None = None

    # ---------------------------------------------------------------- http

    def _request(
        self,
        method: str,
        path: str,
        *,
        timeout: float | None = None,
        bad_request_prefix: str | None = None,
        too_large_detail: str | None = None,
        allow_statuses: tuple[int, ...] = (),
        **kw: Any,
    ) -> requests.Response:
        url = self.base + path
        try:
            resp = self.session.request(
                method, url, timeout=self.timeout if timeout is None else timeout, **kw
            )
        except requests.RequestException as exc:
            raise H3Error(f"gateway request failed ({method} {path}): {exc}") from exc

        if resp.status_code in allow_statuses:
            return resp
        if resp.status_code == 401:
            raise H3Error(
                "401 unauthorized: API Key 无效或缺失（请检查 --api-key / COLAB_GATEWAY_KEY / gateway.key）"
            )
        if resp.status_code == 503:
            raise H3Error(f"503 service unavailable: {_extract_error_detail(resp)}")
        if resp.status_code == 413 and too_large_detail is not None:
            raise H3Error(f"413 upload too large ({too_large_detail})")
        if resp.status_code == 400 and bad_request_prefix is not None:
            raise H3Error(f"{bad_request_prefix}: {_extract_error_detail(resp)}")
        try:
            resp.raise_for_status()
        except requests.HTTPError as exc:
            raise H3Error(f"HTTP {resp.status_code} ({method} {path}): {_extract_error_detail(resp)}") from exc
        return resp

    def system_stats(self) -> dict[str, Any]:
        return self._request("GET", "/system_stats").json()

    def workflow(self) -> dict[str, Any]:
        if self._workflow is None:
            self._workflow = self._request("GET", "/api/userdata/" + WORKFLOW_PATH).json()
        return copy.deepcopy(self._workflow)

    # ---------------------------------------------------------------- media

    def upload(self, path: str | os.PathLike[str], subfolder: str = "h3") -> str:
        """Upload a local file into the server's input folder -> spec usable in a media field."""
        p = Path(path)
        digest = hashlib.sha1(p.read_bytes()).hexdigest()[:12]
        name = f"{digest}_{p.name.replace(' ', '_')}"
        with p.open("rb") as fp:
            resp = self._request(
                "POST",
                "/upload/image",
                timeout=max(self.timeout, 600.0),
                too_large_detail=f"超过 ComfyUI --max-upload-size 上限: {p}",
                files={"image": (name, fp)},
                data={"subfolder": subfolder, "type": "input", "overwrite": "true"},
            )
        info = resp.json()
        return f"{info['subfolder']}/{info['name']}" if info.get("subfolder") else str(info["name"])

    def _spec(self, item: str | os.PathLike[str]) -> str:
        text = os.fspath(item)
        if text.startswith(("http://", "https://", "data:")) or not os.path.isfile(text):
            return text
        return self.upload(text)

    def _specs(self, items: Any) -> str:
        if not items:
            return ""
        if isinstance(items, (str, os.PathLike)):
            items = [items]
        return "\n".join(self._spec(i) for i in items)

    # ---------------------------------------------------------------- jobs

    def submit(
        self,
        prompt: str,
        images: Any = None,
        ref_videos: Any = None,
        ref_audios: Any = None,
        control_video: str | os.PathLike[str] | None = None,
        ref_image_size: str = "match",
        control_strength: float = 1.0,
        **options: Any,
    ) -> str:
        """Queue one generation -> prompt_id. options: any of ROUTER_FIELDS."""
        unknown = set(options) - set(ROUTER_FIELDS)
        if unknown:
            raise TypeError(f"unknown option(s): {', '.join(sorted(unknown))}")
        wf = self.workflow()
        router = wf["router"]["inputs"]
        router.update(
            prompt=prompt,
            images=self._specs(images),
            ref_videos=self._specs(ref_videos),
            ref_audios=self._specs(ref_audios),
            control_video=self._spec(control_video) if control_video else "",
            **options,
        )
        wf["r2v"]["inputs"]["ref_image_size"] = ref_image_size
        wf["cn_apply"]["inputs"]["strength"] = control_strength
        resp = self._request(
            "POST",
            "/prompt",
            bad_request_prefix="workflow rejected",
            json={"prompt": wf, "client_id": uuid.uuid4().hex},
        )
        return str(resp.json()["prompt_id"])

    def wait(
        self,
        prompt_id: str,
        timeout: float = 3600.0,
        poll: float = 2.0,
        verbose: bool = True,
    ) -> dict[str, Any]:
        """Block until the job finishes -> history entry. Raises H3Error on failure."""
        start = time.time()
        while time.time() - start < timeout:
            hist = self._request("GET", "/history/" + prompt_id).json()
            if prompt_id in hist:
                entry = hist[prompt_id]
                status = entry.get("status", {})
                if status.get("status_str") == "error":
                    for kind, data in status.get("messages", []):
                        if kind == "execution_error":
                            msg = str(data.get("exception_message", "")).strip()
                            raise H3Error(
                                f"node {data.get('node_id')} ({data.get('node_type')}) failed: {msg}"
                            )
                    raise H3Error(f"generation failed: {json.dumps(status)[:1000]}")
                if status.get("completed", True):
                    return entry
            if verbose:
                print(f"\r  waiting {time.time() - start:4.0f}s", end="", flush=True)
            time.sleep(poll)
        raise H3Error(f"timed out after {timeout:.0f}s (prompt {prompt_id} still running?)")

    def download(self, ref: dict[str, Any], out_dir: str | os.PathLike[str] = ".", retries: int = 6) -> str:
        """Download output via /view with HTTP Range resume and atomic .part -> dest rename."""
        os.makedirs(out_dir, exist_ok=True)
        dest = os.path.join(os.fspath(out_dir), str(ref["filename"]))
        part = dest + ".part"
        params = {
            "filename": ref["filename"],
            "subfolder": ref.get("subfolder", ""),
            "type": ref.get("type", "output"),
        }
        if os.path.exists(part):
            os.remove(part)
        last: Any = None
        for attempt in range(retries + 1):
            have = os.path.getsize(part) if os.path.exists(part) else 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            try:
                with self._request(
                    "GET",
                    "/view",
                    timeout=max(self.timeout, 600.0),
                    allow_statuses=(416,),
                    params=params,
                    headers=headers,
                    stream=True,
                ) as resp:
                    if resp.status_code == 416 and have:
                        os.replace(part, dest)
                        return dest
                    if resp.status_code == 416:
                        resp.raise_for_status()
                    if have and resp.status_code != 206:
                        have = 0
                    length = resp.headers.get("Content-Length")
                    total = have + int(length) if length is not None else None
                    with open(part, "ab" if have else "wb") as fp:
                        for chunk in resp.iter_content(1 << 20):
                            if chunk:
                                fp.write(chunk)
                if total is None or os.path.getsize(part) >= total:
                    os.replace(part, dest)
                    return dest
                last = f"short read ({os.path.getsize(part)} of {total} bytes)"
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
                H3Error,
            ) as exc:
                # Never retry 401/503 auth/routing errors as network drops.
                if isinstance(exc, H3Error) and (
                    str(exc).startswith("401 ") or str(exc).startswith("503 ")
                ):
                    raise
                last = exc
            time.sleep(min(2**attempt, 15))
        raise H3Error(f"download of {ref['filename']} failed after {retries} retries: {last}")

    def generate(
        self,
        prompt: str,
        out_dir: str | os.PathLike[str] = "h3_outputs",
        timeout: float = 3600.0,
        verbose: bool = True,
        **kw: Any,
    ) -> dict[str, Any]:
        """submit + wait + download -> {'files': [...], 'route': ..., 'prompt_id': ...}."""
        pid = self.submit(prompt, **kw)
        if verbose:
            print("queued", pid)
        entry = self.wait(pid, timeout=timeout, verbose=verbose)
        outputs = entry.get("outputs", {})
        route_info = (outputs.get("router", {}).get("h3_route") or [None])[0]
        refs = [
            item
            for node_out in outputs.values()
            if isinstance(node_out, dict)
            for items in node_out.values()
            if isinstance(items, list)
            for item in items
            if isinstance(item, dict) and "filename" in item
        ]
        files = [self.download(ref, out_dir) for ref in refs]
        if verbose:
            print("\n  route:", json.dumps(route_info, ensure_ascii=False))
            print("  saved:", files)
        return {"files": files, "route": route_info, "prompt_id": pid}


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MiniMax H3 Gateway ComfyUI client")
    p.add_argument(
        "--url",
        default=os.environ.get("COLAB_GATEWAY_URL", DEFAULT_BASE_URL),
        help="Gateway model base URL (default: COLAB_GATEWAY_URL or http://127.0.0.1:8000/video/minimax-h3)",
    )
    p.add_argument("--api-key", default=None, help="Gateway Bearer API Key (else COLAB_GATEWAY_KEY or gateway.key)")
    p.add_argument("--key-file", default=None, help="Path to gateway.key file")
    p.add_argument("--prompt", required=True)
    p.add_argument("--image", action="append", default=[], help="repeatable; i2v / flf2v / r2v refs")
    p.add_argument("--ref-video", action="append", default=[])
    p.add_argument("--ref-audio", action="append", default=[])
    p.add_argument("--control", help="control video, e.g. white-model render")
    p.add_argument("--control-type", default="depth", choices=["depth", "gray", "canny", "raw"])
    p.add_argument("--control-strength", type=float, default=1.0)
    p.add_argument("--mode", default="auto", choices=["auto", "t2v", "i2v", "flf2v", "r2v"])
    p.add_argument("--seconds", type=float, default=0.0)
    p.add_argument("--aspect", default="auto", choices=["auto", "16:9", "9:16", "1:1", "4:3", "3:4", "21:9"])
    p.add_argument("--megapixels", type=float, default=1.04)
    p.add_argument("--upscale", type=float, default=1.0, help="1 = off; 2 = 960x544 -> 1920x1088 second pass")
    p.add_argument("--no-turbo", action="store_true", help="20 full steps (res_multistep) instead of 8-step turbo LoRA")
    p.add_argument("--no-sparse-attn", action="store_true", help="disable ComfyUI BlockSparseAttention (sol-attn)")
    p.add_argument("--no-fast-decode", action="store_true", help="disable Sol-H3-VAE fast decode (use standard Video VAE)")
    p.add_argument("--steps", type=int, default=0)
    p.add_argument("--shift", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--ref-image-size", default="match", choices=["match", "max"])
    p.add_argument("--out", default="h3_outputs")
    return p


def main(argv: list[str] | None = None) -> int:
    a = build_arg_parser().parse_args(argv)
    client = H3Client(a.url, api_key=a.api_key, key_file=a.key_file)
    client.generate(
        a.prompt,
        out_dir=a.out,
        images=a.image,
        ref_videos=a.ref_video,
        ref_audios=a.ref_audio,
        control_video=a.control,
        control_type=a.control_type,
        control_strength=a.control_strength,
        mode=a.mode,
        seconds=a.seconds,
        aspect_ratio=a.aspect,
        megapixels=a.megapixels,
        upscale=a.upscale,
        turbo=not a.no_turbo,
        sparse_attn=not a.no_sparse_attn,
        fast_decode=not a.no_fast_decode,
        steps=a.steps,
        shift=a.shift,
        seed=a.seed,
        ref_image_size=a.ref_image_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
