"""Shared client for a bundled ComfyUI workflow served behind the local Colab GPU Manager API Gateway.

Authenticates with `Authorization: Bearer <API Key>` against `/<kind>/<served_name>/*` (Decision #12).
Fetches the deployed workflow from the server (`/api/userdata/workflows%2F<file>`) so model file names
always match the VM, finds its entry node by the workflow's own mark, and sends only the parameters
the caller gave, onto that node. Which inputs are media comes from the entry node's definition
(`/object_info/<class>`, `colab_media`), never from a list kept here.

Subclasses set the workflow file, the default URL, and the upload subfolder (clients/h3_client.py,
clients/qwen_image_client.py).
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any

import requests

from comfy_assets.custom_nodes.colab_routers.media import join_specs
from comfy_assets.workflows.workflow_format import EntryRef, find_entry


class GatewayError(RuntimeError):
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
    raise GatewayError(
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


class ComfyGatewayClient:
    workflow_file: str = ""
    default_base_url: str = ""
    upload_subfolder: str = ""
    default_out_dir: str = ""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        key_file: str | os.PathLike[str] | None = None,
        timeout: float = 60.0,
    ) -> None:
        raw_url = base_url if base_url is not None else os.environ.get("COLAB_GATEWAY_URL", self.default_base_url)
        self.base = raw_url.rstrip("/")
        self.api_key = resolve_api_key(api_key, key_file=key_file)
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {self.api_key}"})
        self.timeout = timeout
        self._workflow: dict[str, Any] | None = None
        self._media_inputs: set[str] | None = None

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
            raise GatewayError(f"gateway request failed ({method} {path}): {exc}") from exc

        if resp.status_code in allow_statuses:
            return resp
        if resp.status_code == 401:
            raise GatewayError(
                "401 unauthorized: API Key 无效或缺失（请检查 --api-key / COLAB_GATEWAY_KEY / gateway.key）"
            )
        if resp.status_code == 503:
            raise GatewayError(f"503 service unavailable: {_extract_error_detail(resp)}")
        if resp.status_code == 413 and too_large_detail is not None:
            raise GatewayError(f"413 upload too large ({too_large_detail})")
        if resp.status_code == 400 and bad_request_prefix is not None:
            raise GatewayError(f"{bad_request_prefix}: {_extract_error_detail(resp)}")
        try:
            resp.raise_for_status()
        except requests.HTTPError as exc:
            raise GatewayError(f"HTTP {resp.status_code} ({method} {path}): {_extract_error_detail(resp)}") from exc
        return resp

    def system_stats(self) -> dict[str, Any]:
        return self._request("GET", "/system_stats").json()

    # ---------------------------------------------------------------- workflow and entry node

    def workflow(self) -> dict[str, Any]:
        """The deployed workflow (a fresh copy each call)."""
        if self._workflow is None:
            name = urllib.parse.quote(f"workflows/{self.workflow_file}", safe="")
            self._workflow = self._request("GET", "/api/userdata/" + name).json()
        return copy.deepcopy(self._workflow)

    def _entry(self, workflow: dict[str, Any]) -> EntryRef:
        entry = find_entry(workflow)
        if entry is None:
            raise GatewayError(
                f"服务器上的 workflows/{self.workflow_file} 没有入口节点：期望一个节点带 _meta.colab_entry=true，"
                "实际没有任何节点带此标记（该机器多半由旧版本部署，请重新部署后再用本客户端）"
            )
        return entry

    def media_inputs(self) -> set[str]:
        """Names of the entry node's media inputs, from its definition on the server."""
        if self._media_inputs is None:
            entry = self._entry(self.workflow())
            info = self._request("GET", "/object_info/" + urllib.parse.quote(entry.class_type, safe="")).json()
            try:
                required = info[entry.class_type]["input"]["required"]
            except (KeyError, TypeError) as exc:
                raise GatewayError(f"/object_info/{entry.class_type} has no input definition") from exc
            media = {
                name for name, spec in required.items() if isinstance(spec, list) and len(spec) > 1 and "colab_media" in spec[1]
            }
            if not media:
                # Without it a local path would be sent as text instead of being uploaded.
                raise GatewayError(
                    f"实例上的入口节点 {entry.class_type} 没有标出素材输入：期望至少一个输入带 colab_media，"
                    f"实际输入为 {', '.join(required) or '（无）'}（该机器多半由旧版本部署，请重新部署后再用本客户端）"
                )
            self._media_inputs = media
        return set(self._media_inputs)

    # ---------------------------------------------------------------- media

    def upload(self, path: str | os.PathLike[str]) -> str:
        """Upload a local file into the server's input folder -> spec usable in a media input."""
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
                data={"subfolder": self.upload_subfolder, "type": "input", "overwrite": "true"},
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
        return join_specs([self._spec(i) for i in items])

    # ---------------------------------------------------------------- jobs

    def submit(self, prompt: str, **params: Any) -> str:
        """Queue one generation -> prompt_id.

        prompt and params: inputs of the workflow's entry node. Only what is given is sent; every
        other input keeps the value of the deployed workflow. Media inputs take local paths
        (uploaded first), input file names, URLs, or data: URIs, one or a list.
        """
        wf = self.workflow()
        entry_inputs = wf[self._entry(wf).node_id]["inputs"]
        params = {"prompt": prompt, **params}
        unknown = set(params) - set(entry_inputs)
        if unknown:
            raise TypeError(f"unknown option(s): {', '.join(sorted(unknown))}")
        media = self.media_inputs()
        entry_inputs.update({k: (self._specs(v) if k in media else v) for k, v in params.items()})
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
        """Block until the job finishes -> history entry. Raises GatewayError on failure."""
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
                            raise GatewayError(
                                f"node {data.get('node_id')} ({data.get('node_type')}) failed: {msg}"
                            )
                    raise GatewayError(f"generation failed: {json.dumps(status)[:1000]}")
                if status.get("completed", True):
                    return entry
            if verbose:
                print(f"\r  waiting {time.time() - start:4.0f}s", end="", flush=True)
            time.sleep(poll)
        raise GatewayError(f"timed out after {timeout:.0f}s (prompt {prompt_id} still running?)")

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
                GatewayError,
            ) as exc:
                # Never retry 401/503 auth/routing errors as network drops.
                if isinstance(exc, GatewayError) and (
                    str(exc).startswith("401 ") or str(exc).startswith("503 ")
                ):
                    raise
                last = exc
            time.sleep(min(2**attempt, 15))
        raise GatewayError(f"download of {ref['filename']} failed after {retries} retries: {last}")

    def generate(
        self,
        prompt: str,
        out_dir: str | os.PathLike[str] | None = None,
        timeout: float = 3600.0,
        verbose: bool = True,
        **params: Any,
    ) -> dict[str, Any]:
        """submit + wait + download -> {'files': [...], 'route': <entry node's ui info>, 'prompt_id': ...}.

        Files go to `out_dir`, by default the client's own folder (default_out_dir)."""
        out_dir = self.default_out_dir if out_dir is None else out_dir
        pid = self.submit(prompt, **params)
        if verbose:
            print("queued", pid)
        entry = self.wait(pid, timeout=timeout, verbose=verbose)
        outputs = entry.get("outputs", {})
        entry_ui = outputs.get(self._entry(self.workflow()).node_id, {})
        route_info = next((items[0] for items in entry_ui.values() if isinstance(items, list) and items), None)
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


def gateway_options(parser: Any, default_url: str) -> None:
    """The connection options both CLIs share."""
    parser.add_argument(
        "--url",
        default=os.environ.get("COLAB_GATEWAY_URL", default_url),
        help=f"Gateway model base URL (default: COLAB_GATEWAY_URL or {default_url})",
    )
    parser.add_argument("--api-key", default=None, help="Gateway Bearer API Key (else COLAB_GATEWAY_KEY or gateway.key)")
    parser.add_argument("--key-file", default=None, help="Path to gateway.key file")


def run_cli(client_cls: type[ComfyGatewayClient], params: dict[str, Any]) -> int:
    """Shared CLI body: options the user did not give are not in `params` and are not sent."""
    client = client_cls(params.pop("url"), api_key=params.pop("api_key"), key_file=params.pop("key_file"))
    client.generate(params.pop("prompt"), out_dir=params.pop("out", None), **params)
    return 0
