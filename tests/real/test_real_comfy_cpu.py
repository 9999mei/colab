"""Zero-cost local CPU ComfyUI real end-to-end verification (0 compute units).

Launches the real local CPU ComfyUI of scripts/gate/comfy_cpu.py (`--cpu`), bridges it through a real AF_UNIX socket,
and verifies live:
  1. ComfyUI identity verification (`/system_stats` `--user-directory` match & mismatch)
  2. Mandatory gateway API key auth on HTTP and WebSocket (`Bearer`, `x-api-key`, 401 fail-closed)
  3. Multipart `/upload/image` -> `/prompt` (`LoadImage -> ImageInvert -> SaveImage`) ->
     real `/ws?clientId=...` server-first + live execution frames -> `/view` inverted PNG check
  4. Management API `POST /api/gateway/test` returning 64x48 `ImageTestResult` + `consolesmoke_*` cleanup
  5. `ComfyEngine.measure()` against real `/api/jobs` (`busy`, `images_done` excluding smoke)
  6. Decision #13 `ComfyEngine.can_reuse()` reusing matching live ComfyUI & rejecting mismatch
  7. The watch loop's health rule (agent/health.py) on the real process: frozen (SIGSTOP) -> a logged,
     tolerated miss; resumed -> recovery; killed (SIGKILL) -> failed at once, naming the signal
"""

from __future__ import annotations

import base64
import http.client
import json
import os
import select
import shutil
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import zlib
from pathlib import Path
from typing import Any
from unittest.mock import patch

from agent.engines.comfy import ComfyEngine
from agent.health import InstanceHealth
from agent.plan import InstancePlan
from manager import vm
from manager.colab_lib import CcuSnapshot
from manager.config import Config
from manager.contract import (
    AuthStatus,
    ImageTestResult,
    InstanceState,
    MachinePhase,
    ModelKind,
    PresetDraft,
    PresetMachineDraft,
)
from manager.deploy_models import verify_comfyui_identity
from manager.server import ManagerServer
from scripts.gate import comfy_cpu
from tests.real import PROJECT_ROOT, build_real_app

REAL_CPU_TMP = PROJECT_ROOT / ".pp" / "tmp" / "p2-cpu-real"


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_solid_rgb_png(
    width: int, height: int, rgb: tuple[int, int, int], *, lower: tuple[int, int, int] | None = None
) -> bytes:
    """Pure-stdlib valid PNG encoder (RGB8, no external imaging library required); `lower` paints the lower half."""
    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row = b"\x00" + bytes(rgb) * width
    raw = row * (height - height // 2) + (b"\x00" + bytes(lower or rgb) * width) * (height // 2)
    idat = zlib.compress(raw)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _decode_first_png_pixel(png_bytes: bytes) -> tuple[int, int, tuple[int, int, int]]:
    """Verify PNG signature/IHDR and decode the top-left RGB pixel from IDAT."""
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "invalid PNG magic"
    pos = 8
    width = height = 0
    color_type = 2
    idat_parts: list[bytes] = []
    while pos + 8 <= len(png_bytes):
        length = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        ctype = png_bytes[pos + 4 : pos + 8]
        cdata = png_bytes[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, _bit_depth, color_type = struct.unpack(">IIBB", cdata[:10])
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break
    raw = zlib.decompress(b"".join(idat_parts))
    # For pixel (0, 0) on row 0, left/above neighbors are 0, so filter types 0..4 all yield raw[1..3].
    assert raw[0] in (0, 1, 2, 3, 4), f"unexpected PNG filter byte {raw[0]}"
    # color_type 2=RGB, 6=RGBA
    assert color_type in (2, 6), f"unexpected PNG color_type {color_type}"
    return width, height, (raw[1], raw[2], raw[3])


class _UnixToTcpBridge:
    """AF_UNIX listener forwarding raw bidirectional bytes to 127.0.0.1:<tcp_port>."""

    def __init__(self, sock_path: Path, tcp_port: int) -> None:
        self.sock_path = sock_path
        self.tcp_port = tcp_port
        self._srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._srv.bind(str(sock_path))
        self._srv.listen(16)
        self._srv.settimeout(0.2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept_loop, daemon=True)
        self._thread.start()

    def _accept_loop(self) -> None:
        while not self._stop.is_set():
            try:
                client, _ = self._srv.accept()
            except TimeoutError:
                continue
            except OSError:
                break
            threading.Thread(target=self._pump, args=(client,), daemon=True).start()

    def _pump(self, cli: socket.socket) -> None:
        up: socket.socket | None = None
        try:
            up = socket.create_connection(("127.0.0.1", self.tcp_port), timeout=5.0)
            up.settimeout(None)
            cli.settimeout(None)
            socks = [cli, up]
            while not self._stop.is_set():
                r, _, _ = select.select(socks, [], [], 0.5)
                if not r:
                    continue
                for s in r:
                    data = s.recv(65536)
                    if not data:
                        return
                    peer = up if s is cli else cli
                    peer.sendall(data)
        except OSError:
            pass
        finally:
            for s in (cli, up):
                if s is not None:
                    try:
                        s.close()
                    except OSError:
                        pass

    def close(self) -> None:
        self._stop.set()
        try:
            self._srv.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


class _SimpleWsClient:
    """Minimal RFC 6455 stdlib WebSocket client for real gateway/ComfyUI testing."""

    def __init__(self, host: str, port: int, path: str, headers: dict[str, str]) -> None:
        self.sock = socket.create_connection((host, port), timeout=10.0)
        self.buf = bytearray()
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        lines = [
            f"GET {path} HTTP/1.1",
            f"Host: {host}:{port}",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Key: {ws_key}",
            "Sec-WebSocket-Version: 13",
        ]
        for k, v in headers.items():
            lines.append(f"{k}: {v}")
        self.sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("iso-8859-1"))

        while b"\r\n\r\n" not in self.buf:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise RuntimeError("EOF during WS handshake")
            self.buf.extend(chunk)
        sep = self.buf.find(b"\r\n\r\n")
        self.status_line = bytes(self.buf[:sep]).decode("iso-8859-1").split("\r\n", 1)[0]
        self.status_code = int(self.status_line.split(" ", 2)[1])
        del self.buf[: sep + 4]

    def _read_exact(self, n: int, timeout: float = 15.0) -> bytes:
        self.sock.settimeout(timeout)
        while len(self.buf) < n:
            chunk = self.sock.recv(max(4096, n - len(self.buf)))
            if not chunk:
                raise EOFError("WS closed before expected bytes")
            self.buf.extend(chunk)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def recv_frame(self, timeout: float = 15.0) -> tuple[int, bytes]:
        while True:
            b0, b1 = self._read_exact(2, timeout=timeout)
            opcode = b0 & 0x0F
            masked = bool(b1 & 0x80)
            length = b1 & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2, timeout=timeout))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8, timeout=timeout))[0]
            mask_key = self._read_exact(4, timeout=timeout) if masked else b""
            payload = self._read_exact(length, timeout=timeout)
            if masked:
                payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
            if opcode == 0x9:  # ping -> pong
                self._send_masked(0xA, payload)
                continue
            return opcode, payload

    def _send_masked(self, opcode: int, payload: bytes) -> None:
        mask = os.urandom(4)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        n = len(payload)
        head = bytearray([0x80 | opcode])
        if n < 126:
            head.append(0x80 | n)
        elif n < 65536:
            head.append(0x80 | 126)
            head.extend(struct.pack(">H", n))
        else:
            head.append(0x80 | 127)
            head.extend(struct.pack(">Q", n))
        self.sock.sendall(bytes(head) + mask + masked)

    def close(self) -> None:
        if self.status_code == 101:
            try:
                self._send_masked(0x8, b"")
            except OSError:
                pass
        try:
            self.sock.close()
        except OSError:
            pass


def _http_call(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout: float = 30.0,
) -> tuple[int, bytes]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=dict(headers or {}))
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def _multipart_png(field_name: str, filename: str, png_bytes: bytes) -> tuple[bytes, str]:
    boundary = f"----colabBoundary{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
        f"Content-Type: image/png\r\n\r\n"
    ).encode("utf-8") + png_bytes + f"\r\n--{boundary}--\r\n".encode("utf-8")
    return body, f"multipart/form-data; boundary={boundary}"


def main() -> int:
    missing = comfy_cpu.missing()
    assert missing is None, missing

    if REAL_CPU_TMP.exists():
        shutil.rmtree(REAL_CPU_TMP)
    REAL_CPU_TMP.mkdir(parents=True, exist_ok=True)

    dep_id = "dep-cpu-real"
    entry_id = "qwen-image-2.1-uc"
    served_name = "qwen-image-2.1"
    io_root = REAL_CPU_TMP / "io"
    models_dir = REAL_CPU_TMP / "models"
    io_base = io_root / dep_id / entry_id
    user_dir = io_base / "user"
    input_dir = io_base / "input"
    output_dir = io_base / "output"
    temp_dir = io_base / "temp"
    for d in (models_dir, user_dir, input_dir, output_dir, temp_dir):
        d.mkdir(parents=True, exist_ok=True)

    comfy_port = _free_tcp_port()
    comfy_log_path = REAL_CPU_TMP / "comfy_cpu.log"
    comfy_proc: subprocess.Popen[Any] | None = None
    bridge: _UnixToTcpBridge | None = None
    mgr_srv: ManagerServer | None = None
    app = None

    try:
        # 1. Start the real local CPU ComfyUI (--cpu)
        cmd = [
            str(comfy_cpu.python()),
            str(comfy_cpu.comfy_dir() / "main.py"),
            "--cpu",
            "--listen",
            "127.0.0.1",
            "--port",
            str(comfy_port),
            "--models-directory",
            str(models_dir),
            "--user-directory",
            str(user_dir),
            "--input-directory",
            str(input_dir),
            "--output-directory",
            str(output_dir),
            "--temp-directory",
            str(temp_dir),
            "--disable-auto-launch",
        ]
        log_fp = comfy_log_path.open("w", encoding="utf-8")
        try:
            comfy_proc = subprocess.Popen(
                cmd,
                cwd=str(comfy_cpu.comfy_dir()),
                stdout=log_fp,
                stderr=log_fp,
                start_new_session=True,
            )
        finally:
            log_fp.close()

        t0 = time.monotonic()
        ready = False
        while time.monotonic() - t0 < 90.0:
            if comfy_proc.poll() is not None:
                tail = comfy_log_path.read_text(encoding="utf-8", errors="replace")[-1500:]
                raise RuntimeError(f"ComfyUI --cpu exited early (rc={comfy_proc.returncode}):\n{tail}")
            try:
                st, _ = _http_call(comfy_port, "GET", "/system_stats", timeout=2.0)
                if st == 200:
                    ready = True
                    break
            except OSError:
                pass
            time.sleep(0.5)
        assert ready, f"ComfyUI --cpu did not become ready within 90s"
        print(f"[CPU-REAL 1/7] ComfyUI --cpu ready on 127.0.0.1:{comfy_port} in {time.monotonic() - t0:.1f}s")

        # 2. Bridge AF_UNIX socket -> 127.0.0.1:<comfy_port> & test verify_comfyui_identity
        sock_path = REAL_CPU_TMP / "comfy.sock"
        bridge = _UnixToTcpBridge(sock_path, comfy_port)

        with patch.object(
            vm, "comfy_user_dir", side_effect=lambda d, e: str(io_root / d / e / "user")
        ):
            assert verify_comfyui_identity(sock_path, dep_id, entry_id), "identity check should PASS"
            assert not verify_comfyui_identity(sock_path, "dep-forged", entry_id), "forged dep must FAIL"
        print("[CPU-REAL 2/7] verify_comfyui_identity PASS (matching dir=True, forged=False)")

        # 3. Boot isolated real ManagerApp + GatewayServer + ManagerServer on ephemeral ports
        base_cfg = Config.from_env(project_root=PROJECT_ROOT)
        cfg = Config(
            project_root=PROJECT_ROOT,
            catalog_path=PROJECT_ROOT / "models.json",
            config_dir=REAL_CPU_TMP / "cfg" / "colab-manager",
            cache_dir=REAL_CPU_TMP / "cache" / "colab-manager",
            colab_bin=base_cfg.colab_bin,
            ssh_bin=base_cfg.ssh_bin,
            lsof_bin=base_cfg.lsof_bin,
            manager_port=0,
            gateway_port=0,
        )
        app, mgr_srv = build_real_app(cfg, gateway_host="127.0.0.1", spawn_workers=False)
        app.gateway.start()
        # Register a dummy local account & running machine pointing at our real Unix bridge socket.
        app.accounts._store.update(
            lambda d: d.setdefault("accounts", {}).__setitem__(
                "cpu-real@example.test", {"threshold": 0.0, "action": "remind"}
            )
        )
        app.accounts.record_facts(
            "cpu-real@example.test",
            auth=AuthStatus.ok,
            ccu=CcuSnapshot(
                balance=100.0,
                rate_hourly=0.0,
                assignments_count=0,
                eligible_gpus=frozenset({"G4"}),
                ineligible_gpus=frozenset(),
            ),
            assignments=[],
        )
        pid = app.presets.create(
            PresetDraft(
                name="CPU本地实测",
                idle_minutes=30,
                machines=[
                    PresetMachineDraft(
                        account="cpu-real@example.test", gpu="G4", models=[entry_id]
                    )
                ],
            )
        )
        mid = app.deploy.start_preset(pid)[0]
        with app.deploy._lock:
            rec = app.deploy._machines[mid]
            rec.deployment_id = dep_id
            rec.phase = MachinePhase.running
            rec.instances[0].state = InstanceState.ready
            rec.instances[0].forward_ready = True
            rec.instances[0].sock_path = str(sock_path)
            app.deploy._persist_locked()
            app.deploy._republish_routes()

        # Wire cleanup_smoke_outputs locally to clean real output_dir using the exact prefix rule.
        def _local_cleanup(_mid: str, _sn: str, prefix: str) -> None:
            assert prefix.startswith("consolesmoke_")
            for child in output_dir.iterdir():
                if child.is_file() and child.name.startswith(prefix):
                    child.unlink()

        app.deploy.cleanup_smoke_outputs = _local_cleanup  # type: ignore[method-assign]

        mgr_srv.start()
        gw_port = app.gateway.bound_port
        mgr_port = mgr_srv.bound_port
        api_key = app.key_store.current_key()

        # 4. Verify fail-closed auth (Decision #1 & #12) on BOTH HTTP and WebSocket
        st_no_key, _ = _http_call(gw_port, "GET", f"/image/{served_name}/system_stats")
        assert st_no_key == 401, f"expected 401 without key, got {st_no_key}"
        st_bad_key, _ = _http_call(
            gw_port, "GET", f"/image/{served_name}/system_stats", headers={"x-api-key": "wrong"}
        )
        assert st_bad_key == 401, f"expected 401 with wrong key, got {st_bad_key}"

        ws_no_key = _SimpleWsClient("127.0.0.1", gw_port, f"/image/{served_name}/ws?clientId=c0", {})
        try:
            assert ws_no_key.status_code == 401, f"expected WS 401 without key, got {ws_no_key.status_code}"
            # Read 401 JSON body before closing so server doesn't see TCP RST.
            ws_no_key.sock.settimeout(1.0)
            try:
                ws_no_key.sock.recv(4096)
            except OSError:
                pass
        finally:
            ws_no_key.close()

        st_bearer, _ = _http_call(
            gw_port, "GET", f"/image/{served_name}/system_stats", headers={"Authorization": f"Bearer {api_key}"}
        )
        st_xkey, _ = _http_call(
            gw_port, "GET", f"/image/{served_name}/system_stats", headers={"x-api-key": api_key}
        )
        assert st_bearer == 200 and st_xkey == 200
        print("[CPU-REAL 3/7] Gateway auth PASS (Bearer=200, x-api-key=200, HTTP/WS no-key=401)")

        # 5. Real WS server-first + multipart /upload/image + /prompt + live frames + inverted /view PNG
        client_id = f"real-cpu-{uuid.uuid4().hex[:8]}"
        ws = _SimpleWsClient(
            "127.0.0.1",
            gw_port,
            f"/image/{served_name}/ws?clientId={client_id}",
            {"Authorization": f"Bearer {api_key}"},
        )
        try:
            assert ws.status_code == 101, f"expected 101 WS upgrade, got {ws.status_code}"
            # Server-first status frame MUST arrive immediately without client sending first (zero deadlock!).
            op0, first_raw = ws.recv_frame(timeout=10.0)
            assert op0 == 0x1
            first_msg = json.loads(first_raw.decode("utf-8"))
            assert first_msg.get("type") == "status", f"unexpected first WS frame: {first_msg}"

            # Multipart upload real 32x24 solid blue PNG (10, 20, 240).
            src_png = _make_solid_rgb_png(32, 24, (10, 20, 240))
            mp_body, mp_ct = _multipart_png("image", "input_blue.png", src_png)
            st_up, raw_up = _http_call(
                gw_port,
                "POST",
                f"/image/{served_name}/upload/image",
                headers={"x-api-key": api_key, "Content-Type": mp_ct},
                body=mp_body,
            )
            assert st_up == 200, f"upload failed HTTP {st_up}: {raw_up[:300]!r}"
            uploaded_name = json.loads(raw_up)["name"]

            # Submit LoadImage -> ImageInvert -> SaveImage workflow via gateway.
            graph = {
                "1": {"class_type": "LoadImage", "inputs": {"image": uploaded_name}},
                "2": {"class_type": "ImageInvert", "inputs": {"image": ["1", 0]}},
                "3": {
                    "class_type": "SaveImage",
                    "inputs": {"images": ["2", 0], "filename_prefix": "realuser_"},
                },
            }
            st_pr, raw_pr = _http_call(
                gw_port,
                "POST",
                f"/image/{served_name}/prompt",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                body=json.dumps({"prompt": graph, "client_id": client_id}).encode("utf-8"),
            )
            assert st_pr == 200, f"prompt failed HTTP {st_pr}: {raw_pr[:300]!r}"
            prompt_id = json.loads(raw_pr)["prompt_id"]

            seen_types: list[str] = [first_msg["type"]]
            executed_output: dict[str, Any] | None = None
            ws_deadline = time.monotonic() + 30.0
            while time.monotonic() < ws_deadline:
                op, raw_frame = ws.recv_frame(timeout=15.0)
                if op != 0x1:
                    continue
                ev = json.loads(raw_frame.decode("utf-8"))
                etype = str(ev.get("type") or "")
                seen_types.append(etype)
                if etype == "executed" and ev.get("data", {}).get("prompt_id") == prompt_id:
                    imgs = ev["data"].get("output", {}).get("images") or []
                    if imgs:
                        executed_output = imgs[0]
                        break
            assert executed_output is not None, f"did not receive executed WS event; seen={seen_types}"
            assert "executing" in seen_types or "execution_start" in seen_types

            qs = urllib.parse.urlencode(
                {
                    "filename": executed_output["filename"],
                    "subfolder": executed_output.get("subfolder", ""),
                    "type": executed_output.get("type", "output"),
                }
            )
            st_vw, out_png = _http_call(
                gw_port,
                "GET",
                f"/image/{served_name}/view?{qs}",
                headers={"Authorization": f"Bearer {api_key}"},
            )
            assert st_vw == 200, f"/view failed HTTP {st_vw}"
            w, h, rgb = _decode_first_png_pixel(out_png)
            assert (w, h) == (32, 24), f"unexpected output size {(w, h)}"
            assert all(abs(a - b) <= 1 for a, b in zip(rgb, (245, 235, 15))), (
                f"expected inverted RGB ~(245,235,15), got {rgb}"
            )
            print(
                f"[CPU-REAL 4/7] Upload+Prompt+WS+View PASS (ws_events={seen_types}, out={w}x{h} rgb={rgb})"
            )
        finally:
            ws.close()

        # 6. Management API POST /api/gateway/test -> 64x48 ImageTestResult + consolesmoke_* deleted
        st_gt, raw_gt = _http_call(
            mgr_port,
            "POST",
            "/api/gateway/test",
            headers={
                "Host": f"127.0.0.1:{mgr_port}",
                "Origin": f"http://127.0.0.1:{mgr_port}",
                "Content-Type": "application/json",
            },
            body=json.dumps({"served_name": served_name}).encode("utf-8"),
            timeout=30.0,
        )
        assert st_gt == 200, f"/api/gateway/test failed HTTP {st_gt}: {raw_gt[:300]!r}"
        test_res = ImageTestResult.model_validate_json(raw_gt)
        assert (test_res.width, test_res.height) == (64, 48)
        assert test_res.elapsed_s >= 0.0
        leftover_smoke = list(output_dir.glob("consolesmoke_*"))
        assert leftover_smoke == [], f"smoke outputs leaked: {leftover_smoke}"
        assert list(output_dir.glob("realuser_*")), "user render output should remain"
        print(
            f"[CPU-REAL 5/7] POST /api/gateway/test PASS (64x48 in {test_res.elapsed_s}s, 0 consolesmoke_ leftovers)"
        )

        # 7. ComfyEngine.measure() against real /api/jobs + Decision #13 can_reuse()
        eng = ComfyEngine(models_root=models_dir, io_root=io_root)
        inst = InstancePlan(
            index=0,
            port=comfy_port,
            entry_id=entry_id,
            served_name=served_name,
            kind="image",
            engine="comfyui",
            vram_share=0.625,
            deployment_id=dep_id,
            entry={"id": entry_id, "engine_args": {"max_run_minutes": 60}},
        )
        metrics = eng.measure(inst)
        assert metrics["busy"] is False, f"expected idle, got {metrics}"
        assert metrics["view"]["images_done"] == 1, f"expected images_done=1 (excluding consolesmoke_), got {metrics}"
        assert metrics["view"]["stuck"] is False

        # Decision #13: can_reuse() reuses matching live ComfyUI and rejects mismatched deployment_id!
        assert eng.can_reuse(inst) is True
        wrong_inst = InstancePlan(
            index=0,
            port=comfy_port,
            entry_id=entry_id,
            served_name=served_name,
            kind="image",
            engine="comfyui",
            vram_share=0.625,
            deployment_id="dep-other",
            entry={"id": entry_id, "engine_args": {"max_run_minutes": 60}},
        )
        try:
            eng.can_reuse(wrong_inst)
            raise AssertionError("can_reuse should have rejected mismatched deployment_id")
        except RuntimeError as exc:
            assert "其他 ComfyUI" in str(exc)

        print(
            f"[CPU-REAL 6/7] ComfyEngine.measure + Decision #13 can_reuse PASS (images_done={metrics['view']['images_done']})"
        )

        # 8. The health rule on the real process: a frozen server keeps its process but does not answer.
        health = InstanceHealth(entry_id, answered_at=time.monotonic())

        def observe() -> Any:
            return health.observe(now=time.monotonic(), exit_code=comfy_proc.poll(), probe=lambda: eng.probe_health(inst))

        first = observe()
        assert first.answered and first.failed is None, first
        os.kill(comfy_proc.pid, signal.SIGSTOP)
        try:
            frozen = observe()
        finally:
            os.kill(comfy_proc.pid, signal.SIGCONT)
        assert frozen.failed is None and "健康检查未响应（第 1 次" in (frozen.note or ""), frozen
        assert "timed out" in (frozen.note or ""), frozen
        resumed = observe()
        assert resumed.answered and "健康检查恢复" in (resumed.note or ""), resumed
        comfy_proc.kill()
        comfy_proc.wait(timeout=5.0)
        killed = observe()
        assert "SIGKILL（9）" in (killed.failed or ""), killed
        print(f"[CPU-REAL 7/7] health rule PASS (frozen: {frozen.note}; killed: {killed.failed})")
        print("REAL_COMFY_CPU_ALL_PASSED")
        return 0
    finally:
        if mgr_srv is not None:
            mgr_srv.stop()
        if app is not None:
            app.gateway.stop()
        if bridge is not None:
            bridge.close()
        if comfy_proc is not None and comfy_proc.poll() is None:
            comfy_proc.terminate()
            try:
                comfy_proc.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                comfy_proc.kill()
                comfy_proc.wait(timeout=5.0)
        if REAL_CPU_TMP.exists():
            shutil.rmtree(REAL_CPU_TMP, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
