"""Media both routers need: resolve a spec (input or output file name, http(s) URL, data: URI) to a local
file, and load images, audio, and video frames from it.

Pure Python standard library at top level so unit tests and workflow generation run without heavy
GPU/media dependencies. Heavy libraries (`av`, `numpy`, `torch`, `PIL`) are imported lazily inside
the loaders, which only run inside ComfyUI.
"""

from __future__ import annotations

import base64
import hashlib
import ipaddress
import json
import os
import socket
import urllib.parse
import urllib.request
from typing import Any

MAX_DOWNLOAD_BYTES = 512 * 1024 * 1024
ALLOW_URLS_ENV = "COLAB_ROUTERS_ALLOW_URLS"
# ComfyUI's annotated file names (folder_paths.annotated_filepath): "<name> [output]" is a file of the output
# folder. A plain name is a file of the input folder, which is what "<name> [input]" says as well.
ANNOTATIONS: dict[str, str] = {" [output]": "output", " [input]": "input"}
CACHE_DIRNAME = "colab_routers_cache"
USER_AGENT = "colab-routers/1.0"


class RouterError(ValueError):
    """Raised on invalid routing inputs or unsafe/unreadable media specs."""


def join_specs(specs: list[str]) -> str:
    """The one way programs write a media list field: a JSON array, which `split_specs` reads back
    unchanged for any file name (a name may start with "[" or contain a newline); no media -> ""."""
    if not all(isinstance(s, str) and s.strip() for s in specs):
        raise RouterError(f"media specs must be non-empty strings, got {specs!r}")
    return json.dumps(list(specs), ensure_ascii=False) if specs else ""


def split_specs(text: str | None) -> list[str]:
    """Media list field -> list of specs: a JSON array (what `join_specs` writes), or one spec per
    line (typed by hand in the native interface).

    No comma splitting: CDN URLs (w_500,h_300) and uploaded file names can contain commas.
    """
    if text is not None and not isinstance(text, str):
        raise RouterError(f"media list must be text, got {type(text).__name__}")
    raw = (text or "").strip()
    if not raw:
        return []
    if raw.startswith("["):
        try:
            items = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RouterError(f"media list is not valid JSON: {exc}") from exc
        if not isinstance(items, list):
            raise RouterError("media list JSON must be an array")
        return [str(x).strip() for x in items if str(x).strip()]
    return [p.strip() for p in raw.splitlines() if p.strip()]


def urls_allowed() -> bool:
    return os.environ.get(ALLOW_URLS_ENV, "1") != "0"


def split_annotation(spec: str) -> tuple[str, str]:
    """"sub/a.png [output]" -> ("output", "sub/a.png"); a plain name is a file of the input folder."""
    for suffix, kind in ANNOTATIONS.items():
        if spec.endswith(suffix) and len(spec) > len(suffix):
            return kind, spec[: -len(suffix)]
    return "input", spec


def output_spec(filename: str, subfolder: str = "") -> str:
    """The media value naming a saved output (ComfyUI's /view fields): "<subfolder/>name [output]"."""
    name = f"{subfolder}/{filename}" if subfolder else filename
    return f"{name} [output]"


def _check_public_host(host: str | None) -> None:
    if not host:
        raise RouterError("URL is missing a hostname")
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as exc:
        raise RouterError(f"cannot resolve {host}: {exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if not ip.is_global:
            raise RouterError(f"refusing to fetch {host}: resolves to non-public address {ip}")


class _SafeRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlparse(newurl)
        if parsed.scheme not in ("http", "https"):
            raise RouterError(f"redirect to unsupported scheme: {newurl}")
        _check_public_host(parsed.hostname)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class MediaResolver:
    """Turn a media spec into a local file path.

    Specs: a file name relative to the ComfyUI input directory (what /upload/image returns,
    optionally with a subfolder), the same with an annotation naming the output directory
    ("<subfolder/name> [output]": a saved result), an http(s) URL, or a data: URI. Paths cannot
    leave their directory; URLs must resolve to public addresses (no metadata server, no localhost).
    """

    def __init__(
        self,
        input_dir: str | os.PathLike[str],
        allow_urls: bool = True,
        output_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        self.input_dir = os.path.realpath(os.fspath(input_dir))
        self.output_dir = None if output_dir is None else os.path.realpath(os.fspath(output_dir))
        self.cache_dir = os.path.join(self.input_dir, CACHE_DIRNAME)
        self.allow_urls = allow_urls

    def local_path(self, spec: str) -> str:
        """The file a plain or annotated spec names, checked to stay inside its directory (not that it exists)."""
        kind, name = split_annotation(spec)
        base = self.output_dir if kind == "output" else self.input_dir
        if base is None:
            raise RouterError(f"output files cannot be used here: {spec}")
        path = os.path.realpath(os.path.join(base, name))
        if os.path.commonpath([path, base]) != base:
            raise RouterError(f"path escapes the {kind} directory: {spec}")
        return path

    def resolve(self, spec: str) -> str:
        if spec.startswith("data:"):
            return self._from_data_uri(spec)
        if spec.startswith(("http://", "https://")):
            return self._from_url(spec)
        path = self.local_path(spec)
        if not os.path.isfile(path):
            kind, _name = split_annotation(spec)
            raise RouterError(f"{kind} file not found: {spec} (upload it with /upload/image first)")
        return path

    def fingerprint(self, specs: list[str]) -> str:
        """IS_CHANGED value for a set of media specs: spec text plus size/mtime of the local files."""
        h = hashlib.sha256()
        for spec in specs:
            h.update(spec[:256].encode())
            if spec.startswith(("http://", "https://", "data:")):
                continue
            try:
                path = self.local_path(spec)
            except RouterError:
                continue  # the run reports an unusable spec; IS_CHANGED must not raise
            if os.path.isfile(path):
                st = os.stat(path)
                h.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
        return h.hexdigest()

    def _cache_path(self, key: str, ext: str) -> str:
        os.makedirs(self.cache_dir, exist_ok=True)
        return os.path.join(self.cache_dir, hashlib.sha256(key.encode()).hexdigest()[:32] + ext)

    def _from_data_uri(self, spec: str) -> str:
        header, _, payload = spec.partition(",")
        if ";base64" not in header:
            raise RouterError("only base64 data: URIs are supported")
        mime = header[5:].split(";")[0]
        ext = "." + mime.split("/")[-1] if "/" in mime else ".bin"
        key = spec[:64] + str(len(spec)) + hashlib.sha256(payload.encode()).hexdigest()
        path = self._cache_path(key, ext)
        if not os.path.isfile(path):
            data = base64.b64decode(payload)
            part = path + ".part"
            with open(part, "wb") as fp:
                fp.write(data)
            os.replace(part, path)
        return path

    def _from_url(self, url: str) -> str:
        if not self.allow_urls:
            raise RouterError(f"URL inputs are disabled ({ALLOW_URLS_ENV}=0)")
        parsed = urllib.parse.urlparse(url)
        _check_public_host(parsed.hostname)
        ext = os.path.splitext(parsed.path)[1][:8] or ".bin"
        path = self._cache_path(url, ext)
        if os.path.isfile(path):
            return path
        opener = urllib.request.build_opener(_SafeRedirect())
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        size = 0
        part = path + ".part"
        with opener.open(req, timeout=60) as resp, open(part, "wb") as fp:
            while True:
                chunk = resp.read(1 << 20)
                if not chunk:
                    break
                size += len(chunk)
                if size > MAX_DOWNLOAD_BYTES:
                    fp.close()
                    os.remove(part)
                    raise RouterError(f"download larger than {MAX_DOWNLOAD_BYTES >> 20} MB: {url}")
                fp.write(chunk)
        os.replace(part, path)
        return path


def comfy_resolver() -> MediaResolver:
    """The resolver inside ComfyUI: its input and output folders, URLs as the environment allows."""
    import folder_paths

    return MediaResolver(
        folder_paths.get_input_directory(), allow_urls=urls_allowed(), output_dir=folder_paths.get_output_directory()
    )


# ---------------------------------------------------------------- loaders (lazy heavy deps)


def load_image(path: str) -> Any:
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img = img.convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.copy())[None]


def size_of(pixels: Any) -> tuple[int, int]:
    """(width, height) of a loaded IMAGE [batch, height, width, channels] or MASK [batch, height, width]."""
    return int(pixels.shape[2]), int(pixels.shape[1])


# A drawn mask is grown by MASK_GROW_PX and feathered with a Gaussian of MASK_FEATHER_SIGMA pixels on the
# edit canvas (about 2048 x 2048): the painted area stays fully repainted, and its edge fades over about
# a latent cell (16 px) so the repainted area blends into what is kept, in the sampler and in the composite.
MASK_GROW_PX = 8
MASK_FEATHER_SIGMA = 6.0


def load_mask(path: str) -> Any:
    """A mask file -> MASK [1, height, width] in 0..1 at the file's own size; 1 = repaint.

    An opaque image is read by luminance (white repaints). An image with any non-opaque pixel is read by
    its alpha (what is drawn, opaque, repaints).
    """
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    with Image.open(path) as img:
        rgba = ImageOps.exif_transpose(img).convert("RGBA")
    alpha = rgba.getchannel("A")
    channel = alpha if alpha.getextrema()[0] < 255 else rgba.convert("L")
    return torch.from_numpy(np.asarray(channel, dtype=np.float32).copy() / 255.0)[None]


def fit_canvas(image: Any, width: int, height: int) -> Any:
    """IMAGE resized to width x height with Lanczos (what the text encoder does to a reference image)."""
    import numpy as np
    import torch
    from PIL import Image

    if size_of(image) == (width, height):
        return image
    pixels = np.clip(np.rint(255.0 * image[0].cpu().numpy()), 0, 255).astype(np.uint8)
    resized = Image.fromarray(pixels).resize((width, height), resample=Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(resized, dtype=np.float32).copy() / 255.0)[None]


# Inpaint: the edit model reads its reference image 1 (vision tokens and reference latents) and paints what it sees
# there back into the repainted area, whatever the prompt asks (measured on the GPU: the output equalled the input;
# with that area grey in image 1 the prompt was painted there). So the image 1 it is given has the repainted area
# blanked: where the fitted mask is above MASK_BLANK_LEVEL, the pixels are MASK_BLANK_GREY. The canvas the kept part
# comes from (the latent it is sampled from, the composite) stays the original image.
MASK_BLANK_LEVEL = 0.5
MASK_BLANK_GREY = 0.5


def blank_masked(image: Any, mask: Any) -> Any:
    """IMAGE [1, h, w, 3] with the pixels where MASK [1, h, w] (the same size) is above MASK_BLANK_LEVEL set to MASK_BLANK_GREY."""
    import torch

    return torch.where((mask > MASK_BLANK_LEVEL)[..., None], torch.full_like(image, MASK_BLANK_GREY), image)


def fit_mask(mask: Any, width: int, height: int) -> Any:
    """MASK resized to width x height, grown by MASK_GROW_PX and feathered (see above)."""
    import math

    import torch
    import torch.nn.functional as F

    m = F.interpolate(mask[None], size=(height, width), mode="bilinear", align_corners=False, antialias=True)
    m = F.max_pool2d(m, kernel_size=2 * MASK_GROW_PX + 1, stride=1, padding=MASK_GROW_PX)
    radius = math.ceil(3 * MASK_FEATHER_SIGMA)
    x = torch.arange(-radius, radius + 1, dtype=m.dtype)
    kernel = torch.exp(-(x * x) / (2 * MASK_FEATHER_SIGMA**2))
    kernel = kernel / kernel.sum()
    m = F.conv2d(F.pad(m, (radius, radius, 0, 0), mode="replicate"), kernel.view(1, 1, 1, -1))
    m = F.conv2d(F.pad(m, (0, 0, radius, radius), mode="replicate"), kernel.view(1, 1, -1, 1))
    return m[0].clamp(0.0, 1.0)


def load_audio(path: str, max_seconds: float) -> dict[str, Any] | None:
    """-> ComfyUI AUDIO dict, stereo, at most max_seconds long; None when file has no audio."""
    import av
    import numpy as np
    import torch

    with av.open(path) as container:
        if not container.streams.audio:
            return None
        stream = container.streams.audio[0]
        sample_rate = stream.codec_context.sample_rate or 48000
        limit = int(max_seconds * sample_rate)
        resampler = av.AudioResampler(format="fltp", layout="stereo", rate=sample_rate)
        chunks, total = [], 0
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray())
                total += chunks[-1].shape[1]
            if total >= limit:
                break
        else:
            for out in resampler.resample(None):
                chunks.append(out.to_ndarray())
        if not chunks:
            return None
        wav = torch.from_numpy(np.concatenate(chunks, axis=1)[:, :limit].astype(np.float32))
    return {"waveform": wav[None], "sample_rate": sample_rate}


def _decode_size(width: int, height: int, max_long: int, max_short: int) -> tuple[int, int]:
    long_side, short_side = max(width, height), min(width, height)
    scale = min(1.0, max_long / long_side, max_short / short_side)
    return max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)


def load_video_frames(path: str, *, fps: int, max_frames: int, max_long: int, max_short: int) -> Any:
    """Decode at `fps` (sample-and-hold), downscaled to fit max_long x max_short, at most max_frames."""
    import av
    import numpy as np
    import torch

    frames = []
    with av.open(path) as container:
        if not container.streams.video:
            raise RouterError(f"no video stream in {os.path.basename(path)}")
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        rate = float(stream.average_rate or fps)
        size = None
        t0 = None
        held = None
        last_t = 0.0
        k = 0  # next output frame index, at time k / fps
        for i, frame in enumerate(container.decode(stream)):
            t = frame.time if frame.time is not None else i / rate
            if t0 is None:
                t0 = t
            t -= t0
            while held is not None and k / fps < t - 1e-6 and len(frames) < max_frames:
                frames.append(held)
                k += 1
            if len(frames) >= max_frames:
                break
            if size is None:
                size = _decode_size(frame.width, frame.height, max_long, max_short)
            arr = frame.to_ndarray(format="rgb24", width=size[0], height=size[1])
            rot = int(round(frame.rotation // 90)) % 4 if getattr(frame, "rotation", 0) else 0
            held = np.rot90(arr, k=rot, axes=(0, 1)) if rot else arr
            last_t = t
        if held is not None:
            end = last_t + 1.0 / rate
            while k / fps < end - 1e-6 and len(frames) < max_frames:
                frames.append(held)
                k += 1
    if not frames:
        raise RouterError(f"could not decode any frame from {os.path.basename(path)}")
    return torch.from_numpy(np.stack(frames).astype(np.float32) / 255.0)
