"""Pure-stdlib BF16 GGUF -> safetensors split-layout converter with reuse markers."""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
from pathlib import Path
from typing import Any, Callable

CHUNK_SIZE = 8 * 1024 * 1024  # 8 MiB streaming copy chunks
PROGRESS_STEP_BYTES = 256 * 1024 * 1024  # Progress update cadence (256 MiB)

_GGUF_INDEX_SCRIPT = (
    "import sys, json\n"
    "from gguf import GGUFReader\n"
    "r = GGUFReader(sys.argv[1])\n"
    'print(json.dumps([{"name": t.name, "type": t.tensor_type.name, '
    '"shape": [int(x) for x in t.shape], "n_bytes": int(t.n_bytes), '
    '"offset": int(t.data_offset)} for t in r.tensors]))\n'
)


class ConvertError(RuntimeError):
    """Raised when GGUF indexing, validation, conversion, or hash verification fails."""


def sha256_marker_path(path: Path) -> Path:
    """Return the sidecar verification marker path for `path`."""
    return path.with_name(f"{path.name}.sha256")


def compute_file_sha256(path: Path, *, chunk_size: int = CHUNK_SIZE) -> tuple[int, str]:
    """Stream-hash a file and return `(byte_size, hex_sha256)`."""
    hasher = hashlib.sha256()
    total = 0
    with path.open("rb") as fp:
        while True:
            chunk = fp.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
            total += len(chunk)
    return total, hasher.hexdigest()


def write_sha256_marker(path: Path, *, size: int, sha256: str) -> Path:
    """Atomically persist a verified sidecar marker bound to `(size, mtime_ns, sha256)`."""
    st = path.stat()
    marker = sha256_marker_path(path)
    tmp = marker.with_name(f"{marker.name}.tmp")
    payload = json.dumps(
        {"size": int(size), "sha256": sha256.lower(), "mtime_ns": int(st.st_mtime_ns)},
        separators=(",", ":"),
    ).encode("utf-8")
    tmp.write_bytes(payload)
    os.replace(tmp, marker)
    return marker


def read_sha256_marker(path: Path) -> dict[str, Any] | None:
    """Read sidecar marker if present and structurally valid; return None otherwise."""
    marker = sha256_marker_path(path)
    if not marker.is_file():
        return None
    try:
        data = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    size = data.get("size")
    mtime_ns = data.get("mtime_ns")
    digest = data.get("sha256")
    if (
        isinstance(size, bool)
        or not isinstance(size, int)
        or isinstance(mtime_ns, bool)
        or not isinstance(mtime_ns, int)
        or not isinstance(digest, str)
        or len(digest) != 64
    ):
        return None
    try:
        int(digest, 16)
    except ValueError:
        return None
    return {"size": size, "mtime_ns": mtime_ns, "sha256": digest.lower()}


def file_matches_verified(
    path: Path,
    *,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    verify_if_no_marker: bool = True,
) -> tuple[bool, int, str | None]:
    """Check whether `path` is already present and matches expected size/hash (Decision #13).

    Fast path: if sidecar `.sha256` matches current `(st_size, st_mtime_ns)` and expected hash,
    returns `(True, st_size, sha256)` in O(1) without hashing gigabytes again.
    Fallback: if marker is absent/stale and `expected_sha256` is given (and `verify_if_no_marker`),
    computes SHA256 once and writes a fresh marker on match.
    """
    if not path.is_file():
        return False, 0, None
    st = path.stat()
    if expected_bytes is not None and st.st_size != expected_bytes:
        return False, st.st_size, None

    norm_expected = expected_sha256.lower() if expected_sha256 is not None else None
    marker = read_sha256_marker(path)
    if (
        marker is not None
        and marker["size"] == st.st_size
        and marker["mtime_ns"] == st.st_mtime_ns
    ):
        if norm_expected is None or marker["sha256"] == norm_expected:
            return True, st.st_size, marker["sha256"]
        return False, st.st_size, marker["sha256"]

    if norm_expected is not None and verify_if_no_marker:
        actual_bytes, digest = compute_file_sha256(path)
        if expected_bytes is not None and actual_bytes != expected_bytes:
            return False, actual_bytes, digest
        if digest == norm_expected:
            write_sha256_marker(path, size=actual_bytes, sha256=digest)
            return True, actual_bytes, digest
        return False, actual_bytes, digest

    return False, st.st_size, None


def index_gguf(src_path: Path, venv_python: Path) -> list[dict[str, Any]]:
    """Invoke `venv_python` with the 5-line GGUFReader script to extract tensor metadata."""
    proc = subprocess.run(
        [str(venv_python), "-c", _GGUF_INDEX_SCRIPT, str(src_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout).strip()
        raise ConvertError(f"读取 GGUF 索引失败（code {proc.returncode}）：{err}")
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise ConvertError(f"GGUF 索引输出不是合法 JSON：{exc}") from exc
    if not isinstance(parsed, list):
        raise ConvertError(f"GGUF 索引输出必须是数组，实际为 {type(parsed).__name__}")
    return parsed


def build_safetensors_header(
    tensors: list[dict[str, Any]],
) -> tuple[bytes, list[dict[str, Any]], int]:
    """Validate BF16 split-layout tensor index and build 8-byte-aligned safetensors header.

    Preserves split layout (zero tensor fusing):
    - `"__metadata__": {"format": "pt"}` inserted first (`sort_keys=False`)
    - Tensors ordered strictly by ascending `name`
    - GGML shapes reversed (`list(reversed(shape))`) for PyTorch row-major order
    - Compact JSON space-padded (`b" "`) to an 8-byte boundary, prefixed by `<Q` length
    """
    if not isinstance(tensors, list) or not tensors:
        raise ConvertError("GGUF 索引为空，无法构建 safetensors 头")

    seen: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(tensors):
        if not isinstance(item, dict):
            raise ConvertError(f"GGUF 张量项 [{idx}] 不是对象")
        name = item.get("name")
        if not isinstance(name, str) or not name:
            raise ConvertError(f"GGUF 张量项 [{idx}] 缺少合法名称")
        if name == "__metadata__":
            raise ConvertError("GGUF 张量名不能为保留键 '__metadata__'")
        if name in seen:
            raise ConvertError(f"GGUF 存在重复张量名：{name!r}")
        seen.add(name)

        ttype = item.get("type")
        if ttype != "BF16":
            raise ConvertError(f"张量 {name!r} 类型为 {ttype!r}，仅支持纯 BF16 拆开布局")

        shape = item.get("shape")
        if (
            not isinstance(shape, list)
            or not shape
            or any(isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in shape)
        ):
            raise ConvertError(f"张量 {name!r} shape 无效：{shape!r}")

        n_bytes = item.get("n_bytes")
        if isinstance(n_bytes, bool) or not isinstance(n_bytes, int) or n_bytes <= 0:
            raise ConvertError(f"张量 {name!r} n_bytes 无效：{n_bytes!r}")
        expected_tensor_bytes = 2 * math.prod(shape)
        if n_bytes != expected_tensor_bytes:
            raise ConvertError(
                f"张量 {name!r} 字节数不匹配：n_bytes={n_bytes}，BF16 shape {shape} 应为 {expected_tensor_bytes}"
            )

        offset = item.get("offset")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ConvertError(f"张量 {name!r} offset 无效：{offset!r}")

        validated.append(
            {
                "name": name,
                "type": "BF16",
                "shape": list(shape),
                "n_bytes": n_bytes,
                "offset": offset,
            }
        )

    sorted_tensors = sorted(validated, key=lambda t: t["name"])
    header: dict[str, Any] = {"__metadata__": {"format": "pt"}}
    cursor = 0
    for tensor in sorted_tensors:
        end = cursor + tensor["n_bytes"]
        header[tensor["name"]] = {
            "dtype": "BF16",
            "shape": list(reversed(tensor["shape"])),
            "data_offsets": [cursor, end],
        }
        cursor = end

    raw_json = json.dumps(
        header, separators=(",", ":"), ensure_ascii=False, sort_keys=False
    ).encode("utf-8")
    pad = (-len(raw_json)) % 8
    padded_header = raw_json + (b" " * pad)
    prefix_and_header = struct.pack("<Q", len(padded_header)) + padded_header
    total_bytes = len(prefix_and_header) + cursor
    return prefix_and_header, sorted_tensors, total_bytes


def convert_gguf_bf16_to_safetensors(
    src_path: Path,
    dst_path: Path,
    *,
    venv_python: Path,
    expected_bytes: int | None = None,
    expected_sha256: str | None = None,
    remove_source: bool = True,
    progress_fn: Callable[[str], None] | None = None,
    index_fn: Callable[[Path, Path], list[dict[str, Any]]] | None = None,
    chunk_size: int = CHUNK_SIZE,
) -> tuple[int, str]:
    """Convert a pure-BF16 split-layout GGUF file into safetensors deterministically.

    Decision #13 reuse-first: if `dst_path` already exists and matches `expected_bytes`
    + verified SHA256 marker (or computed SHA256), skips conversion immediately.
    """
    src = Path(src_path)
    dst = Path(dst_path)

    matched, existing_size, existing_sha = file_matches_verified(
        dst,
        expected_bytes=expected_bytes,
        expected_sha256=expected_sha256,
    )
    if matched and existing_sha is not None:
        if remove_source and src.is_file():
            src.unlink()
        if progress_fn is not None:
            progress_fn("已命中校验缓存，跳过转换")
        return existing_size, existing_sha

    if not src.is_file():
        raise ConvertError(f"源 GGUF 文件不存在：{src}")

    src_size = src.stat().st_size
    tensors = (index_fn or index_gguf)(src, Path(venv_python))
    prefix_and_header, sorted_tensors, planned_bytes = build_safetensors_header(tensors)

    if expected_bytes is not None and planned_bytes != expected_bytes:
        raise ConvertError(
            f"计划产物字节数不符：预期 {expected_bytes} B，实际计算 {planned_bytes} B"
        )
    for tensor in sorted_tensors:
        if tensor["offset"] + tensor["n_bytes"] > src_size:
            raise ConvertError(
                f"张量 {tensor['name']!r} 越界：offset={tensor['offset']} + "
                f"n_bytes={tensor['n_bytes']} > 源文件大小 {src_size}"
            )

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    hasher = hashlib.sha256()
    written = 0
    next_report = PROGRESS_STEP_BYTES

    try:
        with src.open("rb") as src_fp, tmp.open("wb") as dst_fp:
            dst_fp.write(prefix_and_header)
            hasher.update(prefix_and_header)
            written += len(prefix_and_header)

            for idx, tensor in enumerate(sorted_tensors, start=1):
                src_fp.seek(tensor["offset"])
                remaining = tensor["n_bytes"]
                while remaining > 0:
                    buf = src_fp.read(min(chunk_size, remaining))
                    if not buf:
                        raise ConvertError(
                            f"读取张量 {tensor['name']!r} 提前遇到 EOF（尚余 {remaining} B）"
                        )
                    dst_fp.write(buf)
                    hasher.update(buf)
                    written += len(buf)
                    remaining -= len(buf)
                    if progress_fn is not None and written >= next_report:
                        pct = (written / planned_bytes) * 100.0
                        progress_fn(
                            f"转换中 {idx}/{len(sorted_tensors)} 张量 · {pct:.0f}%"
                        )
                        next_report = written + PROGRESS_STEP_BYTES

            dst_fp.flush()
            os.fsync(dst_fp.fileno())

        if written != planned_bytes:
            raise ConvertError(f"写入字节数异常：预期 {planned_bytes} B，实际 {written} B")
        digest = hasher.hexdigest()
        if expected_sha256 is not None and digest != expected_sha256.lower():
            raise ConvertError(
                f"转换产物 SHA256 不匹配：预期 {expected_sha256.lower()}，实际 {digest}"
            )

        os.replace(tmp, dst)
        write_sha256_marker(dst, size=written, sha256=digest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise

    if remove_source and src.is_file():
        src.unlink()
    if progress_fn is not None:
        progress_fn(f"转换完成（{len(sorted_tensors)} 张量）")
    return written, digest
