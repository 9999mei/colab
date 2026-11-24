"""Unit tests for pure-stdlib BF16 GGUF -> safetensors split-layout converter."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from agent.convert import (
    ConvertError,
    build_safetensors_header,
    compute_file_sha256,
    convert_gguf_bf16_to_safetensors,
    file_matches_verified,
    sha256_marker_path,
    write_sha256_marker,
)


def _make_synthetic_gguf(path: Path) -> tuple[list[dict], dict[str, bytes]]:
    """Create a synthetic raw binary with unsorted BF16 tensors at arbitrary offsets."""
    # Intentionally unsorted names & non-zero leading header padding.
    payloads = {
        "z_layer.weight": bytes(range(16)),  # GGML shape [2, 4] -> PyTorch [4, 2] (16 B)
        "a_norm.weight": bytes(range(100, 108)),  # GGML shape [4] -> PyTorch [4] (8 B)
        "m_proj.weight": bytes(range(200, 212)),  # GGML shape [3, 2] -> PyTorch [2, 3] (12 B)
    }
    blob = bytearray(b"\x00" * 32)  # simulated GGUF header bytes
    index: list[dict] = []
    shapes = {
        "z_layer.weight": [2, 4],
        "a_norm.weight": [4],
        "m_proj.weight": [3, 2],
    }
    for name in ("z_layer.weight", "a_norm.weight", "m_proj.weight"):
        offset = len(blob)
        raw = payloads[name]
        blob.extend(raw)
        blob.extend(b"\xff" * 4)  # inter-tensor gap padding
        index.append(
            {
                "name": name,
                "type": "BF16",
                "shape": shapes[name],
                "n_bytes": len(raw),
                "offset": offset,
            }
        )
    path.write_bytes(bytes(blob))
    return index, payloads


def _build_qwen_image_297_index() -> list[dict]:
    """Deterministic 297-tensor BF16 split-layout descriptor matching Qwen-Image 2.1 UC GGUF."""
    non_block = [
        ("img_in.weight", [64, 4096], 524288),
        ("modulation.1.weight", [4096, 16384], 134217728),
        ("time_text_embed.timestep_embedder.linear_1.weight", [256, 4096], 2097152),
        ("time_text_embed.timestep_embedder.linear_2.weight", [4096, 4096], 33554432),
        ("txt_in.in_layer.weight", [4096, 4096], 33554432),
        ("txt_in.out_layer.weight", [4096, 4096], 33554432),
        ("txt_in.text_norm.weight", [4096], 8192),
        ("norm_out.linear.weight", [4096, 4096], 33554432),
        ("proj_out.weight", [4096, 64], 524288),
    ]
    per_block = [
        ("attn.norm_k.weight", [128], 256),
        ("attn.norm_q.weight", [128], 256),
        ("attn.to_k.weight", [4096, 4096], 33554432),
        ("attn.to_out.0.weight", [4096, 4096], 33554432),
        ("attn.to_q.weight", [4096, 4096], 33554432),
        ("attn.to_v.weight", [4096, 4096], 33554432),
        ("img_mlp.gate_layer.weight", [4096, 12288], 100663296),
        ("img_mlp.out.weight", [12288, 4096], 100663296),
        ("img_mlp.proj.weight", [4096, 12288], 100663296),
    ]
    out: list[dict] = []
    offset = 23328
    for name, shape, n_bytes in non_block:
        out.append({"name": name, "type": "BF16", "shape": shape, "n_bytes": n_bytes, "offset": offset})
        offset += n_bytes
    for blk in range(32):
        for suffix, shape, n_bytes in per_block:
            out.append(
                {
                    "name": f"transformer_blocks.{blk}.{suffix}",
                    "type": "BF16",
                    "shape": shape,
                    "n_bytes": n_bytes,
                    "offset": offset,
                }
            )
            offset += n_bytes
    return out


class TestConvert(unittest.TestCase):
    def test_convert_split_layout_header_alignment_and_exact_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            dst = Path(td) / "out" / "model.safetensors"
            index, payloads = _make_synthetic_gguf(src)

            # Use tiny chunk_size=5 to exercise multi-chunk streaming across tensor sizes.
            size, digest = convert_gguf_bf16_to_safetensors(
                src,
                dst,
                venv_python=Path("/nonexistent/py"),
                remove_source=False,
                index_fn=lambda _s, _p: index,
                chunk_size=5,
            )

            self.assertTrue(src.is_file())
            self.assertTrue(dst.is_file())
            self.assertTrue(sha256_marker_path(dst).is_file())

            raw = dst.read_bytes()
            self.assertEqual(size, len(raw))
            self.assertEqual(digest, hashlib.sha256(raw).hexdigest())

            hdr_len = struct.unpack("<Q", raw[:8])[0]
            self.assertEqual(hdr_len % 8, 0)
            hdr_bytes = raw[8 : 8 + hdr_len]
            # Confirm __metadata__ is emitted FIRST (sort_keys=False) and padded with spaces.
            self.assertTrue(hdr_bytes.startswith(b'{"__metadata__":{"format":"pt"},'))
            hdr = json.loads(hdr_bytes.decode("utf-8"))
            keys = list(hdr.keys())
            self.assertEqual(keys, ["__metadata__", "a_norm.weight", "m_proj.weight", "z_layer.weight"])
            self.assertEqual(hdr["a_norm.weight"]["shape"], [4])
            self.assertEqual(hdr["m_proj.weight"]["shape"], [2, 3])
            self.assertEqual(hdr["z_layer.weight"]["shape"], [4, 2])

            data_start = 8 + hdr_len
            for name in ("a_norm.weight", "m_proj.weight", "z_layer.weight"):
                a, b = hdr[name]["data_offsets"]
                self.assertEqual(raw[data_start + a : data_start + b], payloads[name])

    def test_empirical_297_tensor_header_matches_verified_sha256_and_size(self) -> None:
        idx = _build_qwen_image_297_index()
        self.assertEqual(len(idx), 297)
        prefix_and_header, sorted_tensors, total_bytes = build_safetensors_header(idx)
        hdr_len = struct.unpack("<Q", prefix_and_header[:8])[0]
        self.assertEqual(len(sorted_tensors), 297)
        self.assertEqual(hdr_len, 35104)
        self.assertEqual(total_bytes, 14230284584)
        self.assertTrue(
            hashlib.sha256(prefix_and_header).hexdigest().startswith("577452321f5fb193")
        )

    def test_remove_source_only_after_success(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            dst = Path(td) / "model.safetensors"
            index, _ = _make_synthetic_gguf(src)

            size, digest = convert_gguf_bf16_to_safetensors(
                src,
                dst,
                venv_python=Path("/nonexistent/py"),
                remove_source=True,
                index_fn=lambda _s, _p: index,
            )
            self.assertFalse(src.exists())
            self.assertEqual(dst.stat().st_size, size)
            self.assertEqual(compute_file_sha256(dst), (size, digest))

    def test_reuse_skips_conversion_when_verified_marker_present(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            dst = Path(td) / "model.safetensors"
            index, _ = _make_synthetic_gguf(src)

            size1, sha1 = convert_gguf_bf16_to_safetensors(
                src,
                dst,
                venv_python=Path("/nonexistent/py"),
                remove_source=True,
                index_fn=lambda _s, _p: index,
            )
            self.assertFalse(src.exists())

            # Second run: even with source deleted and index_fn raising, reuse succeeds immediately.
            def _boom(_s: Path, _p: Path) -> list[dict]:
                raise AssertionError("index_fn must not be called when reusing verified target")

            notes: list[str] = []
            size2, sha2 = convert_gguf_bf16_to_safetensors(
                src,
                dst,
                venv_python=Path("/nonexistent/py"),
                expected_bytes=size1,
                expected_sha256=sha1,
                remove_source=True,
                progress_fn=notes.append,
                index_fn=_boom,
            )
            self.assertEqual((size2, sha2), (size1, sha1))
            self.assertTrue(any("跳过" in n for n in notes))

    def test_reuse_verifies_hash_when_marker_missing_and_cleans_lingering_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            dst = Path(td) / "model.safetensors"
            index, _ = _make_synthetic_gguf(src)

            size1, sha1 = convert_gguf_bf16_to_safetensors(
                src,
                dst,
                venv_python=Path("/nonexistent/py"),
                remove_source=False,
                index_fn=lambda _s, _p: index,
            )
            # Remove sidecar marker; src still lingers.
            sha256_marker_path(dst).unlink()
            self.assertTrue(src.is_file())

            size2, sha2 = convert_gguf_bf16_to_safetensors(
                src,
                dst,
                venv_python=Path("/nonexistent/py"),
                expected_bytes=size1,
                expected_sha256=sha1,
                remove_source=True,
                index_fn=lambda _s, _p: (_ for _ in ()).throw(AssertionError("should reuse")),
            )
            self.assertEqual((size2, sha2), (size1, sha1))
            self.assertTrue(sha256_marker_path(dst).is_file())
            self.assertFalse(src.exists())

    def test_corrupted_existing_target_triggers_reconversion(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            dst = Path(td) / "model.safetensors"
            index, _ = _make_synthetic_gguf(src)

            size1, sha1 = convert_gguf_bf16_to_safetensors(
                src,
                dst,
                venv_python=Path("/nonexistent/py"),
                remove_source=False,
                index_fn=lambda _s, _p: index,
            )
            # Corrupt dst with same byte length and bump mtime so marker goes stale.
            corrupt = bytearray(dst.read_bytes())
            corrupt[-1] ^= 0xFF
            dst.write_bytes(bytes(corrupt))
            os.utime(dst, ns=(dst.stat().st_atime_ns, dst.stat().st_mtime_ns + 1_000_000))

            calls = 0

            def _idx(s: Path, p: Path) -> list[dict]:
                nonlocal calls
                calls += 1
                return index

            size2, sha2 = convert_gguf_bf16_to_safetensors(
                src,
                dst,
                venv_python=Path("/nonexistent/py"),
                expected_bytes=size1,
                expected_sha256=sha1,
                remove_source=False,
                index_fn=_idx,
            )
            self.assertEqual(calls, 1)
            self.assertEqual((size2, sha2), (size1, sha1))

    def test_expected_sha256_mismatch_cleans_tmp_and_preserves_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            dst = Path(td) / "model.safetensors"
            index, _ = _make_synthetic_gguf(src)

            with self.assertRaises(ConvertError) as ctx:
                convert_gguf_bf16_to_safetensors(
                    src,
                    dst,
                    venv_python=Path("/nonexistent/py"),
                    expected_sha256="0" * 64,
                    remove_source=True,
                    index_fn=lambda _s, _p: index,
                )
            self.assertIn("SHA256", str(ctx.exception))
            self.assertTrue(src.is_file())
            self.assertFalse(dst.exists())
            self.assertFalse(dst.with_name(f"{dst.name}.tmp").exists())

    def test_expected_bytes_mismatch_rejected_before_copy(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "src.gguf"
            dst = Path(td) / "model.safetensors"
            index, _ = _make_synthetic_gguf(src)

            with self.assertRaises(ConvertError) as ctx:
                convert_gguf_bf16_to_safetensors(
                    src,
                    dst,
                    venv_python=Path("/nonexistent/py"),
                    expected_bytes=999999,
                    remove_source=True,
                    index_fn=lambda _s, _p: index,
                )
            self.assertIn("字节数", str(ctx.exception))
            self.assertTrue(src.is_file())
            self.assertFalse(dst.exists())

    def test_rejects_non_bf16_tensor(self) -> None:
        bad = [{"name": "w", "type": "Q8_0", "shape": [4], "n_bytes": 8, "offset": 0}]
        with self.assertRaises(ConvertError) as ctx:
            build_safetensors_header(bad)
        self.assertIn("BF16", str(ctx.exception))

    def test_rejects_duplicate_tensor_name(self) -> None:
        dup = [
            {"name": "w", "type": "BF16", "shape": [2], "n_bytes": 4, "offset": 0},
            {"name": "w", "type": "BF16", "shape": [2], "n_bytes": 4, "offset": 4},
        ]
        with self.assertRaises(ConvertError) as ctx:
            build_safetensors_header(dup)
        self.assertIn("重复", str(ctx.exception))

    def test_rejects_shape_nbytes_mismatch_and_source_oob(self) -> None:
        bad_shape = [{"name": "w", "type": "BF16", "shape": [2, 2], "n_bytes": 6, "offset": 0}]
        with self.assertRaises(ConvertError):
            build_safetensors_header(bad_shape)

        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "tiny.gguf"
            src.write_bytes(b"\x00" * 4)
            oob = [{"name": "w", "type": "BF16", "shape": [4], "n_bytes": 8, "offset": 2}]
            with self.assertRaises(ConvertError) as ctx:
                convert_gguf_bf16_to_safetensors(
                    src,
                    Path(td) / "out.safetensors",
                    venv_python=Path("/nonexistent/py"),
                    index_fn=lambda _s, _p: oob,
                )
            self.assertIn("越界", str(ctx.exception))

    def test_file_matches_verified_helper_detects_marker_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "weights.safetensors"
            p.write_bytes(b"hello world")
            size, digest = compute_file_sha256(p)
            write_sha256_marker(p, size=size, sha256=digest)

            ok, sz, sh = file_matches_verified(p, expected_bytes=size, expected_sha256=digest)
            self.assertTrue(ok)
            self.assertEqual((sz, sh), (size, digest))

            ok2, _, _ = file_matches_verified(p, expected_bytes=size, expected_sha256="f" * 64)
            self.assertFalse(ok2)
