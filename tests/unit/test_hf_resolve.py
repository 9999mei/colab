"""Unit tests for manager/hf_resolve.py with a fake opener (no network)."""

from __future__ import annotations

import email.message
import socket
import unittest
import urllib.error
from typing import Any

from manager.hf_resolve import (
    FileMeta,
    ResolveError,
    Resolver,
    fetch_file_meta,
    fetch_revision_commit,
)

COMMIT = "aacf31a6d48e707f352ecba714cee0680da3479b"
SHA256 = "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"
GIT_SHA1 = "4f2c4a1d0b7e9f8a6c5d3e2b1a0f9e8d7c6b5a49"


def _headers(**pairs: str) -> email.message.Message:
    msg = email.message.Message()
    for key, value in pairs.items():
        msg[key.replace("_", "-")] = value  # lower-case names, as HTTP/2 sends them
    return msg


LFS = _headers(x_repo_commit=COMMIT, x_linked_size="675509688", x_linked_etag=f'"{SHA256}"')


class _Resp:
    def __init__(self, headers: email.message.Message) -> None:
        self.headers = headers

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *_exc: Any) -> None:
        return None


class _Opener:
    """Answers HEAD requests from a queue: a Message (200), (status, Message) as HTTPError, or an exception."""

    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.requests: list[tuple[str, str, float]] = []

    def open(self, request: Any, timeout: float = 0.0) -> Any:
        self.requests.append((request.get_method(), request.full_url, timeout))
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        if isinstance(answer, tuple):
            status, headers = answer
            raise urllib.error.HTTPError(request.full_url, status, "x", headers, None)
        return _Resp(answer)


class TestHfResolve(unittest.TestCase):
    def test_lfs_file_from_redirect_or_200_gives_commit_size_sha256(self) -> None:
        for answer in ((302, LFS), LFS):
            opener = _Opener(answer)
            meta = fetch_file_meta(
                "Comfy-Org/Qwen-Image-2.1", "vae/qwen_image_2.1_vae_bf16.safetensors", "", opener=opener
            )
            self.assertEqual(meta, FileMeta(commit=COMMIT, size=675509688, sha256=SHA256))
            self.assertEqual(
                opener.requests,
                [(
                    "HEAD",
                    "https://huggingface.co/Comfy-Org/Qwen-Image-2.1/resolve/main/vae/qwen_image_2.1_vae_bf16.safetensors",
                    20.0,
                )],
            )

    def test_branch_with_slash_is_one_url_segment(self) -> None:
        opener = _Opener((302, LFS))
        fetch_file_meta("o/r", "dir/a b.safetensors", "refs/pr/1", opener=opener)
        self.assertEqual(opener.requests[0][1], "https://huggingface.co/o/r/resolve/refs%2Fpr%2F1/dir/a%20b.safetensors")

    def test_file_outside_lfs_has_no_sha256(self) -> None:
        not_lfs = _headers(x_repo_commit=COMMIT, etag=f'"{GIT_SHA1}"', content_length="1234")
        sha1_linked = _headers(x_repo_commit=COMMIT, x_linked_size="1234", x_linked_etag=f'"{GIT_SHA1}"')
        for headers in (not_lfs, sha1_linked):
            with self.assertRaises(ResolveError) as ctx:
                fetch_file_meta("o/r", "README.md", COMMIT, opener=_Opener(headers))
            self.assertIn("不在 LFS", ctx.exception.message)
            self.assertFalse(ctx.exception.retryable)

    def test_errors_are_reasons_and_only_limits_and_timeouts_retry(self) -> None:
        cases = [
            ((401, _headers(x_error_code="GatedRepo")), "受限仓库", False),
            ((403, _headers()), "受限仓库", False),
            ((404, _headers(x_error_code="EntryNotFound")), "文件不存在", False),
            ((404, _headers(x_error_code="RevisionNotFound")), "版本不存在", False),
            ((401, _headers(x_error_code="RepoNotFound")), "仓库不存在", False),
            ((429, _headers()), "限流", True),
            ((503, _headers()), "暂时不可用", True),
            (socket.timeout("timed out"), "超时", True),
            (urllib.error.URLError("nodename nor servname provided"), "无法连接", True),
            (_headers(x_linked_size="1", x_linked_etag=SHA256), "未返回提交哈希", False),
        ]
        for answer, text, retryable in cases:
            with self.subTest(text=text), self.assertRaises(ResolveError) as ctx:
                fetch_file_meta("o/r", "f.safetensors", "main", opener=_Opener(answer))
            self.assertIn(text, ctx.exception.message)
            self.assertEqual(ctx.exception.retryable, retryable)

    def test_vllm_revision_resolves_through_config_json(self) -> None:
        opener = _Opener((307, _headers(x_repo_commit=COMMIT)))
        self.assertEqual(fetch_revision_commit("Qwen/Qwen3-8B-FP8", None, opener=opener), COMMIT)
        self.assertEqual(opener.requests[0][1], "https://huggingface.co/Qwen/Qwen3-8B-FP8/resolve/main/config.json")

    def test_cache_keeps_only_commit_pinned_results_and_never_errors(self) -> None:
        opener = _Opener((302, LFS), (302, LFS), (302, LFS), (429, _headers()), (302, LFS))
        resolver = Resolver(opener=opener)
        resolver.file("o/r", "f", COMMIT)
        resolver.file("o/r", "f", COMMIT)  # pinned: served from cache
        self.assertEqual(len(opener.requests), 1)
        resolver.file("o/r", "f", "main")
        resolver.file("o/r", "f", "main")  # branch: asked every time
        self.assertEqual(len(opener.requests), 3)
        with self.assertRaises(ResolveError):
            resolver.file("o/r", "g", COMMIT)
        self.assertEqual(resolver.file("o/r", "g", COMMIT).commit, COMMIT)  # error was not remembered
        self.assertEqual(len(opener.requests), 5)

        rev_opener = _Opener((302, _headers(x_repo_commit=COMMIT)))
        rev = Resolver(opener=rev_opener)
        rev.revision("o/r", COMMIT)
        rev.revision("o/r", COMMIT)
        self.assertEqual(len(rev_opener.requests), 1)


if __name__ == "__main__":
    unittest.main()
