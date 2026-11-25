"""HuggingFace file metadata: the commit, size, and sha256 of one repository file (logic layer).

One HEAD request on `https://huggingface.co/<repo>/resolve/<revision>/<path>`, redirects not
followed: the response carries `X-Repo-Commit` (the commit the revision resolves to) and, for files
stored in LFS/Xet, `X-Linked-Size` and `X-Linked-ETag` (the file's sha256). A file outside LFS has a
40-hex git SHA-1 as its etag, which is not a sha256, so it is a reason, never a value.
"""

from __future__ import annotations

import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

HF_ENDPOINT = "https://huggingface.co"
USER_AGENT = "colab-manager/1"
_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
# A repository's metadata file every vLLM-loadable (transformers) repository has; resolving it
# turns a typed branch / tag / blank revision into the commit.
VLLM_REVISION_PROBE_FILE = "config.json"


@dataclass(frozen=True)
class FileMeta:
    commit: str
    size: int
    sha256: str


class ResolveError(Exception):
    """A reason one file (or revision) cannot be resolved; `retryable` for rate limits and timeouts."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.retryable = retryable


class Opener(Protocol):
    def open(self, request: urllib.request.Request, timeout: float = ...) -> Any: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ANN001, D401
        return None  # urllib then raises HTTPError carrying the redirect's own headers


def default_opener() -> Opener:
    return urllib.request.build_opener(_NoRedirect())


def is_commit(revision: str | None) -> bool:
    return isinstance(revision, str) and bool(_HEX40_RE.match(revision))


def _resolve_url(repo: str, revision: str, path: str) -> str:
    repo_q = "/".join(urllib.parse.quote(part, safe="") for part in repo.strip("/").split("/"))
    rev_q = urllib.parse.quote(revision, safe="")
    path_q = "/".join(urllib.parse.quote(part, safe="") for part in path.strip("/").split("/"))
    return f"{HF_ENDPOINT}/{repo_q}/resolve/{rev_q}/{path_q}"


def _error_for_status(status: int, headers: Mapping[str, str], what: str) -> ResolveError:
    code = (headers.get("X-Error-Code") or "").strip()
    if status == 429:
        return ResolveError(f"HuggingFace 限流（HTTP 429），稍后重试：{what}", retryable=True)
    if status >= 500:
        return ResolveError(f"HuggingFace 暂时不可用（HTTP {status}），稍后重试：{what}", retryable=True)
    if code == "GatedRepo" or status == 403:
        return ResolveError(f"受限仓库，需要访问授权：{what}")
    if code == "RevisionNotFound":
        return ResolveError(f"版本不存在：{what}")
    if code == "EntryNotFound":
        return ResolveError(f"文件不存在：{what}")
    if code == "RepoNotFound" or status in (401, 404):
        return ResolveError(f"仓库不存在或需要登录：{what}")
    return ResolveError(f"HuggingFace 返回 HTTP {status}：{what}")


def _head(repo: str, revision: str, path: str, *, opener: Opener, timeout: float) -> Mapping[str, str]:
    what = f"{repo}@{revision}:{path}"
    request = urllib.request.Request(
        _resolve_url(repo, revision, path), method="HEAD", headers={"User-Agent": USER_AGENT}
    )
    try:
        with opener.open(request, timeout=timeout) as resp:
            return resp.headers
    except urllib.error.HTTPError as exc:
        exc.close()  # an HTTPError holds the response open; only its status and headers are used
        if exc.code in _REDIRECT_CODES:
            return exc.headers
        raise _error_for_status(exc.code, exc.headers or {}, what) from exc
    except (TimeoutError, socket.timeout) as exc:
        raise ResolveError(f"连接 HuggingFace 超时，稍后重试：{what}", retryable=True) from exc
    except urllib.error.URLError as exc:
        raise ResolveError(f"无法连接 HuggingFace（{exc.reason}），稍后重试：{what}", retryable=True) from exc


def _commit(headers: Mapping[str, str], what: str) -> str:
    commit = (headers.get("X-Repo-Commit") or "").strip().lower()
    if not _HEX40_RE.match(commit):
        raise ResolveError(f"HuggingFace 未返回提交哈希：{what}")
    return commit


def fetch_file_meta(
    repo: str,
    path: str,
    revision: str | None,
    *,
    opener: Opener | None = None,
    timeout: float = 20.0,
) -> FileMeta:
    """Commit, size, and sha256 of `path` in `repo` at `revision` (blank = main)."""
    rev = (revision or "").strip() or "main"
    what = f"{repo}@{rev}:{path}"
    headers = _head(repo, rev, path, opener=opener or default_opener(), timeout=timeout)
    commit = _commit(headers, what)
    etag = (headers.get("X-Linked-ETag") or "").strip().strip('"').lower()
    if not _HEX64_RE.match(etag):
        raise ResolveError(f"文件不在 LFS 中，HuggingFace 不提供 sha256：{what}")
    size_raw = (headers.get("X-Linked-Size") or "").strip()
    if not size_raw.isdigit() or int(size_raw) <= 0:
        raise ResolveError(f"HuggingFace 未返回文件大小：{what}")
    return FileMeta(commit=commit, size=int(size_raw), sha256=etag)


def fetch_revision_commit(
    repo: str,
    revision: str | None,
    *,
    opener: Opener | None = None,
    timeout: float = 20.0,
) -> str:
    """The commit a typed branch / tag / blank revision of a vLLM repository resolves to."""
    rev = (revision or "").strip() or "main"
    headers = _head(repo, rev, VLLM_REVISION_PROBE_FILE, opener=opener or default_opener(), timeout=timeout)
    return _commit(headers, f"{repo}@{rev}")


class Resolver:
    """Resolution with an in-memory cache of commit-pinned results; errors are never remembered."""

    def __init__(self, *, opener: Opener | None = None, timeout: float = 20.0) -> None:
        self._opener = opener or default_opener()
        self._timeout = timeout
        self._files: dict[tuple[str, str, str], FileMeta] = {}
        self._revisions: dict[tuple[str, str], str] = {}

    def file(self, repo: str, path: str, revision: str | None) -> FileMeta:
        key = (repo, path, revision or "")
        if is_commit(revision) and key in self._files:
            return self._files[key]
        meta = fetch_file_meta(repo, path, revision, opener=self._opener, timeout=self._timeout)
        if is_commit(revision) and meta.commit == revision:
            self._files[key] = meta
        return meta

    def revision(self, repo: str, revision: str | None) -> str:
        key = (repo, revision or "")
        if is_commit(revision) and key in self._revisions:
            return self._revisions[key]
        commit = fetch_revision_commit(repo, revision, opener=self._opener, timeout=self._timeout)
        if is_commit(revision) and commit == revision:
            self._revisions[key] = commit
        return commit
