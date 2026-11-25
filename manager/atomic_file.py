"""The one atomic file replacement the manager uses (state, catalog, gateway key, account credentials)."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path


def write_atomic(path: Path, text: str, *, mode: int) -> None:
    """Replace `path` with `text` in one step, with permission bits `mode`.

    The text is written to a temporary file in the same folder (created owner-only, so a secret is
    never readable by others, even briefly), flushed to disk, given `mode`, and renamed over `path`.
    Any failure leaves `path` as it was and removes the temporary file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
            fp.flush()
            os.fsync(fp.fileno())
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
