"""What `colab new` of the installed CLI printed for each way an assignment can end, as recorded by
scripts/gate/colab_new_outputs.py into tests/fixtures/colab_new/<case>.txt (first line `exit=<code>`)."""

from __future__ import annotations

from scripts.gate.colab_new_outputs import OUT_DIR, split_recording


def recorded_new(case: str) -> tuple[int, str]:
    """(exit code, combined stdout + stderr) of one recorded `colab new`."""
    return split_recording((OUT_DIR / f"{case}.txt").read_text(encoding="utf-8"))


def recorded_cases() -> list[str]:
    return sorted(p.stem for p in OUT_DIR.glob("*.txt"))
