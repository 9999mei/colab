"""Unit tests for manager/catalog_doc.py (raw models.json document I/O)."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from manager.catalog_doc import (
    CatalogDocError,
    fingerprint,
    read_document,
    render,
    with_entry,
    without_entry,
    write_document,
)
from tests.fixtures.catalog import REAL_CATALOG_PATH


def _entry_text(text: str, entry_id: str) -> str:
    """The lines of one model entry, without the separating comma after its closing brace."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.strip() == f'"id": "{entry_id}",') - 1
    depth = 0
    for i in range(start, len(lines)):
        depth += lines[i].count("{") - lines[i].count("}")
        if depth == 0:
            return "\n".join(lines[start:i] + [lines[i].rstrip(",")])
    raise AssertionError(f"unterminated entry {entry_id}")


def _outside_models(text: str) -> tuple[str, str]:
    head, _, rest = text.partition('  "models": [\n')
    return head, rest.rsplit("  ]\n", 1)[1]


class TestCatalogDoc(unittest.TestCase):
    def test_real_catalog_is_canonical_and_fingerprint_is_file_sha256(self) -> None:
        doc = read_document(REAL_CATALOG_PATH)
        self.assertEqual(render(doc.data), doc.text)
        self.assertEqual(doc.fingerprint, fingerprint(REAL_CATALOG_PATH.read_text(encoding="utf-8")))
        self.assertEqual(len(doc.fingerprint), 64)

    def test_replacing_one_entry_changes_only_that_entrys_text(self) -> None:
        doc = read_document(REAL_CATALOG_PATH)
        entry = next(m for m in doc.data["models"] if m["id"] == "qwen3-8b-fp8")
        edited = dict(entry, note="改过的备注", vram_gib=19)
        after = render(with_entry(doc.data, edited, replace_id="qwen3-8b-fp8"))
        self.assertEqual(_outside_models(after), _outside_models(doc.text))
        for other in (m["id"] for m in doc.data["models"] if m["id"] != "qwen3-8b-fp8"):
            self.assertEqual(_entry_text(after, other), _entry_text(doc.text, other), other)
        changed = _entry_text(after, "qwen3-8b-fp8")
        self.assertNotEqual(changed, _entry_text(doc.text, "qwen3-8b-fp8"))
        self.assertIn('"vram_gib": 19,', changed)  # an integer stays an integer
        self.assertIn('"disk_gib": 10,', changed)
        self.assertEqual(doc.data["models"][3]["vram_gib"], 18, "input document must not be mutated")

    def test_append_and_delete_touch_only_the_entry_and_its_separator(self) -> None:
        doc = read_document(REAL_CATALOG_PATH)
        new_entry = {"id": "new-model", "name": "新模型", "kind": "llm"}
        appended = render(with_entry(doc.data, new_entry, replace_id=None))
        # Every existing entry keeps its text; JSON only adds the comma after the previous last entry.
        self.assertEqual(_outside_models(appended), _outside_models(doc.text))
        for other in (m["id"] for m in doc.data["models"]):
            self.assertEqual(_entry_text(appended, other), _entry_text(doc.text, other), other)
        self.assertEqual(json.loads(appended)["models"][-1], new_entry)

        removed = render(without_entry(json.loads(appended), "new-model"))
        self.assertEqual(removed, doc.text)

        with self.assertRaises(CatalogDocError):
            with_entry(doc.data, new_entry, replace_id="no-such-id")
        with self.assertRaises(CatalogDocError):
            without_entry(doc.data, "no-such-id")
        with self.assertRaises(CatalogDocError):
            with_entry({"models": "x"}, new_entry, replace_id=None)

    def test_write_keeps_the_catalog_files_permission_bits(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "models.json"
            path.write_text('{"models": []}\n', encoding="utf-8")
            os.chmod(path, 0o640)
            write_document(path, '{"models": [1]}\n')
            self.assertEqual(path.read_text(encoding="utf-8"), '{"models": [1]}\n')
            self.assertEqual(path.stat().st_mode & 0o777, 0o640)

    def test_read_errors_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            missing = Path(td) / "none.json"
            with self.assertRaises(CatalogDocError):
                read_document(missing)
            bad = Path(td) / "bad.json"
            bad.write_text('{\n  "models": [\n', encoding="utf-8")
            with self.assertRaises(CatalogDocError) as ctx:
                read_document(bad)
            self.assertIn("第 3 行", str(ctx.exception))
            arr = Path(td) / "arr.json"
            arr.write_text("[]\n", encoding="utf-8")
            with self.assertRaises(CatalogDocError):
                read_document(arr)


if __name__ == "__main__":
    unittest.main()
