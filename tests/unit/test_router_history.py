"""Unit tests for colab_routers/history.py: a finished job's record is deleted with the files it saved to the output
folder, and with nothing else (stdlib only; the routes themselves run in tests/real/test_real_image_cpu.py)."""

from __future__ import annotations

import copy
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

from comfy_assets.custom_nodes.colab_routers.history import clear_records, delete_records
from comfy_assets.custom_nodes.colab_routers.media import MediaResolver


class _Queue:
    """ComfyUI's PromptQueue as far as the routes use it: its history (execution.py get_history / delete_history_item)."""

    def __init__(self, history: dict[str, Any]) -> None:
        self.history = history

    def get_history(self, prompt_id: str | None = None) -> dict[str, Any]:
        if prompt_id is None:
            return dict(self.history)
        return {prompt_id: copy.deepcopy(self.history[prompt_id])} if prompt_id in self.history else {}

    def delete_history_item(self, id_to_delete: str) -> None:
        self.history.pop(id_to_delete, None)


def _saved(filename: str, subfolder: str = "", kind: str = "output") -> dict[str, str]:
    return {"filename": filename, "subfolder": subfolder, "type": kind}


class TestHistoryRoutes(unittest.TestCase):
    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        root = Path(self._td.name)
        self.input, self.output, self.temp = root / "input", root / "output", root / "temp"
        for folder in (self.input, self.output / "QwenImage", self.temp):
            folder.mkdir(parents=True)
        self.resolver = MediaResolver(self.input, output_dir=self.output)

    def tearDown(self) -> None:
        self._td.cleanup()

    def _file(self, path: Path) -> Path:
        path.write_bytes(b"x")
        return path

    def test_a_record_goes_with_the_files_it_saved_and_nothing_else(self) -> None:
        picture = self._file(self.output / "QwenImage" / "t2i_00001_.png")
        video = self._file(self.output / "H3_00001_.mp4")
        preview = self._file(self.temp / "preview_00001_.png")
        upload = self._file(self.input / "t2i_00001_.png")  # an input of the same name is not an output
        other = self._file(self.output / "other_00001_.png")
        queue = _Queue({
            "job-1": {
                "prompt": [1, "job-1", {}, {}, ["save"]],
                "outputs": {
                    "router": {"qwen_image_route": [{"mode": "t2i", "width": 2720}]},
                    "save": {"images": [_saved("t2i_00001_.png", "QwenImage"), _saved("gone_00001_.png")]},
                    "preview": {"images": [_saved("preview_00001_.png", kind="temp")]},
                    "video": {"images": (_saved("H3_00001_.mp4"),), "animated": (True,)},
                    "again": {"images": [_saved("t2i_00001_.png", "QwenImage")]},  # one file named twice is deleted once
                },
            },
            "job-2": {"outputs": {"save": {"images": [_saved("other_00001_.png")]}}},
        })
        results = delete_records(queue, ["job-1", "running-job"], self.resolver)
        self.assertEqual(results, [
            {"id": "job-1", "record": True, "deleted": ["QwenImage/t2i_00001_.png", "H3_00001_.mp4"], "missing": ["gone_00001_.png"], "refused": []},
            {"id": "running-job", "record": False, "deleted": [], "missing": [], "refused": []},  # no record yet: left alone
        ])
        self.assertEqual(list(queue.history), ["job-2"])
        self.assertEqual([p.exists() for p in (picture, video, preview, upload, other)], [False, False, True, True, True])

    def test_a_file_outside_the_output_folder_or_not_a_file_is_refused_and_stays(self) -> None:
        outside = self._file(self.input / "portrait.png")
        os.symlink(outside, self.output / "link.png")
        (self.output / "QwenImage" / "folder.png").mkdir()
        queue = _Queue({"job-1": {"outputs": {"save": {"images": [
            _saved("portrait.png", ".."), _saved("../input/portrait.png"), _saved("link.png"), _saved("folder.png", "QwenImage"),
        ]}}}})
        [result] = delete_records(queue, ["job-1"], self.resolver)
        self.assertEqual((result["record"], result["deleted"], result["missing"]), (True, [], []))
        self.assertEqual(
            [(r["file"], r["reason"].split(":")[0]) for r in result["refused"]],
            [("../portrait.png", "path escapes the output directory"), ("../input/portrait.png", "path escapes the output directory"),
             ("link.png", "path escapes the output directory"), ("QwenImage/folder.png", "not a regular file")],
        )
        self.assertTrue(outside.exists() and (self.output / "QwenImage" / "folder.png").is_dir())
        self.assertEqual(queue.history, {})

    def test_a_clear_deletes_every_record_there_is_with_its_files(self) -> None:
        first, second = self._file(self.output / "a.png"), self._file(self.output / "b.png")
        queue = _Queue({"job-1": {"outputs": {"s": {"images": [_saved("a.png")]}}}, "job-2": {"outputs": {"s": {"images": [_saved("b.png")]}}}})
        self.assertEqual([(r["id"], r["deleted"]) for r in clear_records(queue, self.resolver)], [("job-1", ["a.png"]), ("job-2", ["b.png"])])
        self.assertEqual((queue.history, first.exists(), second.exists()), ({}, False, False))
        self.assertEqual(clear_records(queue, self.resolver), [])


if __name__ == "__main__":
    unittest.main()
