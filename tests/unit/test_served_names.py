"""The rule naming each planned instance (manager/served_names.py)."""

from __future__ import annotations

import unittest

from manager.served_names import assign, numbered


class TestServedNames(unittest.TestCase):
    def test_the_base_first_then_the_lowest_free_number(self) -> None:
        self.assertEqual(numbered("qwen-image-2.1", 1), "qwen-image-2.1")
        self.assertEqual(numbered("qwen-image-2.1", 3), "qwen-image-2.1-3")
        with self.assertRaises(ValueError):
            numbered("qwen-image-2.1", 0)
        cases = [
            ((), "qwen-image-2.1"),  # nobody serves it
            (("qwen-image-2.1",), "qwen-image-2.1-2"),
            (("qwen-image-2.1", "qwen-image-2.1-2"), "qwen-image-2.1-3"),
            (("qwen-image-2.1", "qwen-image-2.1-3"), "qwen-image-2.1-2"),  # a gap is filled again
            (("qwen-image-2.1-2",), "qwen-image-2.1"),  # the base ended: it is free again
        ]
        for taken, name in cases:
            with self.subTest(taken=taken):
                self.assertEqual(assign(["qwen-image-2.1"], taken=taken, reserved=set()), [name])

    def test_one_call_never_gives_out_a_name_twice(self) -> None:
        names = assign(["qwen3-8b", "qwen3-8b", "minimax-h3", "qwen3-8b"], taken={"qwen3-8b-2"}, reserved=set())
        self.assertEqual(names, ["qwen3-8b", "qwen3-8b-3", "minimax-h3", "qwen3-8b-4"])

    def test_a_numbered_name_is_never_another_catalog_models_name(self) -> None:
        reserved = {"foo", "foo-2"}  # the catalog has a model served as foo-2
        self.assertEqual(assign(["foo"], taken={"foo"}, reserved=reserved), ["foo-3"])
        self.assertEqual(assign(["foo-2"], taken=set(), reserved=reserved), ["foo-2"])  # its own base is its own


if __name__ == "__main__":
    unittest.main()
