"""Unit tests at no cost for the paid runs' size hooks (check_size, check_video): the zero-unit run of the paid
steps cannot call them (its stand-ins decode fixed small outputs), so these lines run here first, on the
sizes the real weights give and on the stand-ins' sizes."""

from __future__ import annotations

import unittest

from tests.real import test_real_image_gpu as image_checks
from tests.real import test_real_video_gpu as video_checks


class TestSizeHooks(unittest.TestCase):
    def test_an_image_has_the_size_its_case_plans(self) -> None:
        # The sizes the third paid L4 run produced, and the stand-ins' sizes.
        for case, size in (("t2i", (2720, 1536)), ("edit", (2368, 1760)), ("4k", (4096, 4096))):
            image_checks.check_size(case, size)
        for case, size in (("t2i", (64, 48)), ("edit", (64, 48)), ("4k", (128, 96)), ("4k", (4096, 2304))):
            with self.subTest(case=case, size=size), self.assertRaises(AssertionError):
                image_checks.check_size(case, size)

    def test_a_video_track_has_the_planned_size_and_length(self) -> None:
        planned = {"size": (672, 384), "tracks": {"vide": 124 / 24, "soun": 5.2}}
        video_checks.check_video(planned)
        stand_in = {"size": (64, 48), "tracks": {"vide": 4 / 24, "soun": 0.2}}
        short = {"size": (672, 384), "tracks": {"vide": 120 / 24, "soun": 5.2}}
        for facts in (stand_in, short):
            with self.subTest(facts=facts), self.assertRaises(AssertionError):
                video_checks.check_video(facts)


if __name__ == "__main__":
    unittest.main()
