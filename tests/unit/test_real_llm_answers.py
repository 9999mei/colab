"""Unit tests for tests/real/test_real_llm_gpu.py at no cost: its answer checks on answers of the shapes vLLM
returns (tests/real/llm_answers.py, the same answers the zero-unit run's stand-in instance serves), and its
refusal before anything starts."""

from __future__ import annotations

import io
import os
import unittest
from contextlib import redirect_stderr
from unittest import mock

from tests.real import llm_answers as answers
from tests.real import test_real_llm_gpu as llm


class TestAnswerChecks(unittest.TestCase):
    def test_a_chat_answer_must_be_an_assistant_message_containing_the_expected_text(self) -> None:
        self.assertEqual(llm.check_chat(answers.CHAT_ANSWER, llm.CHAT[1]), llm.CHAT[1])
        for content in ("3", "", None):
            with self.subTest(content=content), self.assertRaises(AssertionError):
                llm.check_chat(answers.chat(content), llm.CHAT[1])

    def test_a_message_answer_is_read_from_its_text_blocks(self) -> None:
        self.assertEqual(llm.check_message(answers.MESSAGE_ANSWER, llm.MESSAGE[1]), llm.MESSAGE[1])
        for blocks in ([{"type": "thinking", "thinking": llm.MESSAGE[1]}], [{"type": "text", "text": "伦敦"}]):
            with self.subTest(blocks=blocks), self.assertRaises(AssertionError):
                llm.check_message(answers.message(*blocks), llm.MESSAGE[1])

    def test_a_stream_is_assembled_from_its_content_chunks(self) -> None:
        self.assertEqual(llm.stream_text(answers.STREAM_ANSWER), (llm.STREAM[1], 2))

    def test_a_tool_call_must_be_one_well_formed_call_of_the_offered_tool(self) -> None:
        name, city = llm.TOOL["function"]["name"], llm.TOOL_PROMPT[1]
        self.assertEqual(llm.check_tool_call(answers.TOOL_ANSWER, name, "city", city), {"city": city})
        wrong = (answers.tool_call("get_time", '{"city": "北京"}'), answers.tool_call(name, '{"town": "北京"}'),
                 answers.tool_call(name, '{"city": "北京"}', finish="stop"), answers.chat("北京晴"))
        for doc in wrong:
            with self.subTest(doc=doc), self.assertRaises(AssertionError):
                llm.check_tool_call(doc, name, "city", city)
        with self.assertRaises(ValueError):  # arguments that are not JSON
            llm.check_tool_call(answers.tool_call(name, "city=北京"), name, "city", city)


class TestRefusal(unittest.TestCase):
    def test_without_the_guard_or_above_the_approved_ceiling_the_run_refuses_untouched(self) -> None:
        untouched = mock.Mock(side_effect=AssertionError("nothing may start"))
        for env in ({}, {"ALLOW_REAL_LLM_GPU": "1", "LLM_MAX_UNITS": "6"}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=False), \
                    mock.patch.object(llm, "fresh_run_dir", untouched), mock.patch.object(llm, "seed_keyring_account", untouched), \
                    redirect_stderr(io.StringIO()) as err:
                for name in ("ALLOW_REAL_LLM_GPU", "LLM_MAX_UNITS"):
                    if name not in env:
                        os.environ.pop(name, None)
                self.assertEqual(llm.main(), 2)
            self.assertIn("Refus", err.getvalue())
        untouched.assert_not_called()


if __name__ == "__main__":
    unittest.main()
