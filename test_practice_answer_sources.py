"""Regression tests for the sources displayed on practice-office answers."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from generation import generate_answer
from vk_formatting import format_generation_result


KB = Path(__file__).resolve().parent / "data/knowledge_base/chunks.jsonl"
with KB.open(encoding="utf-8") as file:
    CHUNKS = {row["chunk_id"]: row for row in map(json.loads, file)}
UNIVERSITY = CHUNKS["3_2_2_001"]
COLLEGE = CHUNKS["3_2_2_002"]
GENERIC = CHUNKS["3_2_1_001"]


class PracticeAnswerSourcesTests(unittest.TestCase):
    def assert_office_answer(self, question, target, other, address, wrong_address):
        with patch("generation.generate_text", return_value=address) as model:
            result = generate_answer(question, [other, GENERIC, target])
        prompt = model.call_args.kwargs["user_prompt"]
        self.assertIn(address, prompt)
        self.assertNotIn(wrong_address, prompt)
        self.assertEqual(result["status"], "answered")
        self.assertEqual([x["chunk_id"] for x in result["sources"]], [target["chunk_id"]])
        rendered = format_generation_result(result)
        self.assertIn(target["source"], rendered)
        self.assertNotIn(other["source"], rendered)
        self.assertNotIn(GENERIC["source"], rendered)

    def test_explicit_university_address_has_only_university_source(self):
        for question in (
            "Где находится отдел практик для студентов вуза?",
            "Где расположен Отдел практик МГТУ?",
            "Куда мне обращаться по практике, если я учусь в вузе?",
        ):
            with self.subTest(question=question):
                self.assert_office_answer(
                    question, UNIVERSITY, COLLEGE, "45/2, каб. 206", "Грязнова, 36",
                )

    def test_explicit_college_address_has_only_college_source(self):
        for question in (
            "Где находится Отдел практической подготовки колледжа МГТУ?",
            "Какой адрес отдела практики колледжа?",
            "Куда мне обращаться по практике в колледже?",
        ):
            with self.subTest(question=question):
                self.assert_office_answer(
                    question, COLLEGE, UNIVERSITY, "Грязнова, 36", "45/2, каб. 206",
                )

    def test_existing_university_phone_shortcut_keeps_its_source(self):
        with patch("generation.generate_text", side_effect=AssertionError("Expected direct answer")):
            result = generate_answer("Какой телефон Отдела практик МГТУ?", [COLLEGE, UNIVERSITY])
        self.assertIn("29-84-65", result["answer"])
        self.assertEqual([x["source"] for x in result["sources"]], [UNIVERSITY["source"]])

    def test_ambiguous_request_clarifies_even_if_one_office_was_retrieved(self):
        with patch("generation.generate_text", side_effect=AssertionError("Expected clarification")):
            result = generate_answer("Куда мне обращаться по практике?", [UNIVERSITY])
        self.assertIn("вы учитесь в вузе или в Многопрофильном колледже", result["answer"])
        self.assertEqual(result["sources"], [])

    def test_missing_office_does_not_use_other_address(self):
        with patch("generation.generate_text", side_effect=AssertionError("No matching office")):
            result = generate_answer("Где находится отдел практик для студентов вуза?", [COLLEGE])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["sources"], [])
        self.assertNotIn("Грязнова", result["answer"])

    def test_unsplit_legacy_record_cannot_supply_a_wrong_source(self):
        mixed = dict(UNIVERSITY, text=UNIVERSITY["text"] + "\n" + COLLEGE["text"], source=COLLEGE["source"])
        with patch("generation.generate_text", side_effect=AssertionError("Wrong source")):
            result = generate_answer("Где находится отдел практик для студентов вуза?", [mixed])
        self.assertEqual(result["sources"], [])
        self.assertEqual(result["status"], "insufficient_context")

    def test_comparisons_and_paperwork_do_not_narrow_the_context(self):
        for question in (
            "Чем отличаются отдел практик в вузе и отдел практической подготовки в колледже?",
            "Какие документы нужны для договора на практику в вузе?",
            "Когда начинается производственная практика?",
        ):
            with self.subTest(question=question):
                with patch("generation.generate_text", return_value="Справочная информация.") as model:
                    generate_answer(question, [UNIVERSITY, COLLEGE, GENERIC])
                prompt = model.call_args.kwargs["user_prompt"]
                self.assertIn("45/2", prompt)
                self.assertIn("Грязнова", prompt)


if __name__ == "__main__":
    unittest.main()
