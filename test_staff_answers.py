"""Verify the VK answerer does not generate biographies from mixed chunks."""

import json
from pathlib import Path
import unittest
from unittest.mock import patch

from bot import make_answerer
from staff_answers import answer_staff_identity, build_staff_directory

KB = Path(__file__).resolve().parent / "data/knowledge_base/chunks.jsonl"
with KB.open(encoding="utf-8") as file:
    CHUNKS = list(map(json.loads, file))
CARDS = {c["chunk_id"]: c for c in CHUNKS}


class StaffAnswersTests(unittest.TestCase):
    def test_real_vk_answerer_renders_only_the_staff_record(self):
        with patch("llm.check_ollama"), patch("hybrid_search.initialize_hybrid", return_value=(None, None, CHUNKS, None)), \
                patch("hybrid_search.hybrid_search", side_effect=AssertionError("Hybrid search shouldn't run")), \
                patch("generation.generate_answer", side_effect=AssertionError("LLM shouldn't run")):
            answerer = make_answerer(source_buttons=True)
            cases = (
                ("кто ректор", "Терентьев Дмитрий Вячеславович", "1_2_3_001"),
                ("Кто является ректором МГТУ им. Г. И. Носова?", "Терентьев Дмитрий Вячеславович", "1_2_3_001"),
                ("Кто такая Ольга Евгеньевна Масленникова?", "Масленникова Ольга Евгеньевна — доцент кафедры БИиИТ", "1_2_5_013"),
                ("масленникова о. е.", "Ольга Евгеньевна", "1_2_5_013"),
                ("кто такой рубан", "Рубан Константин Алексеевич — проректор по цифровизации", "1_2_3_006"),
                ("рубан к а", "Рубан Константин Алексеевич", "1_2_3_006"),
                ("кто такой терентьев", "Терентьев Дмитрий Вячеславович — ректор", "1_2_3_001"),
            )
            for query, answer, cid in cases:
                with self.subTest(query=query):
                    rendered = answerer(query)
                    self.assertIn(answer, rendered.text)
                    self.assertNotIn("Василина", rendered.text)
                    buttons = json.loads(rendered.keyboard)["buttons"]
                    self.assertEqual([button["action"]["link"] for row in buttons for button in row], [CARDS[cid]["source"]])

    def test_catalog_lists_grounded_courses_and_teachers(self):
        directory = build_staff_directory(CHUNKS)
        for q in ("Какие предметы есть?", "Покажи список дисциплин кафедры БИиИТ"):
            result = answer_staff_identity(q, directory)
            self.assertIn("Базы данных", result["answer"])
            self.assertIn("Технологии искусственного интеллекта", result["answer"])
            self.assertIn("не учебный план", result["answer"])
            self.assertTrue(result["sources"])
        for q in ("Какие преподы есть?", "Покажи список преподавателей кафедры БИиИТ"):
            result = answer_staff_identity(q, directory)
            self.assertIn("Карманова Екатерина Владимировна", result["answer"])
            self.assertIn("не полный список", result["answer"])
        self.assertIsNone(answer_staff_identity("Какие предметы у группы АПИб-24-1?", directory))

    def test_exact_course_returns_all_matching_cards_without_picking_a_group(self):
        directory = build_staff_directory(CHUNKS)
        query = "Кто из преподавателей МГТУ ведёт дисциплину «Технологии искусственного интеллекта»?"
        result = answer_staff_identity(query, directory)
        self.assertEqual(result["status"], "answered")
        for name in ("Карманова", "Титов", "Акманова", "Сапрыкина"):
            self.assertIn(name, result["answer"])
        self.assertEqual(len(result["sources"]), 2)
        group = answer_staff_identity("Кто преподаёт ТИИ у моей группы?", directory)
        self.assertEqual(group["status"], "insufficient_context")
        self.assertIn("сверить с расписанием", group["answer"])
        self.assertNotIn("Карманова", group["answer"])
        self.assertEqual(group["sources"], [])
        exact = answer_staff_identity("Кто ведёт матмод у АПИб‑24‑1?", directory)
        self.assertEqual(exact["status"], "insufficient_context")
        self.assertIn("АПИб‑24‑1", exact["answer"])
        self.assertIn("нужную неделю", exact["answer"])
        self.assertEqual(exact["sources"], [])
        self.assertIsNone(answer_staff_identity("Кто преподаёт несуществующую дисциплину?", directory))

    def test_does_not_guess_when_surname_ambiguous_or_full_name_conflicts(self):
        c = dict(CARDS["1_2_5_013"], text="Масленникова Лариса Петровна\nДоцент кафедры.")
        directory = build_staff_directory([CARDS["1_2_5_013"], c])
        for question, status in (
            ("Кто такая Масленникова?", "clarification"),
            ("Масленникова Василина Петровна", "insufficient_context"),
        ):
            result = answer_staff_identity(question, directory)
            self.assertEqual(result["status"], status)
            self.assertEqual(result["sources"], [])

    def test_detailed_questions_are_not_replaced_by_a_short_biography(self):
        directory = build_staff_directory(CHUNKS)
        self.assertIsNone(answer_staff_identity("Как связаться с Ольгой Евгеньевной Масленниковой?", directory))
        self.assertIsNone(answer_staff_identity("Кто директор студгородка?", directory))
        self.assertIsNone(answer_staff_identity("Кто президент МГТУ?", directory))


if __name__ == "__main__":
    unittest.main()
