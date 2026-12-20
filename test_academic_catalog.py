import re
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from academic_catalog import STRUCTURE_URL, answer_academic_catalog, answer_dormitory_catalog, build_academic_catalog
from bot import make_answerer
from test_certificate_overview import CHUNKS
import json


class AcademicCatalogTests(TestCase):
    def setUp(self):
        self.catalog = build_academic_catalog(CHUNKS)

    def test_catalog_matches_the_markdown_department_cards(self):
        path = Path(__file__).parent / "data/knowledge_base/NMSTU_knowledge_base.md"
        section = path.read_text().split("### 1.1.2.")[1].split("### 1.1.3.")[0]
        expected = set(re.findall(r"^#{5,6} (Кафедра .+)$", section, re.M))
        actual = [title for _, _, departments in self.catalog.values() for title in departments.values()]
        self.assertTrue(expected)
        self.assertCountEqual(actual, expected)

    def test_vkontakte_answerer_lists_institutes_and_scoped_departments_without_llm(self):
        with patch("llm.check_ollama"), patch("hybrid_search.initialize_hybrid", return_value=(None, None, CHUNKS, None)), patch("generation.generate_answer", side_effect=AssertionError("No LLM needed")):
            answer = make_answerer(source_buttons=True)
            institutes = answer("Какие институты есть в МГТУ?")
            self.assertEqual(institutes.text.count("• "), 7)
            both = answer("Покажи список институтов и кафедр")
            self.assertIn("Чтобы посмотреть кафедры", both.text)
            for question in ("Какие кафедры в ИЭиАС?", "Список кафедр института энергетики и автоматизированных систем"):
                result = answer(question)
                self.assertEqual(result.text.count("• "), 8)
                self.assertIn("Кафедра бизнес-информатики", result.text)
                self.assertNotIn("Кафедра психологии", result.text)
                self.assertEqual(json.loads(result.keyboard)["buttons"][0][0]["action"]["link"], STRUCTURE_URL)

    def test_missing_or_unrecognized_scope_clarifies_without_sources(self):
        for question in ("Какие кафедры есть?", "Список кафедр МГТУ", "Какие кафедры в ИЭСИИ?"):
            result = answer_academic_catalog(question, self.catalog)
            self.assertEqual(result["status"], "clarification")
            self.assertFalse(result["sources"])

    def test_specific_questions_are_not_catalog_requests(self):
        for question in ("Где кафедра БИиИТ?", "Кто директор ИЭиАС?", "Какие кафедры ведут матмод у нас?"):
            self.assertIsNone(answer_academic_catalog(question, self.catalog))


class DormitoryCatalogTests(TestCase):
    def test_vkontakte_answerer_lists_seven_dorms_and_a_source(self):
        with patch("llm.check_ollama"), patch("hybrid_search.initialize_hybrid", return_value=(None, None, CHUNKS, None)), patch("generation.generate_answer", side_effect=AssertionError("No LLM needed")):
            answer = make_answerer(source_buttons=True)
            for question in ("Какие общежития есть в МГТУ?", "Список общаг", "Адреса общежитий"):
                result = answer(question)
                self.assertEqual(result.text.count("• "), 7)
                self.assertEqual(re.findall(r"Общежитие № (\d+)", result.text), ["2", "3", "5", "6", "9", "10", "11"])
                self.assertIn("Общежитие № 6 «Дом студента» — пр. К. Маркса, 50/1", result.text)
                self.assertIn("Общежитие № 10 — ул. Грязнова, 38/3", result.text)
                self.assertNotIn("Количество мест", result.text)
                self.assertEqual(len(json.loads(result.keyboard)["buttons"]), 1)

    def test_other_dorm_questions_are_not_catalog_requests(self):
        for question in ("Где общежитие № 10?", "Какие общежития есть со свободными местами?",
                         "Сколько стоит общежитие?", "Как заселиться в общежитие?"):
            self.assertIsNone(answer_dormitory_catalog(question, CHUNKS))
        self.assertIsNone(answer_dormitory_catalog("Список общежитий", []))
