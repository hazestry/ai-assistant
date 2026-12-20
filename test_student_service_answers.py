"""Regression tests using published excerpts and no calls to the model."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from generation import check_student_navigation, check_student_service_question, generate_answer

HERE = Path(__file__).resolve().parent
with (HERE / "data/knowledge_base/chunks.jsonl").open(encoding="utf-8") as file:
    rows = (json.loads(line) for line in file if line.strip())
    CHUNKS = {row["chunk_id"]: row for row in rows}


class StudentServiceRegressions(unittest.TestCase):
    def direct(self, question, ids):
        with patch("generation.generate_text", side_effect=AssertionError("Rule must not call Ollama")):
            return generate_answer(question, [CHUNKS[i] for i in ids])

    def test_p2_05_and_paraphrases(self):
        for question in (
            "Куда обращаться, если я забыла пароль от Образовательного портала?",
            "Как восстановить доступ к образовательному порталу?",
            "Потерял логин от newlms.magtu.ru, куда идти?",
        ):
            with self.subTest(question=question):
                result = self.direct(question, ["3_1_5_002", "2_3_008", "2_1_006", "2_1_007", "3_1_5_001"])
                self.assertEqual(result["status"], "answered")
                self.assertIn("деканат", result["raw_answer"])
                self.assertNotIn("Профком", result["answer"])
                self.assertEqual([x["chunk_id"] for x in result["sources"]], ["2_1_007"])

    def test_p3_02_and_paraphrases(self):
        for question in (
            "В какие числа выплачивают государственную стипендию?",
            "Когда перечисляют государственную стипендию?",
            "В какие дни обычно приходит стипендия?",
        ):
            with self.subTest(question=question):
                result = self.direct(question, ["3_1_1_008", "3_1_5_003", "3_1_1_005", "3_1_2_004", "3_1_2_002"])
                self.assertEqual(result["status"], "answered")
                self.assertIn("с 25-го по 28-е число", result["raw_answer"])
                self.assertEqual([x["chunk_id"] for x in result["sources"]], ["3_1_1_005"])

    def test_password_missing_context_does_not_send_to_union(self):
        result = self.direct("Забыла пароль от образовательного портала", ["3_1_5_001"])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["sources"], [])
        self.assertNotIn("Профком", result["answer"])

    def test_short_portal_queries_keep_student_and_staff_contacts_separate(self):
        chunks = [CHUNKS["2_1_007"], CHUNKS["4_1_029"]]
        student = check_student_navigation("восст пароль обр портала", chunks)
        staff = check_student_navigation("я препод как востановить пароль обр портала", chunks)
        self.assertIn("деканат", student["answer"])
        self.assertEqual([source["chunk_id"] for source in student["sources"]], ["2_1_007"])
        self.assertIn("Отдел сетей и телекоммуникаций", staff["answer"])
        self.assertEqual([source["chunk_id"] for source in staff["sources"]], ["4_1_029"])

    def test_no_monthly_calendar_is_not_inferred_from_ordinary_day(self):
        result = self.direct("В какие числа выплачивают государственную стипендию?", ["3_1_1_007"])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertNotIn("25", result["answer"])

    def test_conflicting_periods_do_not_produce_a_date(self):
        original = CHUNKS["3_1_1_005"]
        other = dict(original, text=original["text"].replace("25-го", "20-го"))
        result = check_student_service_question(
            "Когда выплачивают государственную стипендию?", [original, other]
        )
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["sources"], [])

    def test_ambiguous_scholarship_requires_type_and_education_level(self):
        result = self.direct(
            "Сколько у меня будет стипендия?",
            ["3_1_1_002", "3_1_2_002"],
        )
        self.assertEqual(result["status"], "clarification")
        self.assertEqual(result["sources"], [])
        self.assertIn("ГАС, ГСС или ПГАС", result["raw_answer"])
        self.assertIn("ВО или СПО", result["raw_answer"])

    def test_known_scholarship_type_still_requires_education_level(self):
        result = self.direct(
            "Сколько будет ГАС?",
            ["3_1_1_002"],
        )
        self.assertEqual(result["status"], "clarification")
        self.assertIn("ВО или СПО", result["raw_answer"])

    def test_known_education_level_still_requires_scholarship_type(self):
        result = self.direct(
            "Сколько будет стипендия в СПО?",
            ["3_1_2_002"],
        )
        self.assertEqual(result["status"], "clarification")
        self.assertIn("ГАС, ГСС или ПГАС", result["raw_answer"])

    def test_regular_rule_does_not_override_other_intents(self):
        for question in (
            "Сколько составляет стипендия?",
            "Когда выплачивают стипендию в январе?", "Когда перечислят стипендию в 2027 году?",
            "Когда выплачивают ПГАС?", "Как восстановить пароль от личной почты?",
            "Забыл пароль от образовательного портала, я преподаватель",
        ):
            with self.subTest(question=question):
                self.assertIsNone(check_student_service_question(question, list(CHUNKS.values())))


class ScholarshipDelayTests(unittest.TestCase):
    question = "Не пришла стипуха, кому писать?"
    chunk = {
        "text": "Если начисление не пришло, Профком советует обратиться в PRAVOкатор.",
        "source": "https://example.org/stipend",
        "chunk_id": "delay",
    }

    def test_uses_confirmed_contact_without_recommending_new_application(self):
        for question in (self.question, "Кому писать, если не пришла стипендия?"):
            with self.subTest(question=question):
                result = check_student_service_question(question, [self.chunk])
                self.assertIn("PRAVOкатор", result["answer"])
                self.assertEqual([s["chunk_id"] for s in result["sources"]], ["delay"])
                self.assertNotIn("документы", result["answer"])

    def test_does_not_use_contacts_from_other_scholarship_procedures(self):
        unrelated = dict(self.chunk, text="Подача заявления на ГСС: обратиться в PRAVOкатор.")
        result = check_student_service_question(self.question, [unrelated])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["sources"], [])

    def test_personal_cause_question_is_outside_this_rule(self):
        self.assertIsNone(check_student_service_question("Почему не пришла стипендия?", [self.chunk]))


if __name__ == "__main__":
    unittest.main()
