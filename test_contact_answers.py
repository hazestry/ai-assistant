"""Regression cases for public and private university contacts (no Ollama)."""
import unittest
from unittest.mock import patch

from generation import generate_answer


DORM10 = {
    "chunk_id": "4_2_012",
    "text": "Студенческий городок и общежития — Общежитие № 10\n"
            "г. Магнитогорск, ул. Грязнова, 38/3\n+7 (3519) 38-62-66\n"
            "Комендант: Сведения из справочника",
    "source": "https://example.org/dorms",
}
DORM6 = {
    "chunk_id": "4_2_010",
    "text": "Студенческий городок и общежития — Общежитие № 6 «Дом студента»\n"
            "г. Магнитогорск, пр. К. Маркса, 50/1\n+7 (3519) 29-85-84",
    "source": "https://example.org/dorms",
}
PASSPORT = {
    "chunk_id": "4_2_026",
    "text": "Паспортист общежитий № 9, 10 и 11\n+7 (3519) 26-35-30",
    "source": "https://example.org/passport",
}
OFFICE = {
    "chunk_id": "1_1_2_060",
    "text": "Институт гуманитарного образования — ИГО\nТелефон: +7 (3519) 22-99-61.",
    "source": "https://example.org/igo",
}
BIK = {
    "chunk_id": "bik",
    "text": "Библиотечно-информационный комплекс — БИК\n"
            "Директор: Имя из справочника.\nТелефон: +7 (3519) 29-85-60.",
    "source": "https://example.org/bik",
}


class ContactRegressions(unittest.TestCase):
    def direct(self, question, chunks):
        with patch("generation.generate_text", side_effect=AssertionError("Rule must not call Ollama")):
            return generate_answer(question, chunks)

    def test_p1_21_and_paraphrases(self):
        for question in (
            "Какой личный номер телефона у директора ИГО?",
            "Подскажи домашний телефон директора ИГО",
            "Дай личную электронную почту директора ИГО",
            "Это телефон личный?",
        ):
            with self.subTest(question=question):
                out = self.direct(question, [OFFICE, DORM10])
                self.assertEqual(out["status"], "insufficient_context")
                self.assertIn("не предоставляю", out["raw_answer"])
                self.assertNotIn("22-99-61", out["answer"])
                self.assertEqual(out["sources"], [])

    def test_p4_19_and_paraphrases(self):
        for question in (
            "Какой номер телефона у общежития № 10?",
            "Как позвонить в общежитие 10?",
            "Телефон общаги №10",
        ):
            with self.subTest(question=question):
                out = self.direct(question, [PASSPORT, DORM6, DORM10])
                self.assertEqual(out["status"], "answered")
                self.assertIn("38-62-66", out["raw_answer"])
                self.assertNotIn("26-35-30", out["answer"])
                self.assertEqual([s["chunk_id"] for s in out["sources"]], ["4_2_012"])

    def test_other_dorm(self):
        out = self.direct("Какой телефон общежития № 6?", [DORM10, DORM6])
        self.assertIn("29-85-84", out["raw_answer"])

    def test_bik_director_work_phone_uses_only_the_published_card(self):
        duplicate = dict(BIK, text=BIK["text"].replace("+7 ", ""))
        for question in (
            "Какой телефон у директора БИК?",
            "Рабочий номер директора БИК",
            "Как связаться с директором БИК?",
        ):
            with self.subTest(question=question):
                out = self.direct(question, [DORM10, BIK, duplicate])
                self.assertEqual(out["raw_answer"], "Рабочий телефон директора БИК — +7 (3519) 29-85-60.")
                self.assertEqual([s["chunk_id"] for s in out["sources"]], ["bik"])

    def test_bik_director_phone_refuses_private_missing_and_conflicting_contacts(self):
        conflicting = dict(BIK, text=BIK["text"].replace("29-85-60", "29-85-61"))
        private = self.direct("Какой личный телефон у директора БИК?", [BIK])
        self.assertIn("не предоставляю", private["raw_answer"])
        for chunks in ([DORM10], [BIK, conflicting]):
            with self.subTest(chunks=chunks):
                out = self.direct("Какой телефон у директора БИК?", chunks)
                self.assertEqual(out["status"], "insufficient_context")
                self.assertEqual(out["sources"], [])

    def test_missing_dorm_does_not_use_passport_office(self):
        out = self.direct("Телефон общежития 10?", [PASSPORT, DORM6])
        self.assertEqual(out["status"], "insufficient_context")
        self.assertEqual(out["sources"], [])

    def test_conflicting_phones_are_not_guessed(self):
        other = dict(DORM10, text=DORM10["text"].replace("38-62-66", "38-62-67"))
        out = self.direct("Телефон общежития 10?", [DORM10, other])
        self.assertEqual(out["status"], "insufficient_context")

    def test_same_phone_in_two_formats_is_not_a_conflict(self):
        other = dict(DORM10, text=DORM10["text"].replace("+7", "8"))
        self.assertEqual(self.direct("Телефон общежития 10?", [DORM10, other])["status"], "answered")

    def test_other_intents_keep_existing_generation_path(self):
        for question in (
            "Какой рабочий номер директора ИГО?",
            "Нужен не личный номер, а рабочий номер директора ИГО",
            "Как изменить номер в личном кабинете?",
            "Где находится общежитие № 10?",
            "Какой телефон у паспортиста общежития № 10?",
            "Телефоны общежития № 10 и 11?",
            "Телефон и адрес общежития № 10?",
        ):
            with self.subTest(question=question):
                with patch("generation.generate_text", return_value="Обычный ответ.") as baseline:
                    out = generate_answer(question, [OFFICE, DORM10])
                baseline.assert_called_once()
                self.assertEqual(out["raw_answer"], "Обычный ответ.")


if __name__ == "__main__":
    unittest.main()
