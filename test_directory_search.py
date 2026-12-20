import unittest
from unittest.mock import Mock, patch

import numpy as np

from hybrid_search import detect_special_intent, hybrid_search, rerank_results
from query_processing import normalize_short_query, requested_dorm_number


class DirectorySearchTests(unittest.TestCase):
    def test_campus_director_card_outranks_generic_staff(self):
        staff = {
            "text": "Институт\nЗаместитель директора по учебной работе.",
            "rrf_score": 0.032,
        }
        campus = {
            "text": "Студенческий городок\nДиректор: Фамилия Имя Отчество.\nАдрес: кабинет 109.",
            "rrf_score": 0.014,
        }
        self.assertIs(
            rerank_results("Кто директор студенческого городка?", [staff, campus])[0],
            campus,
        )

    def test_library_work_hours_prioritize_a_card_with_hours(self):
        contact = {
            "text": "Библиотечно-информационный комплекс — БИК\nДиректор: Фамилия.\nТелефон: 123.",
            "rrf_score": 0.030,
        }
        hours = {
            "text": "Библиотечно-информационный комплекс\nДиректор: Фамилия.\nГрафик работы: 8:00–17:00.",
            "rrf_score": 0.015,
        }
        self.assertIs(
            rerank_results("Каков график работы директора БИК?", [contact, hours])[0],
            hours,
        )

    def test_other_library_and_campus_questions_keep_their_existing_search(self):
        for query in (
            "Как получить доступ к ресурсам БИК?",
            "Кто комендант общежития студгородка?",
            "Кто заместитель директора БИК?",
        ):
            with self.subTest(query=query):
                self.assertIsNone(detect_special_intent(query))

    def test_dorm_details_match_both_number_and_requested_field(self):
        house = {"text": "Общежитие № 6 «Дом студента»\nКоличество мест для проживания – 263.", "rrf_score": 0.015}
        tariff = {"text": "Общежитие № 6 «Дом студента» — тарифы\n3 места, 1 комната.", "rrf_score": 0.030}
        wrong = {"text": "Общежитие № 3\nКоличество мест для проживания – 347.", "rrf_score": 0.031}
        self.assertIs(rerank_results("Сколько всего мест в общежитии 6?", [wrong, tariff, house])[0], house)
        self.assertIsNone(detect_special_intent("Сколько свободных мест в общежитии 6 сейчас?"))
        self.assertEqual(detect_special_intent("Кто комендант общаги № 10?"), "dorm_commandant")
        self.assertEqual(detect_special_intent("какая вметсимость третьей общаги"), "dorm_capacity")

    def test_ordinary_dormitory_rates_exclude_student_house(self):
        regular = {
            "text": "Стоимость проживания в общежитиях:\nДля студентов очной формы обучения – 1500 руб.",
            "rrf_score": 0.015,
        }
        house = {"text": "Дом студента\nТариф: 4100 руб.", "rrf_score": 0.032}
        self.assertIs(rerank_results("Какой тариф у очников в обычном общежитии?", [house, regular])[0], regular)

    def test_short_dormitory_references_do_not_change_other_topics_or_guess_between_numbers(self):
        self.assertEqual(requested_dorm_number("комендант общежития номер девять"), 9)
        self.assertEqual(requested_dorm_number("телефон 10 обж"), 10)
        self.assertEqual(requested_dorm_number("вместимость в обж № 3"), 3)
        self.assertEqual(requested_dorm_number("скок мест в общ №3"), 3)
        self.assertEqual(requested_dorm_number("тел общага№10"), 10)
        self.assertIsNone(requested_dorm_number("телефон общежитий 10–11"))
        self.assertEqual(normalize_short_query("расписание ОБЖ 3 группа"), "расписание ОБЖ 3 группа")

    def test_hybrid_search_reuses_query_vector_for_bm25_only_matches(self):
        vector = np.array([[1.0, 0.0]], dtype=np.float32)
        chunks = [{"chunk_id": "semantic", "text": "Один"}, {"chunk_id": "lexical", "text": "Два"}]
        index = Mock(ntotal=2)
        index.search.return_value = np.array([[1.0]]), np.array([[0]])
        index.reconstruct.return_value = np.array([0.8, 0.6])
        with patch("hybrid_search.create_embeddings", return_value=vector) as embed, patch(
            "hybrid_search.lexical_search", return_value=[dict(chunks[1], bm25_score=2.0)],
        ):
            result = hybrid_search("пример", Mock(), index, chunks, Mock(), top_k=2)
        embed.assert_called_once()
        self.assertIs(index.search.call_args.args[0], vector)
        self.assertAlmostEqual(result[1]["score"], 0.8)


if __name__ == "__main__":
    unittest.main()
