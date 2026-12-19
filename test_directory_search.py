import unittest

from hybrid_search import detect_special_intent, rerank_results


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


if __name__ == "__main__":
    unittest.main()
