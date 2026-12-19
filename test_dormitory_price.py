import unittest

from generation import check_dormitory_price


class DormitoryPriceTests(unittest.TestCase):
    def test_unspecified_price_asks_for_both_conditions_even_without_context(self):
        result = check_dormitory_price("Сколько мне платить за общежитие?", [])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertIn("очно или заочно", result["answer"])
        self.assertIn("Дом студента", result["answer"])
        self.assertEqual(result["sources"], [])

    def test_full_time_base_rate_comes_from_source_and_does_not_repeat_the_question(self):
        chunk = {
            "text": "Стоимость проживания в общежитиях:\nДля студентов очной формы обучения – 1730 руб. / месяц;",
            "source": "https://example.org/rates",
            "chunk_id": "tariff",
        }
        result = check_dormitory_price("Сколько стоит обычное общежитие, если я учусь очно?", [chunk])
        self.assertIn("1730 ₽", result["answer"])
        self.assertNotIn("?", result["answer"])
        self.assertEqual(result["sources"][0]["chunk_id"], "tariff")

    def test_exclusion_and_known_study_form_are_respected(self):
        result = check_dormitory_price("Я очница, сколько денег платить за общежитие, не Дом студента?", [{
            "text": "Для студентов очной формы обучения – 1500 руб. / месяц;"
        }])
        self.assertIn("1500 ₽", result["answer"])
        self.assertNotIn("Дом студента", result["answer"])

    def test_house_needs_room_details(self):
        result = check_dormitory_price("Сколько стоит Дом студента?", [])
        self.assertIn("количество мест и площадь", result["answer"])

    def test_other_dormitory_questions_keep_existing_routing(self):
        for query in (
            "Сколько человек живёт в общежитии?",
            "Сколько стоит интернет в общежитии?",
            "Какой номер телефона у общежития № 10?",
        ):
            with self.subTest(query=query):
                self.assertIsNone(check_dormitory_price(query, []))


if __name__ == "__main__":
    unittest.main()
