import unittest

from generation import check_dormitory_price


HOUSE_RATES = {
    "text": "Студенческий городок и общежития — Стоимость дополнительных услуг, при проживании в общежитии №6 «Дом студента»:\n"
            "3 места, 1 комната, 47-49 кв.м. – 5300 руб. в месяц с человека с учётом НДС;\n"
            "2 места, 1 комната, 36-39 кв.м. – 5800 руб. в месяц с человека с учётом НДС;\n"
            "2 места, 1 комната, 2 койко-места, 36-39 кв.м. – 12900 руб. в месяц с человека с учётом НДС.",
    "source": "https://example.org/house",
    "chunk_id": "house",
}


class DormitoryPriceTests(unittest.TestCase):
    def test_unspecified_price_asks_for_both_conditions_even_without_context(self):
        result = check_dormitory_price("Сколько мне платить за общежитие?", [])
        self.assertEqual(result["status"], "clarification")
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

    def test_house_quotes_only_matching_tiers_and_labels_additional_services(self):
        result = check_dormitory_price("Сколько стоит Дом студента на 3 места, 48 м²?", [HOUSE_RATES])
        self.assertIn("5300 ₽", result["answer"])
        self.assertIn("дополнительные услуги", result["answer"])
        self.assertNotIn("5800", result["answer"])
        self.assertEqual(result["sources"][0]["chunk_id"], "house")
        result = check_dormitory_price("Сколько стоит Дом студента на 2 места, 38 м²?", [HOUSE_RATES])
        self.assertIn("5800 ₽", result["answer"])
        self.assertIn("2 койко-места", result["answer"])
        self.assertIn("12900 ₽", result["answer"])
        result = check_dormitory_price("Сколько стоит Дом студента на 2 места в 1 комнате, 38 м²?", [HOUSE_RATES])
        self.assertIn("5800 ₽", result["answer"])
        self.assertNotIn("12900", result["answer"])

    def test_house_keeps_explicit_number_of_beds_and_rejects_unknown_variant(self):
        result = check_dormitory_price("Сколько стоит Дом студента на 2 места, 2 койко-места, 38 м²?", [HOUSE_RATES])
        self.assertIn("12900 ₽", result["answer"])
        self.assertNotIn("5800", result["answer"])
        result = check_dormitory_price("Сколько стоит Дом студента на 4 места, 44 м²?", [HOUSE_RATES])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["sources"], [])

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
