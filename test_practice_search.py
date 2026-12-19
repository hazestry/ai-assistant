import unittest

from hybrid_search import detect_special_intent, rerank_results


class PracticeOfficeRankingTests(unittest.TestCase):
    def test_address_of_the_named_office_outranks_generic_practice_text(self):
        generic = {
            "title": "Практика",
            "text": "Сроки и график практики опубликованы на портале.",
            "rrf_score": 0.032,
        }
        university = {
            "title": "Подразделения",
            "text": "Адрес Отдела практик: пр. Карла Маркса, 45/2, каб. 206.",
            "rrf_score": 0.015,
        }
        college = {
            "title": "Колледж",
            "text": "Отдел практической подготовки, ул. Грязнова, 36, ауд. А104.",
            "rrf_score": 0.025,
        }
        candidates = [generic, university, college]
        self.assertIs(
            rerank_results("Где расположен Отдел практик МГТУ?", candidates)[0],
            university,
        )
        self.assertIs(
            rerank_results("Где находится отдел практической подготовки колледжа?", candidates)[0],
            college,
        )

    def test_general_practice_question_keeps_its_existing_search(self):
        self.assertIsNone(detect_special_intent("Куда мне обращаться по практике?"))
        self.assertIsNone(detect_special_intent("Когда начинается производственная практика?"))


if __name__ == "__main__":
    unittest.main()
