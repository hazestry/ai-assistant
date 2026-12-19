import unittest

from generation import check_room_suffix
from hybrid_search import rerank_results
from room_notation import requested_room_suffix


class RoomSuffixTests(unittest.TestCase):
    def test_ranking_prefers_explicit_definition_over_schedule_text(self):
        unrelated = {"text": "В расписании встречается аудитория 12к.", "rrf_score": 0.03}
        definition = {"text": "Обозначения: «к» — компьютерная аудитория.", "rrf_score": 0.01}
        question = "Что значит буква «к» после номера кабинета в расписании?"
        self.assertIs(rerank_results(question, [unrelated, definition])[0], definition)

    def test_registrations_in_reference_are_case_sensitive(self):
        chunk = {"text": "«М» — мультимедийная аудитория; «м» — мастерская.", "source": "https://example.org"}
        self.assertIn("мультимедийная", check_room_suffix("Что значит «М» в номере аудитории?", [chunk])["answer"])
        self.assertIn("мастерская", check_room_suffix("Что значит «м» в номере аудитории?", [chunk])["answer"])

    def test_conflicting_definitions_do_not_produce_a_guess(self):
        chunks = [{"text": "«к» — компьютерная аудитория."}, {"text": "«к» — кабинет."}]
        result = check_room_suffix("Что означает буква к после номера аудитории?", chunks)
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["sources"], [])

    def test_inventory_question_does_not_trigger_suffix_rule(self):
        self.assertIsNone(requested_room_suffix("Сколько компьютеров в аудитории 283?"))


if __name__ == "__main__":
    unittest.main()
