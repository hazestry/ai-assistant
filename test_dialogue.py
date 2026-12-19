import unittest
from collections import OrderedDict

from bot import process_vk_message
from dialogue import Dialogue
from generation import model_reply_parts


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.dialogue = Dialogue(clock=lambda: self.now)
        self.delivered = OrderedDict()
        self.questions = []
        self.last_id = 0

    def message(self, text, sender=1):
        self.last_id += 1
        sent = []

        def answer(question):
            self.questions.append(question)
            return "Справочный ответ"

        def send(peer, reply):
            sent.append(reply)
            return self.last_id

        process_vk_message(
            {"id": self.last_id, "peer_id": 10, "from_id": sender, "text": text},
            answer, send, self.delivered, dialogue=self.dialogue,
        )
        return sent[0]

    def test_dean_keeps_pending_after_unrecognized_abbreviation(self):
        self.assertIn("институт", self.message("Где деканат МГТУ?"))
        self.assertIn("не распознал", self.message("исэии"))
        self.message("исаии")
        self.assertEqual(self.questions, ["Где находится дирекция ИСАиИ?"])

    def test_scholarship_keeps_type_or_level_from_original_question(self):
        self.assertIn("ВО или СПО", self.message("Сколько будет ГАС?"))
        self.message("во")
        self.assertIn("ГАС? Уровень образования: ВО.", self.questions[-1])
        self.assertIn("какая именно", self.message("Сколько будет стипендия в СПО?"))
        self.message("гсс")
        self.assertIn("СПО? Вид стипендии: ГСС.", self.questions[-1])

    def test_dormitory_asks_only_for_remaining_condition(self):
        self.assertIn("очно или заочно", self.message("Сколько мне платить за общежитие МГТУ?"))
        self.assertEqual(self.message("заочная"), "Вас интересует обычное общежитие или Дом студента № 6?")
        self.message("обычное")
        self.assertEqual(len(self.questions), 1)
        self.assertIn("заочная", self.questions[0])
        self.assertIn("обычное общежитие", self.questions[0])

    def test_pending_is_isolated_expires_and_clears_on_a_new_question(self):
        self.message("Сколько будет ГАС?")
        self.message("во", sender=2)
        self.assertEqual(self.questions[-1], "во")
        self.now = 301
        self.message("во")
        self.assertEqual(self.questions[-1], "во")
        self.message("Сколько будет ГАС?")
        self.message("Где посмотреть расписание?")
        self.message("во")
        self.assertEqual(self.questions[-1], "во")

    def test_evidence_only_output_becomes_empty_and_body_is_preserved(self):
        answer, _, _ = model_reply_parts("Фрагменты, подтверждающие данный ответ:\n1\n5", [], [])
        self.assertEqual(answer, "")
        answer, _, _ = model_reply_parts(
            "Подтверждение из фрагментов:\n[evidence]1,2,4[/evidence]\n\nОтвет по существу.", [], [],
        )
        self.assertEqual(answer, "Ответ по существу.")


if __name__ == "__main__":
    unittest.main()
