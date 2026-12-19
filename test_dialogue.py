import unittest
from collections import OrderedDict

from bot import process_vk_message
from dialogue import Dialogue, dean_address_fact
from generation import generate_answer, model_reply_parts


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

    def test_ieias_uses_the_director_office_in_its_own_card(self):
        self.message("Где деканат МГТУ?")
        self.message("иэиас")
        related_department = {
            "text": "Кафедра ИЭиАС\nКабинет директора: ауд. 121.",
            "source": "https://example.org/chair",
        }
        institute = {
            "text": "Институт энергетики и автоматизированных систем — ИЭиАС\n"
                    "Кабинет директора: пр-кт Ленина, 38, ауд. 359.",
            "source": "https://example.org/institute",
        }
        answer, source = dean_address_fact(self.questions[-1], [related_department, institute])
        self.assertEqual(answer, "Кабинет директора ИЭиАС: пр-кт Ленина, 38, ауд. 359.")
        self.assertEqual(source, institute)

    def test_scholarship_keeps_type_or_level_from_original_question(self):
        self.assertIn("ВО или СПО", self.message("Сколько будет ГАС?"))
        self.message("во")
        self.assertIn("ГАС? Уровень образования: ВО.", self.questions[-1])
        self.assertIn("какая именно", self.message("Сколько будет стипендия в СПО?"))
        self.message("гсс")
        self.assertIn("СПО? Вид стипендии: ГСС.", self.questions[-1])

    def test_dormitory_asks_only_for_remaining_condition(self):
        self.assertIn("очно или заочно", self.message("Сколько мне платить за общежитие МГТУ?"))
        self.assertEqual(self.message("зачоно"), "Вас интересует обычное общежитие или Дом студента № 6?")
        self.message("обычное")
        self.assertEqual(len(self.questions), 1)
        self.assertIn("заочная", self.questions[0])
        self.assertIn("обычное общежитие", self.questions[0])

    def test_pgas_followup_for_spo_explains_what_is_missing(self):
        self.message("Сколько будет стипендия в СПО?")
        self.message("пгас")
        result = generate_answer(self.questions[-1], [])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertIn("студентам СПО", result["raw_answer"])
        self.assertIn("ПГАС", result["raw_answer"])
        self.assertNotIn("₽", result["raw_answer"])

    def test_dormitory_six_selects_the_house_in_the_pending_question(self):
        for selection in ("6", "№6", "общежитие 6", "общежитие № 6"):
            with self.subTest(selection=selection):
                self.message("Сколько мне платить за общежитие МГТУ?")
                self.message("заочно")
                reply = self.message(selection)
                self.assertIn("количество мест и площадь", reply)
                self.assertEqual(self.message("6"), reply)
                self.message("3 места, 38 м²")
                self.assertIn("Дом студента № 6", self.questions[-1])
                self.assertIn("заочная", self.questions[-1])
                self.assertIn("3 места, 38 м²", self.questions[-1])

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
