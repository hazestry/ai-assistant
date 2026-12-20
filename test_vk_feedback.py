import json
from collections import OrderedDict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from bot import UNAVAILABLE, process_vk_message
from dialogue import Dialogue
from vk_feedback import VkFeedback
from vk_formatting import format_source_reply


class FeedbackTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "feedback.jsonl"
        self.feedback = VkFeedback(self.path)
        self.answerer = Mock(return_value=format_source_reply({
            "status": "answered", "raw_answer": "Вот ответ.",
            "sources": [{"title": "Справочник", "source": "https://example.org/help"}],
        }))
        self.send = Mock(return_value=100)
        self.delivered = OrderedDict()
        self.dialogue = Dialogue()
        self.incoming = 0

    def message(self, text, *, payload=None, sender=1):
        self.incoming += 1
        return process_vk_message(
            {"text": text, "payload": payload, "id": self.incoming, "peer_id": 1, "from_id": sender},
            self.answerer, self.send, self.delivered, feedback=self.feedback, dialogue=self.dialogue,
        )

    def buttons(self):
        layout = json.loads(self.send.call_args.kwargs["keyboard"])
        return layout["buttons"]

    def payload(self, slot):
        return self.buttons()[-1][slot]["action"]["payload"]

    def records(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    def test_vote_and_comment_are_linked_without_persisting_chat_ids(self):
        self.message("Где деканат ИГО?")
        self.assertIn("Помогло?", self.send.call_args.args[1])
        self.assertEqual(self.buttons()[0][0]["action"]["type"], "open_link")
        no = self.payload(1)
        self.message("Не то", payload=no)
        self.assertIn("/отзыв", self.send.call_args.args[1])
        self.message("Какие справки можно заказать?")
        self.assertEqual(self.answerer.call_count, 2)
        self.message("/отзыв указан не тот корпус")
        self.send.assert_called_with(1, "Спасибо, отзыв записан!")
        rating, comment = self.records()
        self.assertEqual(rating["rating"], "no")
        self.assertEqual(comment["comment"], "указан не тот корпус")
        self.assertEqual(rating["feedback_id"], comment["feedback_id"])
        self.assertEqual(set(rating), {"time", "feedback_id", "rating"})
        self.assertEqual(set(comment), {"time", "feedback_id", "comment"})

    def test_duplicate_and_other_sender_cannot_vote(self):
        self.message("Какие справки есть?")
        yes = self.payload(0)
        self.message("Да", payload=yes, sender=2)
        self.assertFalse(self.path.exists())
        self.message("Да", payload=yes)
        self.message("Да", payload=yes)
        self.assertEqual([row["rating"] for row in self.records()], ["yes"])
        self.answerer.assert_called_once()

    def test_greetings_thanks_clarification_and_errors_have_no_feedback(self):
        for text in ("привет", "спасибо", "Где деканат?"):
            self.message(text)
            self.assertFalse(self.send.call_args.kwargs)
            self.assertNotIn("Помогло?", self.send.call_args.args[1])
        self.answerer.return_value = UNAVAILABLE
        self.message("Какие справки есть?")
        self.send.assert_called_with(1, UNAVAILABLE)

    def test_keyboard_rejection_retains_source_as_text(self):
        class RejectedKeyboard(Exception):
            code = 911
        self.send.side_effect = [RejectedKeyboard(), 100]
        self.message("Какие справки есть?")
        fallback = self.send.call_args.args[1]
        self.assertIn("https://example.org/help", fallback)
        self.assertNotIn("Помогло?", fallback)
        self.assertFalse(self.feedback.answers)

    def test_expired_ticket_does_not_save_a_vote(self):
        now = [0]
        self.feedback.clock = lambda: now[0]
        self.message("Какие справки есть?")
        yes = self.payload(0)
        now[0] = 3601
        self.message("Да", payload=yes)
        self.assertFalse(self.path.exists())
        self.assertFalse(self.feedback.answers)
