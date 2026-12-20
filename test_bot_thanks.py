from collections import OrderedDict
from unittest import TestCase
from unittest.mock import Mock, patch

from bot import THANKS_REPLIES, handle_message, process_vk_message
from dialogue import Dialogue


class ThanksTests(TestCase):
    def test_short_thanks_draw_from_several_replies_without_rag(self):
        answerer = Mock(side_effect=AssertionError("RAG called"))
        with patch("bot.choice", side_effect=THANKS_REPLIES):
            inputs = ("Спасибо!", "Большое спасибо ❤️", "спс", "Поняла, спасибо")
            self.assertEqual(tuple(handle_message(text, answerer) for text in inputs), THANKS_REPLIES)
        answerer.assert_not_called()

    def test_thanks_with_new_question_goes_to_answerer(self):
        answerer = Mock(return_value="Ответ на вопрос")
        for text in ("Спасибо! А где взять справку?", "Спасибо, а когда стипендия?",
                     "Спасибо за что?", "Где находится кафе «Спасибо»?"):
            self.assertEqual(handle_message(text, answerer), "Ответ на вопрос")
            answerer.assert_called_with(text)

    def test_vk_thanks_has_no_keyboard_and_does_not_clear_pending_question(self):
        answerer, send, dialogue = Mock(return_value="По существу"), Mock(return_value=100), Dialogue()
        delivered = OrderedDict()
        base = {"peer_id": 1, "from_id": 1}
        process_vk_message({**base, "id": 1, "text": "Где деканат?"}, answerer, send, delivered, dialogue=dialogue)
        self.assertIn((1, 1), dialogue.pending)
        before = dialogue.pending[(1, 1)]
        with patch("bot.choice", return_value=THANKS_REPLIES[0]):
            process_vk_message({**base, "id": 2, "text": "Спасибо 🙏"}, answerer, send, delivered, dialogue=dialogue)
        send.assert_called_with(1, THANKS_REPLIES[0])
        self.assertEqual(dialogue.pending[(1, 1)], before)
        answerer.assert_not_called()
