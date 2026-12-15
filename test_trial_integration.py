"""Contract checks for the local trial: no VK requests or Ollama model."""
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from bot import make_answerer, handle_message, UNAVAILABLE
import generation

CHUNK = {"chunk_id": "test", "title": "Тестовый документ", "source": "https://example.org/test", "text": "Во фрагменте есть адрес, основание: лечение, фактические расходы.", "score": 0.9}

def response(payload):
    result = Mock()
    result.json.return_value = payload
    return result

class TrialIntegration(unittest.TestCase):
    def setUp(self):
        self.hybrid = ModuleType("hybrid_search")
        self.hybrid.initialize_hybrid = Mock(return_value=(None, None, [], None))
        self.hybrid.hybrid_search = Mock(return_value=[CHUNK])
        modules = patch.dict(sys.modules, {"hybrid_search": self.hybrid})
        modules.start()
        self.addCleanup(modules.stop)
        get = patch("llm.requests.get", return_value=response({"models": [{"name": "qwen2.5:3b"}]}))
        self.get = get.start()
        self.addCleanup(get.stop)
        main = patch("llm.requests.post", return_value=response({"message": {"content": "Адрес указан в документе."}}))
        self.post = main.start()
        self.addCleanup(main.stop)
        self.answerer = make_answerer(top_k=4)

    def test_passes_search_context_and_returns_source(self):
        answer = handle_message("Подскажите адрес отдела", self.answerer)
        self.get.assert_called_once()
        self.hybrid.hybrid_search.assert_called_once_with("Подскажите адрес отдела", None, None, [], None, top_k=4)
        self.assertIn(CHUNK["text"], self.post.call_args.kwargs["json"]["messages"][1]["content"])
        self.assertIn(CHUNK["source"], answer)

    def test_ambiguous_dean_question_needs_clarification(self):
        self.assertIn("уточните", handle_message("Где деканат?", self.answerer).lower())
        self.post.assert_not_called()

    def test_specific_dean_question_reaches_generation(self):
        handle_message("Где деканат института энергетики?", self.answerer)
        self.post.assert_called_once()

    def test_empty_search_does_not_invent_an_answer(self):
        self.hybrid.hybrid_search.return_value = []
        self.assertIn("нет достаточной информации", handle_message("Где находится отдел?", self.answerer))
        self.post.assert_not_called()

    def test_special_case_not_answered_without_grounding(self):
        answer = handle_message("Как получить помощь на лечение?", self.answerer)
        self.post.assert_called_once()
        self.assertNotIn("20 000", answer)

    def test_model_failure_has_distinct_user_message(self):
        from requests.exceptions import Timeout
        self.post.side_effect = Timeout()
        with self.assertLogs("bot", "ERROR"):
            self.assertEqual(handle_message("Подскажите адрес отдела", self.answerer), UNAVAILABLE)
