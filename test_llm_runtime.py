import unittest
from unittest.mock import Mock, patch

import requests

import llm


class OllamaRuntimeTests(unittest.TestCase):
    def test_warmup_uses_same_model_context_threads_and_residency_as_generation(self):
        response = Mock()
        response.json.return_value = {"message": {"content": "Ответ"}}
        with (
            patch.object(llm, "OLLAMA_PREWARM", True),
            patch.object(llm, "OLLAMA_NUM_THREAD", 6),
            patch.object(llm, "OLLAMA_KEEP_ALIVE", "15m"),
            patch.object(llm.requests, "post", return_value=response) as post,
        ):
            self.assertTrue(llm.warm_ollama())
            self.assertEqual(llm.generate_text("Правила", "Вопрос"), "Ответ")
        warm, answer = [call.kwargs["json"] for call in post.call_args_list]
        self.assertEqual(warm["messages"], [])
        self.assertEqual(warm["model"], answer["model"])
        self.assertEqual(warm["options"], answer["options"])
        self.assertEqual(warm["options"]["num_thread"], 6)
        self.assertEqual(warm["keep_alive"], answer["keep_alive"])

    def test_warmup_opt_out_and_error(self):
        with patch.object(llm, "OLLAMA_PREWARM", False), patch.object(llm.requests, "post") as post:
            self.assertFalse(llm.warm_ollama())
            post.assert_not_called()
        with (
            patch.object(llm, "OLLAMA_PREWARM", True),
            patch.object(llm.requests, "post", side_effect=requests.Timeout),
            self.assertRaises(llm.LLMError),
        ):
            llm.warm_ollama()


if __name__ == "__main__":
    unittest.main()
