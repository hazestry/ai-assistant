"""Refusals in VK must not cite irrelevant search hits."""

import unittest
from unittest.mock import patch

from generation import generate_answer
from vk_formatting import VkSourceReply, format_generation_result, format_source_reply

CHUNK = {
    "chunk_id": "4_2_154",
    "section": "4.2",
    "title": "Внеучебная жизнь, спорт и общежития",
    "text": "Материалы о студенческих организациях.",
    "source": "https://www.magtu.ru/vneuchebnaya-deyatelnost/studencheskie-organizatsii.html",
}
SOURCE = {"title": CHUNK["title"], "source": CHUNK["source"]}


class RefusalSourcesTests(unittest.TestCase):
    def test_given_terentyev_response_is_a_refusal(self):
        for text in (
            "Терентьев не упоминается в данных фрагментах.",
            "В предоставленных материалах Терентьев не упоминается.",
            "В найденном контексте Терентьев не упоминается.",
        ):
            with self.subTest(text=text):
                with patch("generation.generate_text", return_value=text):
                    result = generate_answer("Кто такой Терентьев?", [CHUNK])
                self.assertEqual(result["status"], "insufficient_context")
                self.assertEqual(result["sources"], [])
                self.assertEqual(format_generation_result(result), text)
                self.assertEqual(format_source_reply(result), text)

    def test_legacy_rejection_never_shows_a_source_in_either_vk_format(self):
        for status in ("insufficient_context", "out_of_scope", "clarification", "error"):
            for header in ("Источники", "Источники:", "**Источники:**"):
                with self.subTest(status=status, header=header):
                    result = {"status": status, "sources": [SOURCE], "answer": (
                        "У меня нет подтверждения.\n\n" + header + "\n• " + SOURCE["title"] + "\n" + SOURCE["source"]
                    )}
                    answer = "У меня нет подтверждения."
                    self.assertEqual(format_generation_result(result), answer)
                    self.assertEqual(format_source_reply(result), answer)

    def test_url_in_non_answer_is_not_clickable_even_if_raw(self):
        result = {"status": "insufficient_context", "raw_answer": (
            "Не могу подтвердить.\n" + SOURCE["source"]
        ), "sources": [SOURCE]}
        self.assertEqual(format_generation_result(result), "Не могу подтвердить.")
        self.assertEqual(format_source_reply(result), "Не могу подтвердить.")

    def test_grounded_part_keeps_its_source_when_a_secondary_detail_is_missing(self):
        text = "Терентьев Дмитрий Вячеславович — ректор МГТУ. График приёма не упоминается в данных фрагментах."
        rector = dict(CHUNK, text=text.split(". ")[0], source="https://magtu.ru/sveden/struct/rektorat.html")
        with patch("generation.generate_text", return_value=text):
            result = generate_answer("Кто такой Терентьев?", [rector])
        self.assertEqual(result["status"], "answered")
        self.assertIn(rector["source"], format_generation_result(result))
        self.assertIsInstance(format_source_reply(result), VkSourceReply)


if __name__ == "__main__":
    unittest.main()
