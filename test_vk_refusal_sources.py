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

    def test_borscht_rejection_without_protocol_never_shows_sources(self):
        text = "Фрагменты базы знаний не содержат рецепта борща. Они касаются университета."
        with patch("generation.generate_text", return_value=text):
            result = generate_answer("рецепт борща", [CHUNK])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(format_source_reply(result), text)

    def test_ollama_loose_status_and_evidence_do_not_leak_into_vk(self):
        text = ("status:out_of_scope\nОтвет: Обратитесь за рецептом в библиотеку."
                "\n\nПодтверждение: <evidence>1,2,3,4</evidence>")
        with patch("generation.generate_text", return_value=text):
            result = generate_answer("рецепт борща", [CHUNK])
        self.assertEqual(result["status"], "out_of_scope")
        self.assertEqual(result["sources"], [])
        self.assertEqual(format_source_reply(result),
                         "Я отвечаю на справочные вопросы об учёбе и студенческой жизни в МГТУ.")

    def test_ollama_bare_status_and_prefixed_evidence_are_removed(self):
        text = "Insufficient_context\n\nФрагменты базы знаний, которые подтверждают это утверждение: <evidence>1,2</evidence>"
        with patch("generation.generate_text", return_value=text):
            result = generate_answer("рецепт борща", [CHUNK])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertEqual(result["sources"], [])
        self.assertIn("нет достаточной информации", format_source_reply(result))
        self.assertNotIn("<evidence>", format_source_reply(result))

    def test_status_with_parenthesized_note_is_not_printed(self):
        with patch("generation.generate_text", return_value="Insufficient_context (нет сведений о ректоре)"):
            result = generate_answer("пример запроса", [CHUNK])
        self.assertEqual(result["status"], "insufficient_context")
        self.assertFalse(result["sources"])
        self.assertNotIn("Insufficient_context", format_generation_result(result))

    def test_explicit_refusal_or_clarification_discards_forged_evidence(self):
        for status in ("out_of_scope", "insufficient_context", "clarification"):
            with self.subTest(status=status):
                text = f"<status>{status}</status>\nПомочь с этим запросом не получится.\n<evidence>1</evidence>"
                with patch("generation.generate_text", return_value=text):
                    result = generate_answer("пример запроса", [CHUNK])
                self.assertEqual(result["status"], status)
                self.assertEqual(result["sources"], [])
                self.assertNotIn("<status>", format_source_reply(result))

    def test_llm_answer_sources_require_in_context_evidence(self):
        other = dict(CHUNK, chunk_id="1_3_001", source="https://magtu.ru/rooms")
        for evidence, expected in (("2,2,999", [other["source"]]), ("777", []), ("", [])):
            with self.subTest(evidence=evidence):
                text = f"<status>answered</status>\nАдрес опубликован. https://example.org/fake\n<evidence>{evidence}</evidence>"
                with patch("generation.generate_text", return_value=text):
                    result = generate_answer("пример запроса", [CHUNK, other])
                self.assertEqual([x["source"] for x in result["sources"]], expected)
                self.assertNotIn("example.org", format_generation_result(result))
                self.assertNotIn("<evidence>", format_generation_result(result))

    def test_bare_numbered_evidence_is_hidden_and_maps_to_confirmed_links(self):
        other = dict(CHUNK, chunk_id="1_3_001", source="https://magtu.ru/rooms")
        for status, expected in (("", [CHUNK["source"], other["source"]]), ("clarification", [])):
            prefix = f"<status>{status}</status>\n" if status else ""
            raw = prefix + "Подтверждение: [1], [2], [99]\n\nАдрес опубликован."
            with patch("generation.generate_text", return_value=raw):
                result = generate_answer("пример запроса", [CHUNK, other])
            self.assertEqual([x["source"] for x in result["sources"]], expected)
            self.assertNotIn("Подтверждение", format_generation_result(result))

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
        with patch("generation.generate_text", return_value=f"<status>answered</status>\n{text}\n<evidence>1</evidence>"):
            result = generate_answer("Кто такой Терентьев?", [rector])
        self.assertEqual(result["status"], "answered")
        self.assertIn(rector["source"], format_generation_result(result))
        self.assertIsInstance(format_source_reply(result), VkSourceReply)


if __name__ == "__main__":
    unittest.main()
