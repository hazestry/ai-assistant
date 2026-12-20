"""The calculator is a separate VK action, never a source on a refusal."""

import json
import unittest
from unittest.mock import patch

from bot import STIPEND_CALCULATOR, make_answerer, render_reply
from vk_formatting import VkSourceReply

LINK = STIPEND_CALCULATOR[1]
SOURCE = "https://www.magtu.ru/sveden/grants.html"
ANSWER = {"status": "answered", "raw_answer": "Условия зависят от успеваемости.",
          "sources": [{"source": SOURCE, "title": "Стипендии МГТУ"}]}


def buttons(reply):
    return [button["action"] for row in json.loads(reply.keyboard)["buttons"] for button in row]


class StipendCalculatorTests(unittest.TestCase):
    def test_preserves_answer_and_source_and_adds_action(self):
        for q in ("Какая у меня будет стипендия?", "Кому положена ГАС?", "Сколько будет стипуха?"):
            with self.subTest(q=q):
                reply = render_reply(q, ANSWER, True)
                self.assertEqual(reply.text, ANSWER["raw_answer"])
                self.assertEqual([x["link"] for x in buttons(reply)], [SOURCE, LINK])
                self.assertEqual(buttons(reply)[-1]["label"], "Рассчитать стипендию")
                self.assertIn(LINK, reply.source_footer)

    def test_unknown_answer_and_unrelated_questions_get_no_calculator(self):
        refusal = dict(ANSWER, status="insufficient_context", raw_answer="Нет данных.")
        self.assertEqual(render_reply("Какая стипендия?", refusal, True), "Нет данных.")
        self.assertEqual([x["link"] for x in buttons(render_reply("Где аудитория?", ANSWER, True))], [SOURCE])

    def test_duplicate_calculator_url_is_shown_once(self):
        answer = dict(ANSWER, raw_answer="Калькулятор: " + LINK.replace("http:", "https:"),
                      sources=[*ANSWER["sources"], {"source": LINK, "title": "Калькулятор"}])
        rendered = render_reply("Посчитать стипендию", answer, True)
        self.assertEqual(sum(link["link"] == LINK for link in buttons(rendered)), 1)
        self.assertEqual(rendered.plain_text.count(LINK), 1)
        self.assertNotIn(LINK, rendered.text)

    def test_direct_calculator_request_does_not_call_search_or_generation(self):
        with patch("llm.check_ollama"), patch("hybrid_search.initialize_hybrid", return_value=(None, None, [], None)), \
                patch("hybrid_search.hybrid_search", side_effect=AssertionError("Should not search")):
            answerer = make_answerer(source_buttons=True)
            for question in (
                "Где найти калькулятор стипендии?",
                "Где найти калькулятор стипендии МГТУ?",
                "Пришли ссылку на калькулятор стипендии профкома МГТУ",
                "Как рассчитать стипендию в МГТУ?",
                "кинь кальк стипухи",
                "где клькулятор стипендии мгту",
                "как посчитать стипу",
            ):
                with self.subTest(question=question):
                    reply = answerer(question)
                    self.assertIsInstance(reply, VkSourceReply)
                    self.assertEqual([x["link"] for x in buttons(reply)], [LINK])
        self.assertEqual(render_reply("ГАС", ANSWER, False).count(LINK), 1)


if __name__ == "__main__":
    unittest.main()
