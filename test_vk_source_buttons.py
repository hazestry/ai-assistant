"""Verify what is sent to VK without tokens, a live chat or Ollama."""
from collections import OrderedDict
import json
import unittest
from unittest.mock import Mock, patch

from bot import handle_message, make_answerer, process_vk_message
from vk_formatting import VkSourceReply, format_source_reply

SCHEDULE = "https://timetable.magtu.ru/"
COLLEGE = "https://magtu.ru/sveden/struct/college.html"
UNIVERSITY = "https://magtu.ru/sveden/struct/consultations.html?term=1&group=test"
EVENT = {"peer_id": 41, "id": 101, "text": "Где расписание?"}


def metadata(link, title="Расписание МГТУ"):
    return {"source": link, "title": title}


def reply(raw="Расписание есть на сайте МГТУ.", sources=None, status="answered"):
    return format_source_reply({
        "raw_answer": raw,
        "sources": [metadata(SCHEDULE)] if sources is None else sources,
        "status": status,
    })


def actions(result):
    keyboard = json.loads(result.keyboard)
    assert keyboard["inline"] is True
    return [button["action"] for row in keyboard["buttons"] for button in row]


class KeyboardRejected(Exception):
    code = 912


class SourceButtonsTests(unittest.TestCase):
    def test_removes_duplicate_url_and_uses_short_visible_title(self):
        rendered = reply(raw=f"Расписание доступно здесь: {SCHEDULE}")
        self.assertIsInstance(rendered, VkSourceReply)
        self.assertNotIn(SCHEDULE, rendered.text)
        self.assertEqual(actions(rendered), [
            {"type": "open_link", "label": "Источник: Расписание МГТУ", "link": SCHEDULE}
        ])
        self.assertIn(SCHEDULE, rendered.plain_text)

    def test_prefers_cited_source_and_preserves_url_without_changes(self):
        rendered = reply(
            raw=f"См. [страницу университета]({UNIVERSITY}).",
            sources=[metadata(COLLEGE, "Колледж"), metadata(UNIVERSITY, "Университет")],
        )
        self.assertEqual([x["link"] for x in actions(rendered)], [UNIVERSITY])
        self.assertNotIn(UNIVERSITY, rendered.text)

    def test_limits_to_two_distinct_sources_and_trims_titles(self):
        long_title = "Кафедра бизнес-информатики и информационных технологий МГТУ"
        rendered = reply(sources=[metadata(SCHEDULE, long_title), metadata(SCHEDULE, long_title),
                                  metadata(COLLEGE, long_title), metadata(UNIVERSITY, "Третий")])
        buttons = actions(rendered)
        self.assertEqual([x["link"] for x in buttons], [SCHEDULE, COLLEGE])
        self.assertEqual(len({x["label"] for x in buttons}), 2)
        self.assertTrue(all(len(x["label"]) <= 40 for x in buttons))

    def test_unsupported_links_do_not_become_buttons_or_source_footer(self):
        rendered = reply(sources=[metadata("javascript:alert(1)"),
                                  metadata("https://someone:password@example.org/"),
                                  metadata("https://chatgpt.com/library?file_id=sample")])
        self.assertEqual(rendered, "Расписание есть на сайте МГТУ.")

    def test_clarification_has_no_keyboard(self):
        rendered = reply(raw="Уточните, пожалуйста, институт.", sources=[], status="insufficient_context")
        self.assertEqual(rendered, "Уточните, пожалуйста, институт.")

    def test_only_final_message_part_has_keyboard(self):
        rendered = reply(raw=("Длинный текст ответа. " * 250).strip())
        send = Mock(return_value=4)
        delivered = OrderedDict()
        self.assertTrue(process_vk_message(EVENT, lambda q: rendered, send, delivered))
        self.assertGreater(send.call_count, 1)
        self.assertTrue(all(not call.kwargs for call in send.call_args_list[:-1]))
        self.assertEqual(send.call_args.kwargs["keyboard"], rendered.keyboard)
        self.assertFalse(process_vk_message(EVENT, lambda q: rendered, send, delivered))
        self.assertIn(SCHEDULE, handle_message(EVENT["text"], lambda q: rendered))

    def test_explicit_rejection_falls_back_to_clickable_plain_url(self):
        rendered = reply()
        send = Mock(side_effect=[KeyboardRejected(), 5])
        self.assertTrue(process_vk_message(EVENT, lambda q: rendered, send, OrderedDict()))
        self.assertEqual(send.call_count, 2)
        self.assertIn("keyboard", send.call_args_list[0].kwargs)
        self.assertIn(SCHEDULE, send.call_args.args[1])
        self.assertEqual(send.call_args.kwargs, {})

    def test_ambiguous_network_failure_does_not_send_second_copy(self):
        send = Mock(side_effect=TimeoutError())
        with self.assertRaises(TimeoutError):
            process_vk_message(EVENT, lambda q: reply(), send, OrderedDict())
        self.assertEqual(send.call_count, 1)

    def test_runtime_answerer_forwards_the_button_payload(self):
        with patch("llm.check_ollama"), patch("hybrid_search.initialize_hybrid", return_value=(None, None, [], None)), \
                patch("hybrid_search.hybrid_search", return_value=[]), \
                patch("generation.generate_answer", return_value={
                    "status": "answered", "raw_answer": "Ответ.", "sources": [metadata(SCHEDULE)],
                }):
            answerer = make_answerer(source_buttons=True)
            send = Mock(return_value=1)
            process_vk_message(EVENT, answerer, send, OrderedDict())
        self.assertEqual(send.call_args.args, (41, "Ответ."))
        button = json.loads(send.call_args.kwargs["keyboard"])["buttons"][0][0]["action"]
        self.assertEqual(button["link"], SCHEDULE)


if __name__ == "__main__":
    unittest.main()
