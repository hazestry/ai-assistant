"""Regression cases for association-level and team-level leadership in VK."""

import json
from collections import OrderedDict
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock, patch

from bot import make_answerer, process_vk_message
from club_answers import CLUBS, KVN, answer_club_question, build_club_directory

KB = Path(__file__).resolve().parent / "data/knowledge_base/chunks.jsonl"
with KB.open(encoding="utf-8") as file:
    CHUNKS = list(map(json.loads, file))


class ClubAnswersTests(TestCase):
    def test_vk_looks_up_leaders_and_descriptions_without_mixing_associations(self):
        cases = [
            ("кто руководитель сно", "Вшивкова Мария Сергеевна", "Игнатов", "Студенческое научное общество"),
            ("кто руководитель культоргов", "Якушева Алиса Алексеевна", "Довгань", "Институт культоргов"),
            ("кто такие культорги", "Институт культоргов", "КВН", "Институт культоргов"),
            ("кто руководитель КВН 1934", "Бурьянова Лада Дмитриевна", "Файзуллин", KVN),
            ("кто руководитель направления КВН", "Файзуллин Никита Игоревич", "Бурьянова", KVN),
            ("кто руководитель Медиа КВН", "Горюнов Денис Ильич", "Файзуллин", KVN),
            ("кто руководитель КВН в МГТУ им. Г. И. Носова?", "Файзуллин Никита Игоревич", None, KVN),
        ]
        with patch("llm.check_ollama"), patch("hybrid_search.initialize_hybrid", return_value=(None, None, CHUNKS, None)), \
                patch("hybrid_search.hybrid_search", side_effect=AssertionError("Should use the named club")), \
                patch("generation.generate_answer", side_effect=AssertionError("No LLM needed")):
            answerer = make_answerer(source_buttons=True)
            for q, expected, excluded, club in cases:
                with self.subTest(q=q):
                    event = {"peer_id": 41, "text": q, "id": 71, "conversation_message_id": 71}
                    send = Mock(return_value=1)
                    process_vk_message(event, answerer, send, OrderedDict())
                    text = send.call_args.args[1]
                    self.assertIn(expected, text)
                    if excluded:
                        self.assertNotIn(excluded, text)
                    elif club == KVN:
                        self.assertIn("Бурьянова Лада Дмитриевна", text)
                    buttons = json.loads(send.call_args.kwargs["keyboard"])["buttons"]
                    self.assertEqual([[b["action"]["link"] for b in row] for row in buttons], [[CLUBS[club][1]]])

    def test_never_guesses_or_misattributes_when_leader_card_is_missing(self):
        directory = build_club_directory([c for c in CHUNKS if c["chunk_id"] != "4_2_134"])
        unknown = answer_club_question("кто руководитель культоргов", directory)
        self.assertEqual(unknown["status"], "insufficient_context")
        self.assertEqual(unknown["sources"], [])
        self.assertNotIn("Довгань", unknown["answer"])

    def test_broad_question_and_detailed_questions_are_kept_separate(self):
        directory = build_club_directory(CHUNKS)
        broad = answer_club_question("Кто руководители студенческих объединений?", directory)
        self.assertEqual(broad["status"], "clarification")
        self.assertEqual(broad["sources"], [])
        for q in (
            "Кто руководитель отдела по работе с активом СНО?",
            "Кто руководитель студгородка?", "Чем отличается СНО от КВН?",
        ):
            self.assertIsNone(answer_club_question(q, directory), q)


    def test_joining_routes_to_confirmed_organization_leader(self):
        directory = build_club_directory(CHUNKS)
        cases = [
            ("Как вступить в СНО?", "Вшивкова Мария Сергеевна", "Студенческое научное общество"),
            ("Как попасть в Культорги?", "Якушева Алиса Алексеевна", "Институт культоргов"),
            ("Хочу присоединиться к КВН 1934", "Бурьянова Лада Дмитриевна", KVN),
        ]
        for q, leader, club in cases:
            result = answer_club_question(q, directory)
            self.assertEqual(result["status"], "answered")
            self.assertIn(leader, result["answer"])
            self.assertIn("напишите", result["answer"])
            self.assertEqual([x["source"] for x in result["sources"]], [CLUBS[club][1]])
        broad = answer_club_question("Как вступить в студенческое объединение?", directory)
        self.assertEqual(broad["status"], "clarification")
        self.assertFalse(broad["sources"])
