from pathlib import Path
import logging
import re
from collections import OrderedDict
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from bot import configure_logging, process_vk_message
from fact_answers import compact_fact_context, find_direct_answer
from generation import generate_answer


class DirectFactsTests(unittest.TestCase):
    @patch("generation.generate_text", side_effect=AssertionError("The model must not merge directory cards"))
    def test_department_address_uses_exact_card_and_explicit_scope(self, model):
        cards = [
            {"text": "Белорецкий филиал\nАдрес: ул. Косоротова, 6.", "source": "https://example.org/branch"},
            {"text": "Кафедра экономики\nГрафик: среда 12:00–14:00.", "source": "https://example.org/hours"},
            {"text": "Главный корпус\nАудитория 601.", "source": "https://example.org/map"},
            {"text": "Кафедра экономики\nПодразделение: Институт экономики и управления — ИЭиУ.\n"
                     "Адрес: пр-кт Ленина, 24, каб. 202 — заведующая; каб. 204 — преподавательская.",
             "source": "https://example.org/economics"},
            {"text": "Кафедра бизнес-информатики и информационных технологий\n"
                     "Подразделение: Институт энергетики и автоматизированных систем — ИЭиАС.\n"
                     "Адрес: пр-кт Ленина, 38, ауд. 135 — кафедра.",
             "source": "https://example.org/biit"},
        ]
        for question, office, link in (
            ("Где находится кафедра экономики?", "каб. 204", "https://example.org/economics"),
            ("Где кафедра экономики в ИЭиУ?", "каб. 204", "https://example.org/economics"),
            ("Адрес кафедры БИиИТ", "ауд. 135", "https://example.org/biit"),
        ):
            with self.subTest(question=question):
                result = generate_answer(question, cards)
                self.assertIn(office, result["raw_answer"])
                self.assertEqual([item["source"] for item in result["sources"]], [link])
        for question in (
            "Где находится кафедра экономики в Белорецком филиале?",
            "Где кафедра экономики Белорецкого филиала?",
            "Где кафедра экономики в ИЭиАС?",
        ):
            with self.subTest(question=question):
                result = generate_answer(question, cards)
                self.assertEqual("insufficient_context", result["status"])
                self.assertNotIn("Косоротова", result["answer"])
                self.assertEqual([], result["sources"])
        result = generate_answer("6", cards)
        self.assertEqual("clarification", result["status"])
        self.assertIn("что означает этот номер", result["raw_answer"])
        model.assert_not_called()

    def test_library_name_and_hours_come_from_matching_card(self):
        card = {
            "text": "Библиотечно-информационный комплекс\nДиректор: Тестова Анна Петровна.\nГрафик работы: пн-чт 8:00–17:00.",
            "source": "https://example.org/library",
        }
        other = {"text": "Институт\nДиректор: Другов Иван Петрович.", "source": "https://example.org/other"}
        result, source = find_direct_answer(
            "Кто является директором Библиотечно-информационного комплекса (БИК)?", [other, card]
        )
        self.assertIn("Тестова Анна Петровна", result)
        self.assertIs(source, card)
        self.assertIn("8:00–17:00", find_direct_answer("Каков график работы директора БИК?", [card])[0])

    def test_conflicting_campus_cards_do_not_give_a_direct_answer(self):
        cards = [
            {"text": "Студенческий городок\nДиректор: Тестов Иван Петрович.", "source": "https://example.org/one"},
            {"text": "Студенческий городок и общежития\nДругов Иван Петрович\nдиректор студенческого городка",
             "source": "https://example.org/two"},
        ]
        self.assertIsNone(find_direct_answer("Кто директор студенческого городка МГТУ?", cards))

    def test_schedule_link_requires_the_official_service_and_instructions(self):
        text = "Поле «Группа или имя преподавателя». Сервис открывается без авторизации."
        q = "Как посмотреть расписание пар своей группы без входа на портал?"
        self.assertIsNone(find_direct_answer(q, [{"text": text, "source": "https://example.org"}]))
        self.assertIn("https://timetable.magtu.ru/", find_direct_answer(
            q, [{"text": text, "source": "https://timetable.magtu.ru/"}]
        )[0])

    def test_compact_context_only_for_confirmed_single_address(self):
        address = {"text": "Адрес Отдела практик: ул. Пример, 1."}
        other = {"text": "Порядок согласования практики."}
        chunks = [other, address]
        self.assertEqual(compact_fact_context("Где расположен Отдел практик МГТУ?", chunks), [address])
        self.assertIs(compact_fact_context("Где отдел практик и как согласовать договор?", chunks), chunks)
        conflict = chunks + [{"text": "Адрес Отдела практик: ул. Пример, 2."}]
        self.assertIs(compact_fact_context("Где расположен Отдел практик МГТУ?", conflict), conflict)


    def test_vtip_department_head_address(self):
        chunk = {
            "chunk_id": "1_1_2_024",
            "text": (
                "Кафедра вычислительной техники и программирования\n"
                "Адрес: пр-кт Ленина, 38, ауд. 286 — заведующая; "
                "ауд. 283 — кафедра."
            ),
            "source": "https://example.org/vtip",
        }
        result = find_direct_answer(
            "Где сидит завкафедрой ВТиП?", [chunk]
        )
        self.assertIsNotNone(result)
        self.assertIn("ауд. 286", result[0])
        self.assertIs(result[1], chunk)

    def test_dormitory_commandant(self):
        chunk = {
            "chunk_id": "4_2_009",
            "text": (
                "Студенческий городок и общежития — Общежитие № 5\n"
                "г. Магнитогорск, ул. Уральская, 61\n"
                "Комендант: Катунина Елена Вячеславовна"
            ),
            "source": "https://example.org/dorms",
        }
        result = find_direct_answer(
            "Кто является комендантом общежития № 5?", [chunk]
        )
        self.assertIsNotNone(result)
        self.assertIn("Катунина", find_direct_answer("коменаднт пятой общаги", [chunk])[0])
        self.assertIn("Катунина Елена Вячеславовна", result[0])
        self.assertIs(result[1], chunk)
        for question in (
            "Кто может жить в общежитии № 5?",
            "Кто комендант общежития № 5 и какой у него телефон?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(find_direct_answer(question, [chunk]))


    def test_college_certificate_deadline(self):
        chunk = {
            "chunk_id": "2_3_013",
            "text": (
                "В какие сроки выдают справку об обучении студентам колледжа "
                "после отчисления?\n"
                "При отчислении в предыдущие годы срок составляет до 30 "
                "календарных дней с момента подачи заявления."
            ),
            "source": "https://example.org/certificate",
        }
        result = find_direct_answer(
            "Сколько делают справку об обучении в колледже, "
            "если меня отчислили в прошлом году?",
            [chunk],
        )
        self.assertIsNotNone(result)
        self.assertIn("30 календарных дней", result[0])
        self.assertIs(result[1], chunk)
        self.assertIsNone(find_direct_answer(
            "Где забрать справку об обучении в колледже, если меня отчислили в прошлом году?",
            [chunk],
        ))



class FileLogTests(unittest.TestCase):
    def test_stages_share_request_id_without_message_contents(self):
        root = logging.getLogger()
        old_level = root.level
        old_handlers = list(root.handlers)
        old_formatters = [handler.formatter for handler in old_handlers]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "vk-bot.log"
            try:
                root.setLevel(logging.INFO)
                configure_logging(path)
                configure_logging(path)
                process_vk_message(
                    {"id": 123, "peer_id": 456, "text": "PRIVATE_QUESTION"},
                    lambda text: "PRIVATE_ANSWER",
                    Mock(return_value=789),
                    OrderedDict(),
                )
            finally:
                for handler in list(root.handlers):
                    if handler not in old_handlers:
                        root.removeHandler(handler)
                        handler.close()
                root.setLevel(old_level)
                for handler, formatter in zip(old_handlers, old_formatters):
                    handler.setFormatter(formatter)
            log = path.read_text(encoding="utf8")
            ids = re.findall(r"request_id=([0-9a-f]+)", log)
            self.assertEqual(len(ids), 3)
            self.assertEqual(len(set(ids)), 1)
            self.assertRegex(log, r"stage=sent .*duration_ms=")
            self.assertNotIn("PRIVATE_", log)
