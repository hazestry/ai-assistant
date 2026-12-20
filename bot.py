"""Обработка сообщений VK и вызов RAG."""
import logging
import re
import time
from collections import OrderedDict
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from pathlib import Path
from random import choice
from uuid import uuid4

from academic_catalog import answer_academic_catalog, answer_dormitory_catalog, build_academic_catalog
from club_answers import answer_club_question, build_club_directory
from contact_answers import check_contact_question
from dialogue import Dialogue
from fact_answers import certificate_overview, department_address_result, numeric_request_clarification
from query_processing import is_dormitory_query, normalize_short_query
from staff_answers import answer_staff_identity, build_staff_directory

from vk_feedback import VkFeedback
from vk_formatting import (
    VkSourceReply, clean_vk_text, format_generation_result, format_source_reply, split_vk_message,
)

logger = logging.getLogger(__name__)
request_id = ContextVar("vk_request_id", default=None)
WELCOME = ("Привет! Я 404 — справочный ассистент МГТУ им. Г. И. Носова. "
           "Задайте вопрос об университете.")
UNAVAILABLE = "Сервис временно недоступен. Попробуйте позже."

THANKS_REPLIES = (
    "Пожалуйста! Одним квестом меньше 😌",
    "Не за что! Если что, я тут.",
    "На здоровье! Удачи с учёбой ✨",
    "Всегда пожалуйста 😊",
)
THANKS_ONLY = re.compile(
    r"(?:"
    r"(?:(?:большое|огромное)\s+)?спасибо"
    r"(?:\s+(?:большое|огромное|тебе|вам|за\s+(?:помощь|ответ|подсказку)))?"
    r"|пасиб(?:о|ки)?|спс|благодарю(?:\s+(?:тебя|вас|за помощь|за ответ))?"
    r"|(?:понял[аи]?|ясно|понятно|окей|ок|супер|класс)[,! .]+спасибо"
    r")"
    r"(?:[\s!.,:;()~❤♥️🙂😊😌🙏👍🫶🙌☺✨]*)",
    re.IGNORECASE,
)


def thanks_reply(text):
    if THANKS_ONLY.fullmatch((text or "").strip()):
        return choice(THANKS_REPLIES)


STIPEND_CALCULATOR = ("Рассчитать стипендию", "http://profcom.magtu.ru/stipend_calculator/")
STIPEND_TOPIC = re.compile(r"\b(?:стипенди[а-яё]*|стип(?:а|у|е|ы|ой|ух[а-яё]*)|гас|гсс|пгас|пгсс)\b", re.I)
CALCULATOR_REQUEST = re.compile(
    r"(?:"
    r"(?:(?:где(?: (?:найти|открыть))?|как (?:найти|открыть)) |(?:дай|пришли) (?:ссылку на )?)?"
    r"калькулятор (?:стипендии|расчет[а-яё]* стипендии)|"
    r"(?:как|где) (?:рассчитать|посчитать|прикинуть) (?:свою )?стипендию"
    r")(?: профкома)?(?: (?:в )?мгту(?: им\.? г\.?\s*и\.? носова)?)?",
    re.I,
)
NAVIGATION_TOPIC = re.compile(r"\b(?:практик\w*|практической|портал\w*|расписани\w*|аудитори\w*|кабинет\w*)\b", re.I)


def render_reply(question, result, source_buttons):
    action = STIPEND_CALCULATOR if result.get("status") == "answered" and STIPEND_TOPIC.search(question) else None
    source_limit = result.get("source_limit", 2)
    if not source_buttons and not action:
        return format_generation_result(result, max_sources=source_limit)
    reply = format_source_reply(result, max_sources=source_limit, action=action)
    return reply.plain_text if isinstance(reply, VkSourceReply) and not source_buttons else reply


def make_answerer(top_k=5, cache_ttl=0, *, source_buttons=False):
    from hybrid_search import initialize_hybrid, hybrid_search
    from generation import generate_answer
    from llm import check_ollama
    check_ollama()
    model, index, chunks, lexical_index = initialize_hybrid()
    cache = AnswerCache(ttl=cache_ttl)
    staff = build_staff_directory(chunks)
    clubs = build_club_directory(chunks)
    academic = build_academic_catalog(chunks)

    def answer(question):
        question = normalize_short_query(question)
        if clarification := numeric_request_clarification(question):
            return clarification
        if CALCULATOR_REQUEST.fullmatch(" ".join(question.split()).strip(" ?!.,")):
            return render_reply(question, {
                "status": "answered",
                "raw_answer": "Ориентировочную сумму можно посмотреть в калькуляторе профкома МГТУ.",
                "sources": [],
            }, source_buttons)
        cached = cache.get(question)
        if cached is not None:
            logger.info("Повторный вопрос обработан из кэша", extra={"stage": "cache_hit"})
            return cached
        club = answer_club_question(question, clubs)
        if club is not None:
            return render_reply(question, club, source_buttons)
        structure = answer_academic_catalog(question, academic)
        if structure is not None:
            return render_reply(question, structure, source_buttons)
        identity = answer_staff_identity(question, staff)
        if identity is not None:
            return render_reply(question, identity, source_buttons)
        certificates = certificate_overview(question, chunks)
        if certificates is not None:
            return render_reply(question, certificates, source_buttons)
        directory_reply = department_address_result(question, chunks)
        if directory_reply is not None:
            logger.info("Адрес обработан по карточкам кафедр", extra={
                "stage": "direct", "answer_status": directory_reply["status"],
            })
            return render_reply(question, directory_reply, source_buttons)
        dormitories = answer_dormitory_catalog(question, chunks)
        if dormitories is not None:
            return render_reply(question, dormitories, source_buttons)
        if is_dormitory_query(question):
            from generation import check_dormitory_services

            result = check_contact_question(question, chunks) or check_dormitory_services(question, chunks)
        elif STIPEND_TOPIC.search(question):
            from generation import check_scholarship_amount

            result = check_scholarship_amount(question, chunks)
        elif NAVIGATION_TOPIC.search(question):
            from generation import check_student_navigation

            result = check_student_navigation(question, chunks)
        else:
            result = None
        if result is not None:
            logger.info("Ответ найден в справочных записях", extra={
                "stage": "direct", "answer_status": result["status"],
            })
            return render_reply(question, result, source_buttons)
        started = time.perf_counter()
        found = hybrid_search(question, model, index, chunks, lexical_index, top_k=top_k)
        logger.info("Поиск завершён", extra={"stage": "retrieval", "duration_ms": (time.perf_counter() - started) * 1000, "chunk_count": len(found)})
        started = time.perf_counter()
        result = generate_answer(question, found)
        logger.info("Генератор завершил обработку", extra={"stage": "generation", "duration_ms": (time.perf_counter() - started) * 1000, "answer_status": result.get("status")})
        rendered = render_reply(question, result, source_buttons)
        # Кэш привязан к загруженной базе и хранит только подтверждённые ответы.
        if result.get("status") == "answered" and result.get("cacheable") and rendered:
            cache.put(question, rendered)
        return rendered
    return answer


class AnswerCache:
    """Короткоживущий кэш точных вопросов в памяти одного процесса."""

    def __init__(self, ttl=0, capacity=64, clock=time.monotonic):
        self.ttl = ttl
        self.capacity = capacity
        self.clock = clock
        self.entries = OrderedDict()

    def get(self, question):
        entry = self.entries.get(question)
        if entry is None:
            return None
        expires, value = entry
        if expires <= self.clock():
            del self.entries[question]
            return None
        self.entries.move_to_end(question)
        return value

    def put(self, question, value):
        if self.ttl <= 0 or self.capacity <= 0:
            return
        self.entries[question] = (self.clock() + self.ttl, value)
        self.entries.move_to_end(question)
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)


class StageFormatter(logging.Formatter):
    def format(self, record):
        line = super().format(record)
        trace = request_id.get()
        fields = [f"request_id={trace}"] if trace else []
        for name in ("stage", "incoming_id", "outgoing_id", "chunk_count", "answer_status"):
            if hasattr(record, name):
                fields.append(f"{name}={getattr(record, name)}")
        if hasattr(record, "duration_ms"):
            fields.append(f"duration_ms={record.duration_ms:.2f}")
        return line + (" [" + " ".join(fields) + "]" if fields else "")


def configure_logging(log_path=None):
    """Записывает технические этапы VK в ограниченный по размеру журнал."""
    logging.basicConfig(level=logging.INFO)
    root = logging.getLogger()
    formatter = StageFormatter("%(asctime)s %(levelname)s %(message)s")
    log_path = (Path(log_path).resolve() if log_path is not None else
                Path(__file__).resolve().parent / "logs" / "vk-bot.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    for handler in root.handlers:
        handler.setFormatter(formatter)
        if isinstance(handler, RotatingFileHandler) and Path(handler.baseFilename) == log_path:
            return
    file_handler = RotatingFileHandler(
        log_path, maxBytes=1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    # В файл идут только структурированные этапы без текста сообщений и трассировок.
    file_handler.addFilter(
        lambda record: record.name in {"bot", "generation"}
        and hasattr(record, "stage")
        and not record.exc_info
    )
    root.addHandler(file_handler)


def process_vk_message(message, answerer, send, delivered, *, dialogue=None, feedback=None):
    """Обработать событие один раз. send возвращает ID отправленного ответа."""
    if message.get("out"):
        return False
    incoming_id = message.get("id") or message.get("conversation_message_id")
    identity_kind = "conversation" if message.get("conversation_message_id") else "message"
    identity_id = message.get("conversation_message_id") or message.get("id")
    key = (message["peer_id"], identity_kind, identity_id)
    if incoming_id and key in delivered:
        logger.info("Повторное событие VK пропущено", extra={"stage": "duplicate", "incoming_id": incoming_id})
        return False
    trace_token = request_id.set(uuid4().hex[:12])
    try:
        started = time.perf_counter()
        logger.info("Получено событие message_new", extra={"stage": "received", "incoming_id": incoming_id})
        question = message.get("text")
        dialogue_key = (message["peer_id"], message.get("from_id") or message["peer_id"])
        clarification = None
        pending = None
        feedback_reply = feedback.receive(dialogue_key, question, message.get("payload")) if feedback else None
        social_reply = feedback_reply or thanks_reply(question)
        if dialogue is not None and social_reply is None:
            question, clarification, pending = dialogue.resolve(dialogue_key, question)
        reply = social_reply or clarification or handle_message(question, answerer, include_buttons=True)
        keyboard = reply.keyboard if isinstance(reply, VkSourceReply) else None
        answer = reply.text if isinstance(reply, VkSourceReply) else reply
        ticket = None
        if feedback and not (social_reply or clarification or pending) and answer not in {WELCOME, UNAVAILABLE}:
            ticket, keyboard = feedback.prepare(keyboard)
            if ticket:
                answer += "\n\nПомогло?"
        parts = split_vk_message(answer)

        def send_part(part, **kwargs):
            send_started = time.perf_counter()
            outgoing_id = send(message["peer_id"], part, **kwargs)
            logger.info(
                "Ответ принят VK",
                extra={"stage": "sent", "incoming_id": incoming_id, "outgoing_id": outgoing_id,
                       "duration_ms": (time.perf_counter() - send_started) * 1000},
            )

        for i, part in enumerate(parts):
            if not keyboard or i != len(parts) - 1:
                send_part(part)
                continue
            try:
                send_part(part, keyboard=keyboard)
                if ticket:
                    feedback.sent(dialogue_key, ticket)
            except Exception as error:
                if not vk_rejected_keyboard(error):
                    raise
                logger.warning("VK отклонил кнопки, отправляем ссылки текстом",
                               extra={"stage": "keyboard_fallback", "incoming_id": incoming_id})
                fallback_part = part.removesuffix("\n\nПомогло?") if ticket else part
                if ticket and fallback_part == "Помогло?":
                    fallback_part = ""
                footer = reply.source_footer if isinstance(reply, VkSourceReply) else ""
                for fallback in split_vk_message(fallback_part + footer):
                    send_part(fallback)
        if dialogue is not None and social_reply is None:
            dialogue.remember(dialogue_key, pending)
        if incoming_id:
            delivered[key] = True
            while len(delivered) > 512:
                delivered.popitem(last=False)
        logger.info("Обработка сообщения завершена", extra={
            "stage": "completed", "incoming_id": incoming_id,
            "duration_ms": (time.perf_counter() - started) * 1000,
        })
        return True
    finally:
        request_id.reset(trace_token)

def handle_message(text, answerer, *, include_buttons=False):
    question = (text or "").strip()
    if not question or question.lower() in {"/start", "начать", "привет", "/help"}:
        return WELCOME
    if reply := thanks_reply(question):
        return reply
    try:
        answer = answerer(question)
        if isinstance(answer, VkSourceReply):
            return answer if include_buttons else (answer.plain_text or UNAVAILABLE)
        return clean_vk_text(answer) or UNAVAILABLE
    except Exception:
        logger.exception("Ошибка обработки запроса")
        return UNAVAILABLE

def vk_rejected_keyboard(error):
    # VK API: invalid keyboard or bot keyboard feature unavailable.
    return getattr(error, "code", None) in (911, 912)


def run_bot(config, answerer):
    import vk_api
    from vk_api.bot_longpoll import VkBotLongPoll, VkBotEventType
    from vk_api.utils import get_random_id
    session = vk_api.VkApi(token=config.vk_token)
    vk = session.get_api()
    delivered = OrderedDict()
    dialogue = Dialogue()
    feedback = VkFeedback()

    def send(peer_id, text, *, keyboard=None):
        # Один random_id на все попытки отправки одной части.
        payload = {"peer_id": peer_id, "random_id": get_random_id(), "message": text}
        if keyboard:
            payload["keyboard"] = keyboard
        for attempt in range(3):
            try:
                return vk.messages.send(**payload)
            except Exception as error:
                if attempt == 2 or (keyboard and vk_rejected_keyboard(error)):
                    raise
                logger.warning("Отправка VK не подтверждена, повторяем", extra={"stage": "send_retry"})
                time.sleep(attempt + 1)
    while True:
        try:
            longpoll = VkBotLongPoll(session, config.vk_group_id)
            logger.info("Слушатель VK готов", extra={"stage": "listening"})
            for event in longpoll.listen():
                if event.type != VkBotEventType.MESSAGE_NEW:
                    continue
                process_vk_message(event.object.message, answerer, send, delivered, dialogue=dialogue, feedback=feedback)
        except Exception:
            logger.exception("Ошибка VK API; повтор через 5 секунд")
            time.sleep(5)
