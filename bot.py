"""Обработка сообщений VK и вызов RAG."""
import logging
import time

logger = logging.getLogger(__name__)
WELCOME = ("Привет! Я 404 — справочный ассистент МГТУ им. Г. И. Носова. "
           "Задайте вопрос об университете.")
UNAVAILABLE = "Сервис временно недоступен. Попробуйте позже."

def make_answerer(top_k=5):
    from hybrid_search import initialize_hybrid, hybrid_search
    from generation import generate_answer
    from llm import check_ollama
    check_ollama()
    model, index, chunks, lexical_index = initialize_hybrid()

    def answer(question):
        found = hybrid_search(question, model, index, chunks, lexical_index, top_k=top_k)
        result = generate_answer(question, found)
        return result["answer"]
    return answer

def handle_message(text, answerer):
    question = (text or "").strip()
    if not question or question.lower() in {"/start", "начать", "привет", "/help"}:
        return WELCOME
    try:
        answer = answerer(question)
        return answer.strip() or UNAVAILABLE
    except Exception:
        logger.exception("Ошибка обработки запроса")
        return UNAVAILABLE

def run_bot(config, answerer):
    import vk_api
    from vk_api.bot_longpoll import VkBotLongPoll, VkBotEventType
    from vk_api.utils import get_random_id
    session = vk_api.VkApi(token=config.vk_token)
    vk = session.get_api()
    while True:
        try:
            longpoll = VkBotLongPoll(session, config.vk_group_id)
            for event in longpoll.listen():
                if event.type != VkBotEventType.MESSAGE_NEW:
                    continue
                message = event.object.message
                if message.get("out"):
                    continue
                answer = handle_message(message.get("text"), answerer)
                for start in range(0, len(answer), 4000):
                    vk.messages.send(peer_id=message["peer_id"],
                                     random_id=get_random_id(),
                                     message=answer[start:start + 4000])
        except Exception:
            logger.exception("Ошибка VK API; повтор через 5 секунд")
            time.sleep(5)
