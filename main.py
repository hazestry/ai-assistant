
import os

import vk_api
from dotenv import load_dotenv
from vk_api.bot_longpoll import VkBotLongPoll, VkBotEventType
from vk_api.utils import get_random_id
from retrieval import search
from generation import generate_answer, GenerationError
from llm import check_ollama, LLMError

# Загружаем настройки из файла .env
load_dotenv()

VK_TOKEN = os.getenv("VK_TOKEN")
VK_GROUP_ID = int(os.getenv("VK_GROUP_ID", "0"))

if not VK_TOKEN or not VK_GROUP_ID:
    raise ValueError("Проверь настройки в файле .env")

# Подключаемся к VK API
vk_session = vk_api.VkApi(token=VK_TOKEN)
vk = vk_session.get_api()
longpoll = VkBotLongPoll(vk_session, VK_GROUP_ID)

print("Бот 404 запущен и ожидает сообщения!")


# Обрабатываем входящие сообщения
for event in longpoll.listen():
    if event.type == VkBotEventType.MESSAGE_NEW:
        message = event.object.message
        peer_id = message["peer_id"]
        text = message.get("text", "").strip()

        print(f"Получено сообщение: {text}")

        if not text:
            continue

        try:
            # 1. Ищем подходящие фрагменты в базе знаний
            retrieved_chunks = search(
                query=text,
                model=model,
                index=index,
                chunks=chunks,
                top_k=5
            )

            # 2. Формируем ответ с помощью Qwen
            result = generate_answer(
                question=text,
                retrieved_chunks=retrieved_chunks
            )

            answer = result["answer"]

            print("Статус:", result["status"])

        except GenerationError as exc:
            print(f"Ошибка генерации: {exc}")

            answer = (
                "Не удалось сформировать ответ. "
                "Попробуйте повторить вопрос немного позже."
            )

        except Exception as exc:
            print(f"Ошибка обработки сообщения: {exc}")

            answer = (
                "При обработке вопроса произошла ошибка. "
                "Попробуйте ещё раз позже."
            )

        # 3. Отправляем ответ студенту
        vk.messages.send(
            peer_id=peer_id,
            random_id=get_random_id(),
            message=answer
        )
