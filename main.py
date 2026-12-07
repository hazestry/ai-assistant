
import os

import vk_api
from dotenv import load_dotenv
from vk_api.bot_longpoll import VkBotLongPoll, VkBotEventType
from vk_api.utils import get_random_id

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
        text = message.get("text", "")

        print(f"Получено сообщение: {text}")

        vk.messages.send(
            peer_id=peer_id,
            random_id=get_random_id(),
            message=f"Привет! Я 404 🤖\nСообщение получено: {text}"
        )
