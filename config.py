"""Настройки VK-бота."""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

@dataclass(frozen=True)
class Config:
    vk_token: str
    vk_group_id: int
    top_k: int

def load_config():
    load_dotenv()
    token = os.getenv("VK_TOKEN", "").strip()
    try:
        group_id = int(os.getenv("VK_GROUP_ID", "0"))
        top_k = int(os.getenv("TOP_K", "5"))
    except ValueError as exc:
        raise ValueError("VK_GROUP_ID и TOP_K должны быть целыми числами") from exc
    if not token or group_id <= 0 or top_k <= 0:
        raise ValueError("Проверьте VK_TOKEN, VK_GROUP_ID и TOP_K в .env")
    return Config(token, group_id, top_k)
