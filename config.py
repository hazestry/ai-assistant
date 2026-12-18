"""Настройки VK-бота."""
import os
from dataclasses import dataclass
from dotenv import load_dotenv

@dataclass(frozen=True)
class Config:
    vk_token: str
    vk_group_id: int
    top_k: int
    answer_cache_ttl: int = 0

def load_config():
    load_dotenv()
    token = os.getenv("VK_TOKEN", "").strip()
    try:
        group_id = int(os.getenv("VK_GROUP_ID", "0"))
        top_k = int(os.getenv("TOP_K", "5"))
        cache_ttl = int(os.getenv("ANSWER_CACHE_TTL", "0"))
    except ValueError as exc:
        raise ValueError("VK_GROUP_ID, TOP_K и ANSWER_CACHE_TTL должны быть целыми числами") from exc
    if cache_ttl < 0:
        raise ValueError("ANSWER_CACHE_TTL должен быть неотрицательным")
    if not token or group_id <= 0 or top_k <= 0:
        raise ValueError("Проверьте VK_TOKEN, VK_GROUP_ID и TOP_K в .env")
    return Config(token, group_id, top_k, cache_ttl)
