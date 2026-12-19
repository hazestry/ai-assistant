
import os
import requests

from dotenv import load_dotenv

load_dotenv()

OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434"
).rstrip("/")

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen2.5:3b"
)

OLLAMA_TIMEOUT = int(
    os.getenv("OLLAMA_TIMEOUT", "180")
)

OLLAMA_TEMPERATURE = float(
    os.getenv("OLLAMA_TEMPERATURE", "0.1")
)

OLLAMA_NUM_PREDICT = int(
    os.getenv("OLLAMA_NUM_PREDICT", "500")
)

OLLAMA_NUM_CTX = int(
    os.getenv("OLLAMA_NUM_CTX", "4096")
)


class LLMError(Exception):
    """Ошибка взаимодействия с языковой моделью."""


def check_ollama():
    """
    Проверяет доступность Ollama и наличие нужной модели.
    Возвращает True при успешной проверке.
    """
    try:
        response = requests.get(
            f"{OLLAMA_BASE_URL}/api/tags",
            timeout=10
        )
        response.raise_for_status()

        data = response.json()
        models = data.get("models", [])

        available_models = [
            model.get("name", "")
            for model in models
        ]

        if not any(
            name == OLLAMA_MODEL
            or name.startswith(OLLAMA_MODEL + ":")
            for name in available_models
        ):
            raise LLMError(
                f"Модель {OLLAMA_MODEL} не найдена. "
                f"Сначала выполните: ollama pull {OLLAMA_MODEL}"
            )

        return True

    except requests.RequestException as exc:
        raise LLMError(
            "Не удалось подключиться к Ollama. "
            "Проверьте, запущена ли программа Ollama."
        ) from exc


def generate_text(system_prompt: str, user_prompt: str) -> str:
    """
    Отправляет системный и пользовательский промпты в Ollama
    и возвращает текст ответа модели.
    """
    if not system_prompt.strip():
        raise ValueError("Системный промпт не должен быть пустым.")

    if not user_prompt.strip():
        raise ValueError("Пользовательский запрос не должен быть пустым.")

    payload = {
        "model": OLLAMA_MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "stream": False,
        "options": {
            "temperature": OLLAMA_TEMPERATURE,
            "num_predict": OLLAMA_NUM_PREDICT,
            "num_ctx": OLLAMA_NUM_CTX
        }
    }

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=OLLAMA_TIMEOUT
        )
        response.raise_for_status()

        data = response.json()

        answer = (
            data.get("message", {})
            .get("content", "")
            .strip()
        )

        if not answer:
            raise LLMError(
                "Модель вернула пустой ответ."
            )

        return answer

    except requests.Timeout as exc:
        raise LLMError(
            "Модель не успела сформировать ответ."
        ) from exc

    except requests.RequestException as exc:
        raise LLMError(
            "Ошибка при обращении к языковой модели."
        ) from exc

    except (ValueError, KeyError) as exc:
        raise LLMError(
            "Не удалось обработать ответ языковой модели."
        ) from exc
