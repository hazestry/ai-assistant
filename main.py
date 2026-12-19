"""Точка входа VK-ассистента."""
import logging
import time
from config import load_config
from bot import configure_logging, make_answerer, run_bot
from llm import LLMError, warm_ollama

def main():
    try:
        configure_logging()
        config = load_config()
        answerer = make_answerer(config.top_k, cache_ttl=config.answer_cache_ttl, source_buttons=True)
    except Exception:
        logging.exception("Не удалось запустить RAG. Проверьте модули, настройки и Ollama.")
        return 1
    logger = logging.getLogger("bot")
    started = time.perf_counter()
    try:
        if warm_ollama():
            logger.info("Модель Ollama прогрета", extra={
                "stage": "model_warmup",
                "duration_ms": (time.perf_counter() - started) * 1000,
            })
    except LLMError:
        logger.warning("Прогрев Ollama не удался, запуск продолжается", extra={"stage": "model_warmup_failed"})
    try:
        run_bot(config, answerer)
    except KeyboardInterrupt:
        logging.info("Бот остановлен")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
