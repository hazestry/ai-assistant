"""Точка входа VK-ассистента."""
import logging
from config import load_config
from bot import configure_logging, make_answerer, run_bot

def main():
    try:
        configure_logging()
        config = load_config()
        answerer = make_answerer(config.top_k, cache_ttl=config.answer_cache_ttl)
    except Exception:
        logging.exception("Не удалось запустить RAG. Проверьте модули, настройки и Ollama.")
        return 1
    try:
        run_bot(config, answerer)
    except KeyboardInterrupt:
        logging.info("Бот остановлен")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
