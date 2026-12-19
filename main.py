"""Точка входа VK-ассистента."""
import logging
from config import load_config
from bot import make_answerer, run_bot, StageFormatter

def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    for handler in logging.getLogger().handlers:
        handler.setFormatter(StageFormatter("%(asctime)s %(levelname)s %(message)s"))
    try:
        config = load_config()
        answerer = make_answerer(config.top_k, cache_ttl=config.answer_cache_ttl, source_buttons=True)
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
