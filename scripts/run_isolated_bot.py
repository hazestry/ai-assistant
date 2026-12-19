"""Запуск VK-бота с отдельной копией генерации из origin/neanya."""

import argparse
import logging
import os
from pathlib import Path
import subprocess
import sys
import tempfile


PROJECT = Path(__file__).resolve().parents[1]


def prepare_generation():
    ref = os.getenv("GENERATION_REF", "origin/neanya")
    revision = subprocess.check_output(
        ["git", "rev-parse", "--verify", ref + "^{commit}"], cwd=PROJECT
    ).decode("ascii").strip()
    cache = Path(os.getenv("ISOLATED_CACHE_DIR", str(Path(tempfile.gettempdir()) / "404-isolated")))
    destination = cache / revision
    for name in ("generation.py", "llm.py", "prompts/system_prompt.txt"):
        content = subprocess.check_output(
            ["git", "show", f"{revision}:{name}"], cwd=PROJECT
        )
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
    return destination, revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Проверить подготовку без запуска бота")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.chdir(PROJECT)
    sys.path.insert(0, str(PROJECT))
    from dotenv import load_dotenv

    load_dotenv(PROJECT / ".env", override=False)
    isolated, revision = prepare_generation()
    sys.path.insert(0, str(isolated))
    # setup Codespaces предварительно сохраняет модель в свой кэш.
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    import vector_store
    import faiss
    import numpy as np

    # Python работает с кириллицей в путях, нативный файловый API FAISS
    # на этой установке Windows завершался ошибкой.
    def save_index(index):
        vector_store.INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        vector_store.INDEX_PATH.write_bytes(faiss.serialize_index(index).tobytes())
        vector_store.HASH_PATH.write_text(vector_store.get_chunks_hash(), encoding="utf-8")

    def load_index():
        data = np.frombuffer(vector_store.INDEX_PATH.read_bytes(), dtype="uint8").copy()
        return faiss.deserialize_index(data)

    vector_store.INDEX_PATH = isolated / "index" / "index.faiss"
    vector_store.HASH_PATH = isolated / "index" / "chunks_hash.txt"
    vector_store.save_index = save_index
    vector_store.load_index = load_index

    from config import load_config
    from bot import make_answerer, run_bot, StageFormatter
    for handler in logging.getLogger().handlers:
        handler.setFormatter(StageFormatter("%(asctime)s %(levelname)s %(message)s"))
    import generation
    import llm

    config = load_config()
    if Path(generation.__file__).parent != isolated or Path(llm.__file__).parent != isolated:
        raise RuntimeError("Подключена другая копия генератора. Запуск остановлен.")
    logging.info("Генерация из отдельной копии, коммит %s", revision[:12])
    if args.check:
        logging.info("Файлы, импорты и конфигурация проверены. Бот не запущен.")
        return 0
    logging.info("Подготовка поиска и проверка Ollama. Дождитесь сообщения «Слушатель VK готов».")
    answerer = make_answerer(config.top_k, cache_ttl=config.answer_cache_ttl, source_buttons=True)
    logging.info("Запуск без таймера. Для остановки нажмите Ctrl+C.")
    run_bot(config, answerer)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nБот остановлен.")
    except Exception:
        logging.exception("Не удалось запустить бота")
        raise SystemExit(1)
