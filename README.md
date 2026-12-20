# 404 boys not found

Учебный ИИ-ассистент студента МГТУ им. Г. И. Носова в сообщениях ВКонтакте. Не является официальным сервисом университета.

## Состояние проекта

В main объединены база знаний (498 фрагментов), benchmark (100 сценариев), гибридный поиск и каркас VK-бота. Модуль генерации находится в ветке neanya и пока не объединён. Полный запуск main.py до интеграции генерации не поддерживается.

## Архитектура

VK Long Poll → обработка вопроса → гибридный поиск (FAISS + BM25 + RRF) → генерация ответа по найденным материалам через локальную Ollama → VK.

Поиск использует paraphrase-multilingual-MiniLM-L12-v2, top_k=5. Планируемая модель генерации — Qwen2.5:3b. Порог семантической релевантности 0.35 применяется один раз на этапе подготовки контекста.

## Подготовка на Windows

Требуются Git, Python 3.12 и Ollama. Первичная загрузка моделей требует интернета.

```cmd
git clone https://github.com/hazestry/ai-assistant.git
cd ai-assistant
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m pip check
ollama pull qwen2.5:3b
ollama list
```

Создайте .env на основе .env.example, если файла ещё нет. Укажите действующий токен сообщества VK и его идентификатор. Не публикуйте .env и не добавляйте его в Git. Для существующей установки не перезаписывайте .env.

## Проверки до интеграции генерации

```cmd
.venv\Scripts\python.exe -m unittest test_bot -v
.venv\Scripts\python.exe validate_benchmark.py
```

Поисковый модуль можно проверять отдельно согласно руководству ниже. Для тестирования без объединения веток подготовлен `scripts/run_isolated_bot.py`, который подключает отдельную копию генерации. Один автоматический сценарий VK, поиск и Ollama проверен. Полная оценка качества остаётся незавершённой. После согласованной интеграции запуск основной сборки выполняется командой `.venv\Scripts\python.exe main.py`.

## Документация

Материалы участницы № 2 из [интеграционной ветки](https://github.com/hazestry/ai-assistant/tree/integration/verified-20261219):

- [Документация базы знаний: 555 чанков, источники и порядок обновления](https://github.com/hazestry/ai-assistant/blob/bad7108cf567e52537766c2099e13676728d102b/docs/knowledge_base.md)
- [Личный вклад Аглаи Маловой и история коммитов](https://github.com/hazestry/ai-assistant/blob/bad7108cf567e52537766c2099e13676728d102b/docs/participant2_contribution.md)
- [Независимая оценка ответов: разметка и пересчёт метрик](https://github.com/hazestry/ai-assistant/blob/bad7108cf567e52537766c2099e13676728d102b/evaluation/independent_generation/README.md)
- [Отчёт о проверке интеграционной сборки от 20 декабря](https://github.com/hazestry/ai-assistant/blob/bad7108cf567e52537766c2099e13676728d102b/docs/final_verification_20_12.md)

Документация ветки `main`:

- [Тестирование в Codespaces и инструкция для команды](docs/codespaces.md)
- [Подтверждённые результаты и оставшиеся задачи участницы №1](docs/participant1_status.md)
- [Образ ассистента](docs/assistant_persona.md)
- [Системная инструкция](prompts/system_prompt.txt)
- [Руководство по поиску](docs/retrieval_guide.md)
- [Архитектура поиска](docs/retrieval_architecture.md)
- [Анализ ошибок поиска](docs/retrieval_error_analysis.md)
- [Использование ИИ при разработке поиска](docs/retrieval_ai_usage.md)

## Команда

- Участница № 1: VK-бот и интеграция.
- **Аглая Малова, участница № 2:** база знаний и чанки, 25 тестовых сценариев, независимая оценка ответов и исправления бота по итогам тестирования.
- Участница № 3: поиск.
- Участница № 4: генерация ответов.
