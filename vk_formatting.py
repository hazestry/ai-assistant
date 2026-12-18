"""Оформление ответа для сообщений VK без изменения фактов."""

import re


def clean_vk_text(text):
    text = str(text).strip()
    # Markdown-ссылки с одним уровнем скобок внутри URL.
    url = r"https?://(?:[^\s()<>]|\([^\s()<>]*\))+"
    text = re.sub(r"\[([^\]\n]+)\]\((" + url + r")\)",
                  lambda m: m[2] if m[1] == m[2] else f"{m[1]}\n{m[2]}", text)
    text = re.sub(r"\[(https?://[^\]\s]+)\]", r"\1", text)
    text = re.sub(r"<(https?://[^<>\s]+)>", r"\1", text)
    text = re.sub(r"\*\*([^\n]+?)\*\*", r"\1", text)
    return text.strip()


def format_generation_result(result, max_sources=2):
    sources = result.get("sources") or []
    raw = result.get("raw_answer")
    answer = result.get("answer", "") if raw is None else raw
    if sources and raw is None:
        # Генераторы старого интерфейса уже дописывают этот раздел к answer.
        answer = re.split(r"\n\s*Источники\s*:\s*\n", answer, maxsplit=1)[0]
    answer = clean_vk_text(answer)
    if not answer:
        return ""
    links_in_answer = set(re.findall(r"https?://[^\s<>\[\]]+", answer))
    seen = {link.rstrip(".,;!?") for link in links_in_answer}
    cited_sources = [source for source in sources if str(source.get("source", "")).strip() in seen]
    if cited_sources:
        # Если ответ уже содержит ссылку из метаданных, не дописывать
        # прочие найденные страницы, на которые сам ответ не ссылается.
        sources = cited_sources
    displayed = []
    for source in sources:
        link = str(source.get("source", "")).strip()
        if not re.fullmatch(r"https?://[^\s<>\[\]]+", link) or link in seen:
            continue
        seen.add(link)
        if len(displayed) < max_sources:
            title = clean_vk_text(source.get("title") or "Источник")
            displayed.append(f"• {title}\n{link}")
    if displayed:
        answer += "\n\nИсточники\n" + "\n".join(displayed)
    return answer


def split_vk_message(text, limit=4000):
    """Делить по границам строк или слов, сохраняя URL целиком."""
    if limit < 1:
        raise ValueError("Длина части должна быть положительной")
    parts = []
    while len(text) > limit:
        boundary = text.rfind("\n", 0, limit + 1) + 1
        if not boundary:
            boundary = text.rfind(" ", 0, limit + 1) + 1
        boundary = min(boundary or limit, limit)
        for match in re.finditer(r"https?://\S+", text):
            if match.start() < boundary < match.end():
                boundary = match.start()
                if not boundary:
                    raise ValueError("Одна ссылка превышает размер сообщения VK")
                break
            if match.start() >= boundary:
                break
        parts.append(text[:boundary])
        text = text[boundary:]
    if text:
        parts.append(text)
    return parts
