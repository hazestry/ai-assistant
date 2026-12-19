"""Оформление ответа для сообщений VK без изменения фактов."""

import json
import re
from dataclasses import dataclass
from urllib.parse import urlsplit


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


@dataclass(frozen=True)
class VkSourceReply:
    text: str
    keyboard: str
    source_footer: str
    plain_text: str


URL_TOKEN = re.compile(r"https?://[^\s<>\[\]]+")


def safe_source_url(value):
    link = str(value or "").strip()
    if not URL_TOKEN.fullmatch(link) or any(
        ord(char) < 33 or ord(char) == 127 or char in '\"\\' for char in link
    ):
        return None
    try:
        parts = urlsplit(link)
        if not parts.hostname or parts.username is not None or parts.password is not None:
            return None
    except ValueError:
        return None
    if parts.hostname.casefold() in {"chatgpt.com", "www.chatgpt.com"} and parts.path.startswith("/library"):
        return None
    return link


def format_source_reply(result, max_sources=2, *, action=None):
    """Turn public web links from source metadata into inline VK buttons."""
    metadata = result.get("sources") or ()
    action_label, action_link = action or ("", "")
    action_link = safe_source_url(action_link)

    def is_action_link(link):
        return bool(action_link and link.split("://", 1)[-1].rstrip("/") ==
                    action_link.split("://", 1)[-1].rstrip("/"))

    public_sources = [item for item in metadata if safe_source_url(item.get("source"))
                      and not is_action_link(item["source"])]
    plain_result = dict(result, sources=public_sources)
    raw = result.get("raw_answer")
    if raw is None:
        raw = result.get("answer") or ""
        if metadata:
            raw = re.split(r"\n\s*Источники\s*:\s*\n", raw, maxsplit=1)[0]
        plain_result["raw_answer"] = raw
    plain_text = format_generation_result(plain_result, max_sources=max_sources)
    if result.get("status") != "answered":
        return plain_text

    answer = clean_vk_text(raw)
    if not answer:
        return plain_text

    in_text = {m.group().rstrip(".,;!?") for m in URL_TOKEN.finditer(answer)}
    sources = {}
    for item in public_sources:
        link = safe_source_url(item.get("source"))
        sources.setdefault(link, clean_vk_text(item.get("title") or ""))
    cited = [link for link in sources if link in in_text]
    links = (cited or list(sources))[:max(0, max_sources)]
    if not links and not action_link:
        return plain_text

    labels = {}
    used_texts = set()
    for number, link in enumerate(links, 1):
        title = " ".join(sources[link].split())
        prefix = "Источник: "
        if len(title) > 40 - len(prefix):
            title = title[:40 - len(prefix) - 1].rstrip() + "…"
        label = prefix + title if title else f"Источник {number}"
        if label in used_texts:
            label = f"Источник {number}"
        labels[link] = label
        used_texts.add(label)

    def replace_url(match):
        full = match.group()
        link = full.rstrip(".,;!?")
        if is_action_link(link):
            return f"«{action_label}»" + full[len(link):]
        if link not in labels:
            return full
        return f"«{labels[link]}»" + full[len(link):]

    answer = URL_TOKEN.sub(replace_url, answer)
    buttons = [[{"action": {"type": "open_link", "label": labels[link], "link": link}}]
               for link in links]
    footer = ("\n\nИсточники\n" + "\n".join(f"• {labels[link]}\n{link}" for link in links)) if links else ""
    if action_link:
        buttons.append([{"action": {"type": "open_link", "label": action_label, "link": action_link}}])
        action_footer = f"\n\n{action_label} на сайте профкома:\n{action_link}"
        footer += action_footer
        plain_text = URL_TOKEN.sub(
            lambda match: action_link + match.group()[len(match.group().rstrip(".,;!?")):]
            if is_action_link(match.group().rstrip(".,;!?")) else match.group(),
            plain_text,
        )
        if action_link not in plain_text:
            plain_text += action_footer
    return VkSourceReply(
        answer, json.dumps({"inline": True, "buttons": buttons}, ensure_ascii=False),
        footer, plain_text,
    )


def format_generation_result(result, max_sources=2):
    sources = result.get("sources") or []
    raw = result.get("raw_answer")
    answer = (result.get("answer") or "") if raw is None else raw
    if result.get("status") not in (None, "answered"):
        # Legacy generators may leave a footer or an inline URL on refusals.
        answer = re.split(
            r"(?im)^[ \t]*(?:\*\*)?источники?\s*:?(?:\*\*)?[ \t]*(?:\n|$)",
            answer, maxsplit=1,
        )[0]
        answer = URL_TOKEN.sub("", clean_vk_text(answer))
        return "\n".join(line.rstrip() for line in answer.splitlines()).strip()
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
