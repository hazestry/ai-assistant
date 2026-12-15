"""Подготовить JSONL для семантического поиска по базе знаний МГТУ."""

from __future__ import annotations

import argparse
import html
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer

MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
DEFAULT_INPUT = Path("data/knowledge_base/NMSTU_knowledge_base.md")
DEFAULT_OUTPUT = Path("data/knowledge_base/chunks.jsonl")
# Ссылки на версии исходников для записей без отдельной ссылки на публикацию.
GIT_URL = "https://github.com/hazestry/ai-assistant/blob/83a064866e61830fb3422fc64506036cad0895dd/data/knowledge_base/NMSTU_knowledge_base.md"
P2_URL = "https://chatgpt.com/library?file_id=libfile_2f70db328b8081919569b9fa34981804&account_id=personal"
P4_URL = "https://chatgpt.com/library?file_id=libfile_81e732029bb88191a47e27bd39678afe&account_id=personal"
P4_LIBRARY = "https://www.magtu.ru/sveden/struct/strukturnye-podrazdeleniya/sluzhby/uchebnye-sluzhby/bibliotechno-informatsionnyj-kompleks.html"
P4_DORMS = "https://www.magtu.ru/srednee-professionalnoe-obrazovanie/obshchezhitiya-mgtu.html"
P4_ORGS = "https://www.magtu.ru/vneuchebnaya-deyatelnost/studencheskie-organizatsii.html"
MAX_TOKENS = 128

HEADING = re.compile(r"^(#{1,6})\s+(.+)$")
NUMBERED = re.compile(r"^(\d+(?:\.\d+)+)\.?\s+(.+)$")
MD_LINK = re.compile(r"(!?)\[([^\[\]\n]*)\]\(<?([^>\s)]+)>?\)")
URL = re.compile(r"https?://[^\s<>\])]+")
SOURCE_LINE = re.compile(r"^(?:источники?|официальные примеры)\s*:", re.I)
UPDATE_LINE = re.compile(r"^(?:обновлено|дата обновления источника|дата обновления)\s*:", re.I)
MONTHS = dict(zip("января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split(), range(1, 13)))
DATE_EXPRESSION = r"(?:\d{1,2}[./]\d{1,2}[./]\d{4}|\d{4}-\d{2}-\d{2}|\d{1,2}\s+(?:" + "|".join(MONTHS) + r")\s+\d{4})"


def parse_date(value):
    match = re.search(DATE_EXPRESSION, value, re.I)
    if not match:
        return None
    raw = match.group().lower()
    if " " in raw:
        day, month, year = raw.split()
        return date(int(year), MONTHS[month], int(day)).isoformat()
    if "-" in raw:
        return date.fromisoformat(raw).isoformat()
    day, month, year = re.split(r"[./]", raw)
    return date(int(year), int(month), int(day)).isoformat()


def strip_prefix(line):
    return re.sub(r"^\s*(?:>\s*|[-*+]\s+)", "", line).strip()


def clean(line, keep_link=False):
    def link_text(match):
        image, label, address = match.groups()
        if image or re.search(r"\.(?:png|jpe?g|gif|webp)(?:[?#]|$)", address, re.I) and re.fullmatch(r"[А-ЯЁа-яё-]+\s+[А-ЯЁ]\.\s*[А-ЯЁ]\.", label):
            return ""
        if label.startswith(("https://", "http://", "hhttps://")):
            return address
        if keep_link and address.startswith(("http://", "https://")):
            return f"{label} ({address})"
        return label

    line = MD_LINK.sub(link_text, line)
    line = re.sub(r"<((?:https?://|[^<>\s]+@)[^<>]+)>", r"\1", line)
    line = re.sub(r"<[^>]*>", "", line)
    line = re.sub(r"(?<!\w)\*([^*]+)\*(?!\w)", r"\1", line.replace("**", ""))
    line = line.replace("`", "").replace(r"\|", "|").replace(r"\_", "_")
    return " ".join(unicodedata.normalize("NFC", html.unescape(line)).split())


@dataclass
class Block:
    section: str
    title: str
    scope: tuple[str, ...]
    origin: str
    lines: list[str] = field(default_factory=list)


@dataclass
class Unit:
    text: str
    kind: str = "prose"
    scope: str = ""
    is_item: bool = False


def split_blocks(lines, origin):
    headings = {}
    blocks = []
    current = None
    for line in lines:
        match = HEADING.match(line)
        if match:
            hashes, heading = match.groups()
            level = len(hashes)
            heading = clean(heading)
            if heading.startswith(("http://", "https://")):
                if current is not None:
                    current.lines.append(heading)
                continue
            if heading.startswith("Источники к разделам") or heading.startswith("3.2.5."):
                headings = {n: v for n, v in headings.items() if n < level}
                current = None
                continue
            headings = {n: v for n, v in headings.items() if n < level}
            headings[level] = heading
            numbered = [(n, NUMBERED.match(v)) for n, v in headings.items() if NUMBERED.match(v)]
            if numbered:
                n, number = numbered[-1]
                current = Block(*number.groups(), tuple(v for k, v in headings.items() if k > n), origin)
                blocks.append(current)
            else:
                current = None
        elif current is not None:
            current.lines.append(line)
    return blocks


def p4_lines(text):
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    # Omit the photo gallery captions between the last service entry and its source.
    text = re.sub(r"(?ms)^Абонемент естественнонаучной и гуманитарной литер\.\.\.$.*?(?=^### https://)", "", text)
    text = re.sub(r"(?m)^(Арт-Платформа МГТУ им\. Г\.И\. Носова)$", r"### \1", text)
    text = re.sub(r"(?m)^(Общежитие № \d+[^\n]*|Стоимость проживания в общежитиях:|Стоимость дополнительных услуг[^\n]*:)$", r"#### \1", text)
    return text.splitlines()


def input_blocks(path):
    combined = path.read_text(encoding="utf-8-sig")
    parts = re.split(r"(?m)(?=^#{2,3} (?:2\.1|3\.1\.1|4\.1)\.\s)", combined)
    if len(parts) != 4:
        raise ValueError(f"{path}: ожидается сводная база с разделами 2.1, 3.1.1 и 4.1.")
    before, part2, part3, part4 = parts
    # В сводном файле 4.1 иногда размечен тем же уровнем, что и его подразделы.
    part4 = re.sub(r"(?m)^### (?=4\.1\.\s)", "## ", part4, count=1)
    return (
        split_blocks(before.splitlines(), GIT_URL)
        + split_blocks(part2.splitlines(), P2_URL)
        + split_blocks(part3.splitlines(), GIT_URL)
        + split_blocks(p4_lines(part4), P4_URL)
    )


def row_cells(line):
    return [clean(x) for x in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def table_rows(lines, section):
    headers = row_cells(lines[0])
    divider = row_cells(lines[1])
    assert len(headers) == len(divider) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in divider), lines[:2]
    for line in lines[2:]:
        cells = row_cells(line)
        assert len(cells) == len(headers), line
        data = "\n".join(f"{key}: {value}" for key, value in zip(headers, cells) if value and value not in {"—", "–", "-"})
        if section == "3.1.1":
            data = "Размер ГАС без уральского коэффициента.\n" + data
        elif section == "3.1.6":
            data = "По приказу МГТУ № 10-30/86 с 01.02.2026.\n" + data
        yield Unit(data, "table")


def html_rows(content):
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", content, re.S):
        cells = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, re.S)
        assert len(cells) == 2, row
        # The second cell repeats the full name and carries the role and contacts.
        labeled = re.sub(r'<a href="([^"]+)">\s*<br\s*/?>\s*</a>', r'<br />\1', cells[1])
        fields = [clean(piece) for piece in re.split(r"</(?:p|li)>|<br\s*/?>", labeled)]
        yield Unit("\n".join(x for x in fields if x), "table", "Состав подразделения")


def primary_source(block, source_lines, text):
    targets = list(dict.fromkeys(url for line in source_lines for url in URL.findall(line)))
    section = block.section
    if section == "3.1.5":
        priorities = []
        if re.search(r"ауд\. 2102|График приёма|22-53-34", text):
            priorities.append("74-profsoyuzy")
        if "Образовательный портал" in text:
            priorities.append("magtu_single_window")
        if "10-30/85" in text:
            priorities.append("10-30-85")
        if "срок рассмотрения" in text:
            priorities.append("18603-smk")
        for needle in priorities:
            if source := next((url for url in targets if needle in url), None):
                return source
    if section == "3.1.1" and "без уральского коэффициента" in text and "https://vk.ru/pkmagtu" in targets:
        return "https://vk.ru/pkmagtu"
    if section == "3.2.1" and "Курс практики для прикладной информатики" in text:
        return next((url for url in targets if "id=88331" in url), targets[0])
    if section == "3.2.3":
        if "ММК-Информсервис" in text:
            return next((url for url in targets if "kafedry-napravlenie-avtomatizirovannye-sistemy" in url), targets[0])
        if "металлургические предприятия" in text:
            return next((url for url in targets if "institut-metallurgii" in url), targets[0])
    if section == "3.2.2" and "колледж" in text.lower():
        return next((url for url in targets if re.search(r"kolledzh|prakticheskoj-podgotovki", url)), targets[0])
    if section == "1.3.3" and "\nЭтаж:" in text:
        return "http://campus.magtu.ru/img/map.jpg"
    if targets:
        return targets[0]
    if block.origin == P4_URL and block.scope:
        label = block.scope[0]
        if label == "Библиотечно-информационный комплекс":
            return P4_LIBRARY
        if label == "Студенческий городок и общежития":
            return P4_DORMS
        if label == "Доступ к образовательному порталу":
            return "https://newlms.magtu.ru/"
        if section == "4.2":
            return P4_ORGS
    return block.origin


def source_date(lines, inherited=None):
    for pattern in (
        r"(?:проверено|дата обращения)\s*:?\s*(" + DATE_EXPRESSION + ")",
        r"(?:дата обновления источника|дата обновления|обновлено|обновление)\s*:?\s*(" + DATE_EXPRESSION + ")",
    ):
        for line in lines:
            if match := re.search(pattern, line, re.I):
                return parse_date(match[1])
    return inherited


def block_units(block):
    units, sources, dates = [], [], []
    lines = block.lines
    context = ""
    i = 0
    if block.origin == P2_URL and not block.scope:
        return units, sources, dates
    while i < len(lines):
        line = lines[i]
        i += 1
        stripped = strip_prefix(line)
        for_type = stripped.replace("**", "")
        if not stripped or stripped in {"**", "---", "<!-- -->"}:
            continue
        if SOURCE_LINE.match(for_type):
            sources.append(stripped)
            continue
        if UPDATE_LINE.match(for_type):
            dates.append(stripped)
            continue
        if for_type.startswith(("Дата редакции разделов", "Сохранённое изображение схемы. Дата сохранения:")):
            continue
        if line.startswith("|"):
            table_lines = [line]
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(lines[i])
                i += 1
            rows = list(table_rows(table_lines, block.section))
            for row in rows:
                row.scope = context if block.section != "1.3.2" else ""
            units.extend(rows)
            continue
        if line.startswith("<table"):
            j = i
            while j < len(lines) and "</table>" not in lines[j]:
                j += 1
            assert j < len(lines)
            units.extend(html_rows("\n".join(lines[i - 1 : j + 1])))
            i = j + 1
            continue
        if block.origin == P4_URL and re.fullmatch(r"<?https?://[^<>\s]+>?", stripped):
            if block.scope and block.scope[0] == "Библиотечно-информационный комплекс" and not sources:
                sources.append(stripped)
            continue
        if block.origin == P4_URL and re.fullmatch(r"[А-ЯЁа-яё-]+\s+[А-ЯЁ]\.\s*[А-ЯЁ]\.", stripped):
            continue
        is_item = bool(re.match(r"^\s*(?:[-*+] |\d+[.)] )", line))
        is_nested = bool(re.match(r"^\s{2,}[-*+] ", line))
        is_resource = block.origin == P4_URL and stripped.startswith("[") and bool(MD_LINK.search(stripped))
        value = clean(stripped, keep_link=is_resource)
        if not value or not re.search(r"\w", value):
            continue
        if is_resource and value.startswith("Показать на карте") and not units:
            continue
        if is_resource and value.startswith("Анкета"):
            units.append(Unit(value, "form", context, is_item))
            continue
        is_label = (
            not is_item
            and not is_resource
            and (
                (value.endswith(":") and len(value) < 105 and not re.search(r"[.!?]", value[:-1]))
                or re.match(r"^\*\*[^*]+\*\*$", stripped) and block.origin == GIT_URL
                or value.startswith("Отдельно стоящий учебно-лабораторный корпус № 5")
                or block.origin == P4_URL and value in {
                    "Общие сведения", "Руководящий состав", "Состав подразделения", "Спортивная работа",
                    "Социальное волонтёрство", "Культурное волонтёрство", "Спортивное волонтёрство",
                    "Экологическое волонтёрство", "Событийное волонтёрство", "Медиа-волонтёрство",
                }
            )
        )
        if is_label:
            context = value.rstrip(":")
            if context in {"Наши награды", "Задачи", "Достижения"} and block.origin == P4_URL:
                # The preceding paragraph often contains the name of the team.
                context = ""
            else:
                continue
        if is_nested and units and units[-1].kind == "prose":
            units[-1].text += "\n" + value
        else:
            units.append(Unit(value, scope=context, is_item=is_item))

    return units, sources, dates


def embedding_input(title, text):
    return f"{title}\n{text}"


def token_count(tokenizer, title, text):
    encoded = tokenizer.encode(embedding_input(title, text), add_special_tokens=True)
    return len(encoded.ids)


SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[А-ЯЁA-Z«])")
ABBREVIATION = re.compile(r"(?:\b(?:г|ул|пр|пер|ауд|каб|им|корп|стр|п|пп|руб|тел|д|кв|см|рис)|\b[А-ЯЁA-Z])\.$", re.I)


def as_parts(value):
    last = 0
    for match in SENTENCE_BREAK.finditer(value):
        if not ABBREVIATION.search(value[:match.start()]) and not re.search(r"\b\d+\.$", value[:match.start()]):
            yield value[last:match.start()].strip()
            last = match.end()
    yield value[last:].strip()


def split_long(value, fits):
    if fits(value):
        return [value]
    pieces = list(as_parts(value))
    if len(pieces) > 1:
        return pack([piece for p in pieces for piece in split_long(p, fits)], fits, " ")
    segments = re.split(r"(?<=;)\s+|(?<=,)\s+|\n+", value)
    if len(segments) > 1:
        return pack([piece for p in segments for piece in split_long(p, fits)], fits, " ")
    words = value.split()
    assert all(fits(word) for word in words), value
    return pack(words, fits, " ")


def pack(items, fits, separator):
    chunks = []
    partial = ""
    for item in items:
        combined = f"{partial}{separator}{item}" if partial else item
        if partial and not fits(combined):
            chunks.append(partial)
            combined = item
        partial = combined
    if partial:
        chunks.append(partial)
    return chunks


def section_context(block, unit):
    scope = list(block.scope)
    if block.origin != P4_URL and len(scope) > 1:
        # Keep the actual department name and exclude broad grouping headings.
        scope = scope[-1:]
    if unit.scope:
        scope.append(unit.scope)
    if block.origin == P4_URL and "Порядок предоставления общежитий студентам:" in scope and unit.is_item:
        scope.append("Первоочередное заселение без платы за наём и коммунальные услуги на период обучения для граждан РФ")
    return " — ".join(dict.fromkeys(scope))


def make_rows(block, inherited_dates, counters, seen, tokenizer):
    units, sources, date_lines = block_units(block)
    if not units:
        return
    root_scope = block.scope[:1]
    key = (block.origin, block.section, root_scope)
    date_found = source_date(date_lines + sources, inherited_dates.get(key))
    if date_found and len(block.scope) == 1:
        inherited_dates[key] = date_found

    pending = []
    for unit in units:
        scope = section_context(block, unit)
        if unit.kind in {"table", "form"}:
            if token_count(tokenizer, block.title, wrap(scope, unit.text)) > MAX_TOKENS:
                raise ValueError(f"Раздел {block.section}: строка таблицы или ссылка превышает {MAX_TOKENS} токенов. {unit.text}")
            pending.append((scope, unit.text, unit.kind))
            continue
        value = unit.text
        kind = unit.kind
        if block.section == "3.1.5" and re.match(r"^(Образовательный портал|Периодичность выплаты|Заявление и срок рассмотрения)", value):
            kind = "topic"
        if block.section == "3.2.3":
            context, _, value = value.partition(": ")
            parts = list(as_parts(value))
            qualification = parts.pop()
            for part in parts:
                body = f"{part} {qualification}"
                assert token_count(tokenizer, block.title, wrap(context, body)) <= MAX_TOKENS
                pending.append((context, body, "topic"))
            continue
        if token_count(tokenizer, block.title, wrap(scope, value)) > MAX_TOKENS:
            label, sep, body = value.partition(": ")
            if sep and unit.is_item and len(label) < 70 and not re.search(r"[.!?]", label):
                scope = " — ".join(x for x in (scope, label) if x)
                value = body
        def fits(value):
            return token_count(tokenizer, block.title, wrap(scope, value)) <= MAX_TOKENS

        for piece in split_long(value, fits):
            pending.append((scope, piece, kind))

    grouped = []
    for scope, body, kind in pending:
        if grouped and kind == "prose" and grouped[-1][0] == scope and grouped[-1][2] == kind:
            prefix, previous, _ = grouped[-1]
            candidate = previous + "\n" + body
            if token_count(tokenizer, block.title, wrap(prefix, candidate)) <= 117:
                grouped[-1] = (scope, candidate, kind)
                continue
        grouped.append((scope, body, kind))

    for scope, body, kind in grouped:
        text = wrap(scope, body)
        dedup_key = (block.section, re.sub(r"\s+", " ", text).casefold())
        if dedup_key in seen or len(body) < 5:
            continue
        seen.add(dedup_key)
        counters[block.section] += 1
        source = primary_source(block, sources, text)
        if kind == "form":
            source = URL.search(body).group().rstrip(").,;")
        record_date = date_found
        if block.section == "3.1.6" and not record_date and "01.02.2026" in text:
            record_date = "2026-02-01"
        if block.section == "3.2.3":
            record_date = source_date([line for line in sources if source in line.split(";")[0]]) if "biznes-informatiki" in source else None
        yield ({
            "chunk_id": f"{block.section.replace('.', '_')}_{counters[block.section]:03d}",
            "section": block.section,
            "title": block.title,
            "text": text,
            "source": source,
            "date": record_date,
        }, kind)


def wrap(scope, body):
    return f"{scope}\n{body}" if scope else body


def write_jsonl(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        for record in entries:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


def select_samples(results):
    examples = [
        ("1.1.2", "Храмшин", None),
        ("2.1", "Где посмотреть расписание пар?", None),
        ("3.1.5", "ауд. 2102", None),
        ("3.1.6", "Рождение ребёнка", "table"),
        ("4.2", "Дроздов", "table"),
    ]
    samples = []
    for section, text, kind in examples:
        sample = next(
            (row for row, actual_kind in results
             if row["section"] == section and text in row["text"] and (kind is None or actual_kind == kind)),
            None,
        )
        if sample:
            samples.append(sample)
    for row, _ in results:
        if len(samples) >= 5:
            break
        if row not in samples:
            samples.append(row)
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Сводный Markdown-файл.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Путь к полному JSONL.")
    parser.add_argument("--sample-output", type=Path, help="Путь к JSONL с пятью примерами.")
    parser.add_argument("--tokenizer-json", type=Path, help="Локальный tokenizer.json для запуска без скачивания.")
    args = parser.parse_args()
    paths = [path.resolve() for path in (args.input, args.output, args.sample_output, args.tokenizer_json) if path]
    if len(set(paths)) != len(paths):
        parser.error("Входной Markdown, токенизатор и файлы JSONL должны иметь разные пути.")
    blocks = input_blocks(args.input)
    if args.tokenizer_json:
        tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    else:
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/tokenizer.json"
        try:
            with urlopen(url, timeout=60) as response:
                tokenizer = Tokenizer.from_str(response.read().decode("utf-8"))
        except OSError as error:
            parser.exit(1, f"Не удалось скачать токенизатор MiniLM: {error}. Можно указать локальный файл через --tokenizer-json.\n")
    tokenizer.no_truncation()
    tokenizer.no_padding()

    counters = Counter()
    seen = set()
    inherited = {}
    results = [r for block in blocks for r in make_rows(block, inherited, counters, seen, tokenizer)]
    rows = [r for r, _ in results]
    sections = {row["section"] for row in rows}
    missing = sorted({"2.1", "2.2", "2.3", "4.1", "4.2"} - sections)
    if missing:
        raise ValueError(f"{args.input}: нет текста для разделов {', '.join(missing)}.")
    assert len({r["chunk_id"] for r in rows}) == len(rows)
    lengths = [token_count(tokenizer, r["title"], r["text"]) for r in rows]
    assert max(lengths) <= MAX_TOKENS
    assert all(URL.fullmatch(r["source"]) for r in rows)
    write_jsonl(args.output, rows)
    print(f"{args.output} — {len(rows)} чанков, {min(lengths)}–{max(lengths)} токенов.")
    if args.sample_output:
        samples = select_samples(results)
        write_jsonl(args.sample_output, samples)
        print(f"{args.sample_output} — {len(samples)} пробных чанков.")


if __name__ == "__main__":
    main()
