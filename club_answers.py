"""Ground simple questions in the matching student association's records."""

import re
from collections import defaultdict

CLUBS = {
    "Студенческое научное общество": (
        r"сно|студенческ(?:ое|ого|им) научн(?:ое|ого|ым) обществ(?:о|а|ом)",
        "https://www.vestnik.magtu.ru/abit/studencheskoe-nauchnoe-obshchestvo.html",
    ),
    "Институт культоргов": (
        r"(?:институт(?:а|ом)? )?культорг(?:и|ов|ами)",
        "https://www.cdo.magtu.ru/vneuchebnaya-deyatelnost/studencheskie-organizatsii/institut-kultorgov.html",
    ),
    "Студенческий КВН 1934": (
        r"(?:(?:студенческий|студенческого|студенческому) )?квн(?: 1934)?",
        "https://www.cdo.magtu.ru/vneuchebnaya-deyatelnost/studencheskie-organizatsii/studencheskij-kvn-1934.html",
    ),
}
KVN = "Студенческий КВН 1934"
DIRECTIONS = {"квн": "КВН", "медиа квн": "Медиа КВН", "stand-up": "Stand-up", "стендап": "Stand-up"}
PERSON = re.compile(r"[А-ЯЁ][а-яё-]+(?: [А-ЯЁ][а-яё-]+){2}")


def build_club_directory(chunks):
    directory = defaultdict(list)
    for chunk in chunks:
        heading, _, body = str(chunk.get("text") or "").partition("\n")
        club = heading.partition(" — ")[0].strip()
        if chunk.get("section") == "4.2" and club in CLUBS and body.strip():
            directory[club].append((heading.strip(), body, chunk))
    return dict(directory)


def _result(answer, status="answered", sources=()):
    return {"answer": answer, "raw_answer": answer, "status": status, "sources": list(sources)}


def _source(club, chunk):
    return {"title": club, "source": CLUBS[club][1], "chunk_id": chunk.get("chunk_id")}


def _leader(records, club):
    matches = {}
    for heading, body, chunk in records:
        if heading != club:
            continue
        for line in body.splitlines():
            match = re.fullmatch(r"Руководитель:\s*(.+)", line.strip())
            if match and PERSON.fullmatch(match[1]):
                matches[match[1]] = chunk
    return next(iter(matches.items())) if len(matches) == 1 else None


def _direction_leader(records, direction):
    matches = {}
    for _, body, chunk in records:
        lines = [line.strip() for line in body.splitlines()]
        for preceding, line in zip(lines, lines[1:]):
            if line.casefold() == f"Должность: Руководитель направления «{direction}»".casefold() and PERSON.fullmatch(preceding):
                matches[preceding] = chunk
    return next(iter(matches.items())) if len(matches) == 1 else None


def answer_club_question(question, directory):
    q = re.sub(r"[«»\".,?!]", "", question.casefold().replace("ё", "е"))
    q = " ".join(q.split())
    q = re.sub(r"^подскажите(?: пожалуйста)? ", "", q)
    q = re.sub(r" (?:в )?мгту(?: им г и носова| им ги носова| имени носова| носова)?$", "", q)
    leadership = re.fullmatch(
        r"(?:кто (?:сейчас )?руководитель|кто (?:сейчас )?руководит|кто возглавляет|"
        r"как зовут руководителя|руководитель) (.+)", q,
    )
    overview = re.fullmatch(r"(?:что (?:это такое|такое)|кто такие|чем занимается) (.+)", q)
    joining = re.fullmatch(
        r"(?:(?:как(?: можно)?|хочу) (?:вступить|попасть|записаться)(?: (?:в|на))?|"
        r"(?:как(?: можно)?|хочу) присоединиться(?: к)?) (.+)", q,
    )
    name = leadership[1] if leadership else overview[1] if overview else joining[1] if joining else q
    if joining and name in {
        "студенческое объединение", "студенческому объединению",
        "студенческие объединения", "студенческим объединениям",
        "студенческое сообщество", "студенческому сообществу",
    }:
        return _result(
            "Какое объединение вас интересует: СНО, Институт культоргов или КВН 1934?",
            "clarification",
        )
    if (leadership and name in {"студенческих объединений", "студенческого объединения"}) or (
        q == "кто руководители студенческих объединений"
    ):
        return _result("Какое студенческое объединение вас интересует?", "clarification")

    direction = re.fullmatch(r"направлени[яе] (квн|медиа квн|stand-up|стендап)(?: в квн 1934)?", name)
    if leadership and (direction or name in {"медиа квн", "stand-up", "стендап"}):
        label = DIRECTIONS[direction[1] if direction else name]
        target = _direction_leader(directory.get(KVN, ()), label)
        if target:
            return _result(f"Руководитель направления «{label}» — {target[0]}.", sources=[_source(KVN, target[1])])
        return _result(f"В базе не удалось подтвердить, кто руководит направлением «{label}».", "insufficient_context")

    club = next((title for title, (aliases, _) in CLUBS.items() if re.fullmatch(aliases, name)), None)
    if not club:
        return None
    records = directory.get(club, ())
    if joining:
        leader = _leader(records, club)
        if not leader:
            return _result(
                f"В базе нет подтверждённого контакта для вступления в «{club}».",
                "insufficient_context",
            )
        return _result(
            f"Чтобы узнать, как присоединиться к объединению «{club}», напишите его руководителю. "
            f"Руководитель: {leader[0]}. Официальная страница объединения доступна по ссылке ниже.",
            sources=[_source(club, leader[1])],
        )
    if leadership:
        leader = _leader(records, club)
        if not leader:
            return _result(f"В базе не удалось подтвердить, кто руководит объединением «{club}».", "insufficient_context")
        text = f"Руководитель объединения «{club}» — {leader[0]}."
        if club == KVN and name == "квн":
            direction_leader = _direction_leader(records, "КВН")
            if direction_leader:
                text += f" Руководитель направления «КВН» внутри объединения — {direction_leader[0]}."
        return _result(text, sources=[_source(club, leader[1])])

    record = next(((body, chunk) for heading, body, chunk in records if heading == club + " — Общие сведения"), None)
    if not record:
        return _result(f"В базе пока нет описания объединения «{club}».", "insufficient_context")
    body, chunk = record
    description = re.split(r"\.\s+(?=Мы\b|Деятельность Общества\b)", body.strip().splitlines()[0], maxsplit=1)[0].rstrip(".")
    return _result(description + ".", sources=[_source(club, chunk)])
