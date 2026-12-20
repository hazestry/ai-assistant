"""Добровольная оценка ответа: привязка к диалогу и локальный журнал."""
import json
import logging
import os
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

logger = logging.getLogger(__name__)


class VkFeedback:
    def __init__(self, path=Path("logs/feedback.jsonl"), *, ttl=3600, capacity=1024, clock=time.monotonic):
        self.path = Path(path)
        self.ttl = ttl
        self.capacity = capacity
        self.clock = clock
        self.answers = OrderedDict()  # ticket -> (expiry, dialogue, rating)
        self.comments = OrderedDict()  # dialogue -> ticket

    def _prune(self):
        while self.answers:
            ticket, (expiry, key, _) = next(iter(self.answers.items()))
            if expiry > self.clock() and len(self.answers) <= self.capacity:
                break
            self.answers.popitem(last=False)
            if self.comments.get(key) == ticket:
                self.comments.pop(key)

    def prepare(self, keyboard):
        ticket = uuid4().hex
        layout = json.loads(keyboard) if keyboard else {"inline": True, "buttons": []}
        if not layout.get("inline") or len(layout["buttons"]) >= 6:
            return None, keyboard
        row = []
        for label, rating, color in (("Да", "yes", "positive"), ("Не то", "no", "negative")):
            payload = json.dumps({"feedback_id": ticket, "vote": rating})
            row.append({"action": {"type": "text", "label": label, "payload": payload}, "color": color})
        layout["buttons"].append(row)
        return ticket, json.dumps(layout, ensure_ascii=False)

    def sent(self, key, ticket):
        self.answers[ticket] = (self.clock() + self.ttl, key, None)
        self._prune()

    def _record(self, ticket, field, value):
        row = {"time": datetime.now(timezone.utc).isoformat(), "feedback_id": ticket, field: value}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as file:
                file.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError:
            logger.warning("Не удалось записать отзыв в локальный журнал")
            return False
        return True

    def receive(self, key, text, payload):
        """Return a short response for explicit feedback only, never for a new question."""
        self._prune()
        question = (text or "").strip()
        command = question.split(maxsplit=1)
        if command and command[0].casefold() == "/отзыв":
            ticket = self.comments.get(key)
            if ticket is None:
                return "Сначала нажмите «Не то» под ответом, о котором хотите оставить отзыв."
            if len(command) < 2:
                return "Напишите после /отзыв, что не так. Например: /отзыв ссылка не открывается."
            comment = command[1].strip()
            if len(comment) > 400:
                return "Сократите отзыв до 400 символов, пожалуйста."
            if not self._record(ticket, "comment", comment):
                return "Не удалось сохранить отзыв. Попробуйте ещё раз."
            self.comments.pop(key)
            return "Спасибо, отзыв записан!"
        if isinstance(payload, str):
            try:
                payload = json.loads(payload)
            except ValueError:
                return None
        if not isinstance(payload, dict) or "feedback_id" not in payload:
            return None
        ticket, rating = payload.get("feedback_id"), payload.get("vote")
        if not isinstance(ticket, str) or rating not in ("yes", "no"):
            return "Эта кнопка оценки недоступна."
        entry = self.answers.get(ticket)
        if entry is None or entry[1] != key:
            return "Эта кнопка оценки уже недоступна."
        expiry, _, previous_rating = entry
        if previous_rating is not None:
            return "Оценка этого ответа уже записана."
        if not self._record(ticket, "rating", rating):
            return "Не удалось сохранить оценку. Попробуйте ещё раз."
        self.answers[ticket] = (expiry, key, rating)
        if rating == "yes":
            return "Спасибо! Здорово, что пригодилось 😊"
        self.comments[key] = ticket
        return (
            "Что не сошлось: адрес, контакт или сам ответ? "
            "Ответьте, например: /отзыв указан не тот корпус.\n"
            "Комментарий сохранится для команды проекта. Не указывайте личные данные."
        )
