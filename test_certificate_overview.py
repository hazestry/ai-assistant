import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from bot import make_answerer
from fact_answers import certificate_overview

CHUNKS = [json.loads(line) for line in (Path(__file__).parent / "data/knowledge_base/chunks.jsonl").read_text(encoding="utf-8").splitlines()]


class CertificateOverviewTests(TestCase):
    def test_summary_lists_four_types_and_only_supporting_sources(self):
        with patch("llm.check_ollama"), patch("hybrid_search.initialize_hybrid", return_value=(None, None, CHUNKS, None)), patch("generation.generate_answer", side_effect=AssertionError("No LLM needed")):
            answerer = make_answerer(source_buttons=True)
            result = answerer("Какие виды справок можно получить?")
            for kind in ("об обучении", "о доходах", "Справка-вызов", "о периоде обучения"):
                self.assertIn(kind, result.text)
            self.assertNotIn("представителя", result.text)
            self.assertNotIn("Подтверждение", result.text)
            buttons = json.loads(result.keyboard)["buttons"]
            self.assertEqual(len(buttons), 3)

    def test_does_not_replace_specific_procedures_or_invent_missing_records(self):
        self.assertIsNone(certificate_overview("Как получить документы для перевода?", CHUNKS))
        self.assertIsNone(certificate_overview("Где взять справку о доходах?", CHUNKS))
        self.assertIsNone(certificate_overview("Какие справки можно заказать?", []))
