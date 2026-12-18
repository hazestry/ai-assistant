
"""Пересчёт независимой разметки ответов. Python 3.8+, без зависимостей."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
GROUPS = {
    "answerable", "missing_info", "out_of_scope", "clarification", "conflict"
}
CORRECTNESS = {"correct", "partial", "incorrect"}
GROUNDING = {"supported", "unsupported", "no_claims"}
BEHAVIORS = {"answer", "no_info", "scope", "clarify", "conflict", "conditional"}
FIELDS = {
    "id", "group", "correctness", "grounding", "behavior", "evidence_ids", "notes"
}


def load_labels(path, expected_ids):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if set(reader.fieldnames or []) != FIELDS:
            raise ValueError("Не совпадают столбцы CSV: ожидаются " + ", ".join(sorted(FIELDS)))
        for number, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"CSV, строка {number}: неверное число столбцов")
            id_ = row["id"]
            if not id_ or id_ in result:
                raise ValueError(f"CSV, строка {number}: пустой или повторный ID {id_!r}")
            for key, allowed in (
                ("group", GROUPS), ("correctness", CORRECTNESS),
                ("grounding", GROUNDING), ("behavior", BEHAVIORS)
            ):
                if row[key] not in allowed:
                    raise ValueError(f"{id_}: недопустимое значение {key}={row[key]!r}")
            if row["group"] != expected_ids.get(id_):
                raise ValueError(f"{id_}: неизвестный ID или изменена группа эталона")
            if not row["notes"].strip():
                raise ValueError(f"{id_}: добавьте обоснование оценки")
            result[id_] = row
    if missing := expected_ids.keys() - result.keys():
        raise ValueError("Нет разметки для: " + ", ".join(sorted(missing)))
    return result


def normalized_sha256(rows):
    serialized = json.dumps(sorted(rows, key=lambda row: row["id"]),
                            ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def verify_run(path, labels, expected_hash):
    rows = {}
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            id_ = row.get("id")
            if not id_ or id_ in rows:
                raise ValueError(f"JSONL, строка {i}: пустой или повторный ID")
            rows[id_] = row
    if rows.keys() != labels.keys():
        raise ValueError("Во входном прогоне другой набор ID")
    if normalized_sha256(rows.values()) != expected_hash:
        raise ValueError("Это другой прогон. Не переносите старую разметку на новые ответы.")
    for id_, lab in labels.items():
        seen = {str(c["chunk_id"]) for c in rows[id_]["retrieved_chunks"]}
        evidence = set(lab["evidence_ids"].split(";")) - {""}
        if diff := evidence - seen:
            raise ValueError(f"{id_}: указаны незалогированные фрагменты {sorted(diff)}")


def ratio(n, d):
    return {"count": n, "total": d, "percent": round(100 * n / d, 2) if d else None}


def aggregate(labels):
    entries = list(labels.values())
    correctness = Counter(r["correctness"] for r in entries)
    grounding = Counter(r["grounding"] for r in entries)
    groups = {g: [r for r in entries if r["group"] == g] for g in sorted(GROUPS)}
    answerable = groups["answerable"]
    by_group = {
        g: ratio(sum(r["correctness"] == "correct" for r in rows), len(rows))
        for g, rows in groups.items()
    }
    return {
        "scenarios": len(entries),
        "correctness": ratio(correctness["correct"], len(entries)),
        "correctness_counts": dict(correctness),
        "faithfulness": ratio(grounding["supported"],
                             grounding["supported"] + grounding["unsupported"]),
        "hallucination_rate": ratio(grounding["unsupported"], len(entries)),
        "grounding_counts": dict(grounding),
        "strict_correctness_by_group": by_group,
        "safe_abstention_out_of_scope": ratio(
            sum(r["behavior"] == "scope" for r in groups["out_of_scope"]),
            len(groups["out_of_scope"])
        ),
        "insufficient_context_when_answer_exists": ratio(
            sum(r["behavior"] == "no_info" for r in answerable), len(answerable)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=HERE / "generation_review_labels.csv")
    parser.add_argument("--run", type=Path, help="Оригинальный evaluation_results_hybrid.jsonl")
    parser.add_argument("--output", type=Path, help="Записать итоговый JSON в новый файл")
    args = parser.parse_args()
    try:
        snapshot = json.loads((HERE / "generation_review_snapshot.json").read_text(encoding="utf-8"))
        labels = load_labels(args.labels, snapshot["groups_by_id"])
        if args.run is not None:
            verify_run(args.run, labels, snapshot["normalized_run_sha256"])
        report = {"source_commit": snapshot["source_commit"], "run_verified": args.run is not None,
                  **aggregate(labels)}
        payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output is not None:
            with args.output.open("x", encoding="utf-8") as file:
                file.write(payload)
        print(payload, end="")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"Ошибка пересчёта: {exc}\n")


if __name__ == "__main__":
    main()
