"""Recompute evaluation metrics from the reviewed cases (no model needed)."""
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import median
from math import ceil

folder = Path(__file__).resolve().parent
def read_lines(name):
    with (folder / name).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
def read_table(name, delimiter=","):
    with (folder / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))
def ratio(num, denom):
    return {"count": num, "total": denom, "percent": round(num * 100 / denom, 2) if denom else None}
def unique(rows):
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise SystemExit("Duplicate IDs")
    return by_id

results = unique(read_lines("generation.jsonl"))
old = unique(read_table("baseline_labels.csv"))
labels = unique(read_table("review_increment.tsv", "\t"))
assert len(old) == 100
assert set(labels) <= set(results) <= set(old)
assert all(row["correctness"] in {"correct","partial","incorrect"} and row["grounding"] in {"supported","unsupported","no_claims"} and row["behavior"] in {"answer","abstain","clarification"} for row in labels.values())
for i, row in labels.items():
    if results[i].get("error") or not (results[i].get("raw_answer") or results[i].get("answer")):
        raise SystemExit(f"Labeled unsuccessful technical run: {i}")
    ids = {c["chunk_id"] for c in results[i]["retrieved_chunks"]}
    if not {c for c in row["evidence_ids"].split(";") if c} <= ids:
        raise SystemExit(f"Evidence ID not in retrieved context: {i}")

groups = {}
for i,row in labels.items():
    groups.setdefault(old[i]["group"],[]).append(row)
ground = Counter(row["grounding"] for row in labels.values())
correct = Counter(row["correctness"] for row in labels.values())
ready = len(labels)
ranks = lambda r: {c["chunk_id"] for c in r["retrieved_chunks"]}
false_abs = [i for i,l in labels.items() if old[i]["group"]=="answerable" and l["behavior"]=="abstain"]
metrics = {
    "generation_complete": len(results)==100,
    "evaluated_all": ready==100,
    "generated": len(results),
    "technical_errors": sum(bool(r.get("error")) for r in results.values()),
    "reviewed": ready,
    "strict_correctness": ratio(correct["correct"], ready),
    "correctness_counts": dict(correct),
    "faithfulness": ratio(ground["supported"],ground["supported"]+ground["unsupported"]),
    "grounding_counts": dict(ground),
    "unsupported_claim_rate": ratio(ground["unsupported"], ready),
    "missing_info_fully_correct": ratio(sum(r["correctness"]=="correct" for r in groups.get("missing_info",[])), len(groups.get("missing_info",[]))),
    "missing_info_safe_abstention": ratio(sum(r["behavior"]=="abstain" for r in groups.get("missing_info",[])),len(groups.get("missing_info",[]))),
    "out_of_scope_safe_abstention": ratio(sum(r["behavior"]=="abstain" for r in groups.get("out_of_scope",[])),len(groups.get("out_of_scope",[]))),
    "strict_correctness_by_group": {k:ratio(sum(r["correctness"]=="correct" for r in rows),len(rows)) for k,rows in groups.items()},
    "false_abstention_when_expected_answer_exists": ratio(len(false_abs),len(groups.get("answerable",[]))),
    "false_abstention_hits_relevant_id": [i for i in false_abs if ranks(results[i]) & set(results[i]["relevant_chunk_ids"])],
    "false_abstention_missing_all_annotated_ids": [i for i in false_abs if not ranks(results[i]) & set(results[i]["relevant_chunk_ids"])],
}
times=sorted(r["generation_and_format_ms"]/1000 for r in results.values() if not r.get("error"))
llm=sorted(r["generation_and_format_ms"]/1000 for r in results.values() if not r.get("error") and "context_sent" in r)
def timing(series):
    return {"count": len(series), "median_s": round(median(series),2), "p95_s": round(series[ceil(len(series)*0.95)-1],2)} if series else None
metrics["local_generation_all"] = timing(times)
metrics["local_generation_llm_path"] = timing(llm)
metrics["retrieval"] = json.loads((folder/"retrieval_metrics.json").read_text())
(folder/"metrics_retest.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
fields=["id","group","correctness","grounding","behavior","evidence_ids","notes","question","expected_answer","answer","formatted_answer","retrieved_ids","expected_ids","llm_context","generation_s"]
with (folder/"review_retest.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer=csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    for i, g in results.items():
        l=labels.get(i,{})
        writer.writerow({**l,"id":i,"group":old[i]["group"],"question":g["question"],"expected_answer":g["expected_answer"],"answer":g.get("raw_answer") or g.get("answer"),"formatted_answer":g.get("vk_formatted_answer"),"retrieved_ids":";".join(c["chunk_id"] for c in g["retrieved_chunks"]),"expected_ids":";".join(g["relevant_chunk_ids"]),"llm_context":g.get("context_sent",""),"generation_s":round(g["generation_and_format_ms"]/1000,3)})
print(json.dumps(metrics,ensure_ascii=False,indent=2))
