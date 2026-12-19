import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import types

root = Path.cwd()
sys.path.insert(0, str(root))
os.environ.update(HF_HUB_OFFLINE="1", OLLAMA_BASE_URL="http://127.0.0.1:11434",
                  OLLAMA_MODEL="qwen2.5:3b", OLLAMA_NUM_CTX="4096", OLLAMA_NUM_PREDICT="500",
                  OLLAMA_TEMPERATURE="0.1", MIN_RELEVANCE_SCORE="")
import torch
import embeddings
import retrieval
import hybrid_search
import lexical_search
import generation
import llm
from evaluate_retrieval import load_benchmark
from metrics import recall_at_k, precision_at_k, reciprocal_rank, hit_at_k
from vk_formatting import format_generation_result

torch.set_num_threads(4)
def old_file(path):
    return subprocess.check_output(["git", "show", "729d09f:" + path]).decode("utf-8")
old_lex = types.ModuleType("old_lex")
exec(compile(old_file("lexical_search.py"), "old_lex.py", "exec"), old_lex.__dict__)
old_gen = types.ModuleType("old_gen")
old_gen.__file__ = str(root / "generation.py")
exec(compile(old_file("generation.py"), "old_generation.py", "exec"), old_gen.__dict__)
old_gen.load_system_prompt = lambda: old_file("prompts/system_prompt.txt")
model, index, chunks, new_lex = hybrid_search.initialize_hybrid()
old_index = old_lex.create_lexical_index(chunks)
cases = load_benchmark()
searches = {}
summaries = {}
for variant, lex in [("before", old_index), ("after", new_lex)]:
    tokenize = old_lex.tokenize if variant == "before" else lexical_search.tokenize
    original_tokenize = lexical_search.tokenize
    lexical_search.tokenize = tokenize
    try:
        def search(q):
            start = time.perf_counter()
            found = hybrid_search.hybrid_search(q, model, index, chunks, lex, top_k=5)
            return found, (time.perf_counter() - start) * 1000
        search(cases[0]["question"])
        rows = {q["id"]:search(q["question"]) for q in cases}
        searches[variant] = rows
    finally:
        lexical_search.tokenize = original_tokenize
    pairs = [([c["chunk_id"] for c in rows[q["id"]][0]], q["relevant_chunk_ids"]) for q in cases if q["relevant_chunk_ids"]]
    def avg(fn): return statistics.mean(fn(ids,gold) for ids,gold in pairs)
    durations=sorted(ms for _,ms in rows.values())
    summaries[variant]=dict(recall=avg(lambda a,b:recall_at_k(a,b,5)), precision=avg(lambda a,b:precision_at_k(a,b,5)), mrr=avg(reciprocal_rank), hit=avg(lambda a,b:hit_at_k(a,b,5)), n=len(pairs), mean_ms=statistics.mean(durations), p95_ms=durations[94])
    print(variant, summaries[variant], flush=True)
out = root / "outputs" / "stemming_compact_ab"
out.mkdir(exist_ok=True)
(out/"search.json").write_text(json.dumps(dict(metrics=summaries, runs=searches),ensure_ascii=False,indent=2),encoding="utf-8")
by_id={q["id"]:q for q in cases}
selected=("p1_02","p1_21","p2_01","p2_05","p2_13","p3_06","p3_12","p3_16","p4_05","p4_13","p4_16","p4_19","p4_20")
post=llm.requests.post
stats={}
def capture(*args,**kwargs):
    r=post(*args,**kwargs)
    if r.ok and args[0].endswith("/api/chat"):
        body=r.json()
        stats.update({k:v for k,v in body.items() if k.endswith(("_duration","_count")) or k=="done_reason"})
    return r
post("http://127.0.0.1:11434/api/chat",json={"model":"qwen2.5:3b","messages":[{"role":"user","content":"Скажи ОК"}],"options":{"num_predict":4,"num_ctx":4096},"stream":False},timeout=120).raise_for_status()
llm.requests.post=capture
for i,case_id in enumerate(selected):
    q=by_id[case_id]
    for variant in (("before","after") if i%2==0 else ("after","before")):
        generator = old_gen if variant=="before" else generation
        found, ms=searches[variant][case_id]
        stats.clear()
        start=time.perf_counter()
        result=generator.generate_answer(q["question"],found)
        formatted=format_generation_result(result)
        elapsed=time.perf_counter()-start
        row=dict(variant=variant,id=case_id,question=q["question"],expected=q["expected_answer"],expected_ids=q["relevant_chunk_ids"],found=[c["chunk_id"] for c in found],status=result["status"],answer=formatted,search_ms=ms,seconds=elapsed,ollama=dict(stats))
        with (out/"answers.jsonl").open("a",encoding="utf-8") as f:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
        print(case_id,variant,round(elapsed,2),stats.get("prompt_eval_count"),flush=True)
