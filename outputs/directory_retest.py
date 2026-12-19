import json, os, statistics, time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(".env")
os.environ.update(HF_HUB_OFFLINE="1", OLLAMA_BASE_URL="http://127.0.0.1:11434",
    OLLAMA_MODEL="qwen2.5:3b", OLLAMA_NUM_CTX="4096", OLLAMA_NUM_PREDICT="500",
    OLLAMA_TEMPERATURE="0.1", MIN_RELEVANCE_SCORE="")

import torch
import hybrid_search as h
import generation
import llm
from vk_formatting import format_generation_result
from evaluate_retrieval import load_benchmark
from metrics import recall_at_k, precision_at_k, reciprocal_rank, hit_at_k

torch.set_num_threads(4)
out=Path("outputs/directory_retest")
out.mkdir(exist_ok=True)
prior=json.loads(Path("outputs/stemming_compact_ab/search.json").read_text(encoding="utf8"))["runs"]["after"]
previous={r["id"]:r for r in map(json.loads,Path("outputs/stemming_compact_ab/answers.jsonl").read_text(encoding="utf8").splitlines()) if r["variant"]=="after"}
current={r["id"]:r for r in json.loads(Path("outputs/four_vk_handler_regressions.json").read_text(encoding="utf8"))}
rows=load_benchmark()
by_id={r["id"]:r for r in rows}
assert set(by_id)==set(prior)
model,index,chunks,lex=h.initialize_hybrid()
def retrieve(q):
    t=time.perf_counter()
    result=h.hybrid_search(q,model,index,chunks,lex,top_k=5)
    return result,(time.perf_counter()-t)*1000
retrieve(by_id["p3_06"]["question"])
practice_changes=json.loads(Path("outputs/practice_retest/search.json").read_text(encoding="utf8"))["rerun"]
matched=[r for r in rows if h.detect_special_intent(r["question"]) in h.DIRECTORY_ENTITIES]
for case_id in practice_changes:
    prior[case_id]=retrieve(by_id[case_id]["question"])
    assert [c["chunk_id"] for c in prior[case_id][0]]==practice_changes[case_id]["after"]
print("Search reruns only:", [r["id"] for r in matched],flush=True)
updated={r["id"]:retrieve(r["question"]) for r in matched}
def score(snapshot):
    data=[([x["chunk_id"] for x in snapshot[r["id"]][0]],r["relevant_chunk_ids"]) for r in rows if r["relevant_chunk_ids"]]
    def avg(fn): return statistics.mean(fn(a,b) for a,b in data)
    return dict(n=len(data),recall=avg(lambda a,b:recall_at_k(a,b,5)),precision=avg(lambda a,b:precision_at_k(a,b,5)),mrr=avg(reciprocal_rank),hit=avg(lambda a,b:hit_at_k(a,b,5)))
summary=dict(before=score(prior),after=score(prior|updated),rerun={i:dict(before=[c["chunk_id"] for c in prior[i][0]],after=[c["chunk_id"] for c in pair[0]],ms=pair[1]) for i,pair in updated.items()})
(out/"search.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
print(summary,flush=True)
selected=("p4_13","p4_07","p4_08","p4_09","p1_21","p3_06","p3_07","p4_19")
extra={
    "campus_alt":dict(question="Кто руководит студгородком МГТУ, как зовут директора?",
        expected_answer=by_id["p4_13"]["expected_answer"],relevant_chunk_ids=by_id["p4_13"]["relevant_chunk_ids"]),
    "library_alt":dict(question="В какие часы работает директор библиотечно-информационного комплекса?",
        expected_answer=by_id["p4_09"]["expected_answer"],relevant_chunk_ids=by_id["p4_09"]["relevant_chunk_ids"]),
}
post=llm.requests.post
post("http://127.0.0.1:11434/api/chat",json={"model":"qwen2.5:3b","messages":[{"role":"user","content":"Скажи ОК"}],"options":{"num_predict":4,"num_ctx":4096},"stream":False},timeout=120).raise_for_status()
stats={}
def capture(*args,**kw):
    r=post(*args,**kw)
    if r.ok and args[0].endswith("/api/chat"):
        stats.update({k:v for k,v in r.json().items() if k.endswith(("_duration","_count"))})
    return r
llm.requests.post=capture
for identifier in (*selected,*extra):
    q=(by_id|extra)[identifier]
    variants=["before","after"] if identifier in ("p4_13","p4_09") else ["after"]
    for variant in variants:
        found,ms=prior[identifier] if variant=="before" else retrieve(q["question"])
        if identifier in prior and identifier not in updated:
            assert [c["chunk_id"] for c in found]==[c["chunk_id"] for c in prior[identifier][0]]
        stats.clear()
        t=time.perf_counter()
        result=generation.generate_answer(q["question"],found)
        answer=format_generation_result(result)
        elapsed=time.perf_counter()-t
        old=current.get(identifier,previous.get(identifier))
        rec=dict(id=identifier,variant=variant,question=q["question"],expected=q["expected_answer"],
            expected_ids=q["relevant_chunk_ids"],found=[c["chunk_id"] for c in found],status=result["status"],
            answer=answer,ms=ms,seconds=elapsed,ollama=dict(stats),previous=old)
        with (out/"answers.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(rec,ensure_ascii=False)+"\n")
        print(identifier,variant,round(elapsed,3),[c["chunk_id"] for c in found],answer.split("Источники")[0].strip(),flush=True)
