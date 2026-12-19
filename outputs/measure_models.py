import os,json,time,statistics
from collections import OrderedDict
from pathlib import Path
from unittest.mock import patch
os.environ.update(HF_HUB_OFFLINE="1",OLLAMA_BASE_URL="http://127.0.0.1:11434",OLLAMA_KEEP_ALIVE="15m",OLLAMA_PREWARM="1",
    OLLAMA_NUM_CTX="4096",OLLAMA_NUM_PREDICT="500",OLLAMA_TEMPERATURE="0.1",MIN_RELEVANCE_SCORE="")
import torch,requests
import bot,llm,hybrid_search
from evaluate_retrieval import load_benchmark
torch.set_num_threads(4)
out=Path("outputs/runtime_ab")
base=llm.OLLAMA_BASE_URL
tags={m["name"] for m in requests.get(base+"/api/tags",timeout=5).json()["models"]}
small=next((m for m in ("qwen2.5:1.5b","qwen2.5-1.5b-ab:latest") if m in tags),None)
if small is None: raise RuntimeError("Qwen 1.5B unavailable")
threads=json.loads((out/"selected_threads.json").read_text())[1]
llm.OLLAMA_NUM_THREAD=threads
old=llm.requests.post
active={}
def track(*args,**kw):
    if args[0].endswith("/api/chat") and kw["json"].get("messages"):
        kw["json"]["options"]["seed"]=42
    r=old(*args,**kw)
    if r.ok and args[0].endswith("/api/chat"):
        active["ollama"]={k:v for k,v in r.json().items() if k.endswith(("_duration","_count"))}
    return r
llm.requests.post=track
initialized=hybrid_search.initialize_hybrid()
search=hybrid_search.hybrid_search
def wrap(*a,**k):
    t=time.perf_counter()
    chunks=search(*a,**k)
    active["search_s"]=time.perf_counter()-t
    active["ids"]=[c["chunk_id"] for c in chunks]
    return chunks
cases={r["id"]:r for r in load_benchmark()}
ids=("p3_06","p4_13","p4_07","p4_09","p2_01","p2_13","p3_12","p3_16","p1_21","p1_12","p4_05","p4_20","p4_08","p1_02","p1_16","p2_18")
bot.configure_logging(out/"model-stages.log")
def eval_case(answerer,q,n):
    active.clear()
    answers=[]
    def send(peer,text):
        answers.append(text)
        return n
    t=time.perf_counter()
    bot.process_vk_message(dict(id=n,conversation_message_id=n,peer_id=1,text=q["question"]),answerer,send,OrderedDict())
    return dict(seconds=time.perf_counter()-t,answer="\n".join(answers),**active)

with patch.object(hybrid_search,"initialize_hybrid",return_value=initialized),patch.object(hybrid_search,"hybrid_search",wrap):
    for group,model in enumerate(("qwen2.5:3b",small),1):
        llm.OLLAMA_MODEL=model
        # Keep only one loaded model while making CPU measurements.
        old(base+"/api/chat",json={"model":small if group==1 else "qwen2.5:3b",
            "messages":[],"keep_alive":0,"stream":False},timeout=120).raise_for_status()
        llm.warm_ollama()
        cached=bot.make_answerer(top_k=5,cache_ttl=0)
        for n,i in enumerate(ids,1):
            q=cases[i]
            rec=dict(id=i,model=model,threads=threads,question=q["question"],expected=q["expected_answer"],
                     **eval_case(cached,q,group*100+n))
            with (out/"model_answers.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps(rec,ensure_ascii=False)+"\n")
            print(model,i,round(rec["seconds"],3),bool(rec.get("ollama")),flush=True)
    llm.OLLAMA_MODEL="qwen2.5:3b"
    cached=bot.make_answerer(top_k=5,cache_ttl=120)
    r=[eval_case(cached,cases["p4_19"],400+n) for n in range(10)]
    assert all("search_s" not in x for x in r[1:]) and all(x["answer"]==r[0]["answer"] for x in r)
    (out/"cache.json").write_text(json.dumps(r,ensure_ascii=False,indent=2),encoding="utf8")
    print("cache_median_ms",statistics.median(x["seconds"] for x in r[1:])*1000,flush=True)
