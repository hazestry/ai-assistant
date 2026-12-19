import json,os,time,statistics,math
from collections import OrderedDict
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1",OLLAMA_MODEL="qwen2.5:3b",OLLAMA_BASE_URL="http://127.0.0.1:11434",
    OLLAMA_KEEP_ALIVE="15m",OLLAMA_PREWARM="1",OLLAMA_NUM_THREAD="0",OLLAMA_NUM_CTX="4096",
    OLLAMA_NUM_PREDICT="500",OLLAMA_TEMPERATURE="0.1",ANSWER_CACHE_TTL="0",MIN_RELEVANCE_SCORE="")
import torch
import bot,llm
from evaluate_retrieval import load_benchmark
torch.set_num_threads(4)
out=Path("outputs/runtime_ab")
bot.configure_logging(out/"final-stages.log")
cases={r["id"]:r for r in load_benchmark()}
answerer=bot.make_answerer(top_k=5,cache_ttl=0)
assert llm.warm_ollama()
post=llm.requests.post
stats={}
def track(*args,**kw):
    r=post(*args,**kw)
    if r.ok and args[0].endswith("/api/chat"):
        stats.update({k:v for k,v in r.json().items() if k.endswith(("_count","_duration"))})
    return r
llm.requests.post=track
outrows=[]
for n,i in enumerate(("p3_06","p4_13","p4_07","p4_09","p2_01","p2_13","p3_12","p3_16","p1_21","p1_12","p4_05","p4_20"),1):
    q=cases[i]
    texts=[]
    def capture(peer,text):
        texts.append(text)
        return n
    stats.clear()
    start=time.perf_counter()
    bot.process_vk_message(dict(text=q["question"],peer_id=1,id=n,conversation_message_id=n),answerer,capture,OrderedDict())
    r=dict(id=i,question=q["question"],expected=q["expected_answer"],answer="\n".join(texts),
           seconds=time.perf_counter()-start,ollama=dict(stats))
    outrows.append(r)
    print(i,round(r["seconds"],3),bool(stats),flush=True)
elapsed=sorted(r["seconds"] for r in outrows)
summary=dict(revision="f38d495",model=llm.OLLAMA_MODEL,n=len(elapsed),mean=statistics.mean(elapsed),median=statistics.median(elapsed),
    p95=elapsed[math.ceil(len(elapsed)*.95)-1],within_10=sum(t<=10 for t in elapsed),ollama_calls=sum(bool(r["ollama"]) for r in outrows))
(out/"final.json").write_text(json.dumps(dict(summary=summary,answers=outrows),ensure_ascii=False,indent=2),encoding="utf8")
print(summary,flush=True)
