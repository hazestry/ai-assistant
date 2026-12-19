import os, json, time, statistics
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
os.environ.update(HF_HUB_OFFLINE="1", OLLAMA_MODEL="qwen2.5:3b", OLLAMA_BASE_URL="http://127.0.0.1:11434",
    OLLAMA_KEEP_ALIVE="15m", OLLAMA_NUM_CTX="4096", OLLAMA_NUM_PREDICT="500", OLLAMA_TEMPERATURE="0.1",
    MIN_RELEVANCE_SCORE="", OLLAMA_PREWARM="1", OLLAMA_NUM_THREAD="0")
import requests, torch
import llm, generation, hybrid_search
from evaluate_retrieval import load_benchmark

torch.set_num_threads(4)
out=Path("outputs/runtime_ab")
out.mkdir(exist_ok=True)
model,index,chunks,lex=hybrid_search.initialize_hybrid()
cases={r["id"]:r for r in load_benchmark()}
ids=("p3_06","p2_13","p3_12","p3_16","p4_08","p1_02")
prompts={}
def capture(system_prompt,user_prompt):
    prompts[current]=[dict(role="system",content=system_prompt),dict(role="user",content=user_prompt)]
    return "Служебная фиксация промпта."
generate=generation.generate_text
generation.generate_text=capture
for current in ids:
    q=cases[current]["question"]
    generation.generate_answer(q,hybrid_search.hybrid_search(q,model,index,chunks,lex,top_k=5))
generation.generate_text=generate
assert set(prompts)==set(ids)
(out/"prompts.json").write_text(json.dumps(prompts,ensure_ascii=False,indent=2),encoding="utf8")
base=llm.OLLAMA_BASE_URL
def send(case=None,threads=0,keep="15m"):
    options=dict(num_ctx=4096,num_predict=500,temperature=0.1,seed=42)
    if threads:options["num_thread"]=threads
    t=time.perf_counter()
    r=requests.post(base+"/api/chat",json=dict(model=llm.OLLAMA_MODEL,messages=prompts[case] if case else [],stream=False,keep_alive=keep,options=options),timeout=150)
    r.raise_for_status()
    j=r.json()
    return dict(id=case,threads=threads,elapsed=time.perf_counter()-t,stats={k:v for k,v in j.items() if k.endswith(("_count","_duration"))})
def persist(name,row):
    with (out/"runtime.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(test=name,**row))+"\n")
    print(name,row,flush=True)
for threads in (0,4,6,8):
    send(threads=threads,keep=0)
    persist("cold",send("p3_06",threads))
    for q in ("p2_13","p4_08"):
        persist("warm",send(q,threads))
warm=[json.loads(l) for l in (out/"runtime.jsonl").read_text().splitlines() if json.loads(l)["test"]=="warm"]
best=min((statistics.mean(r["elapsed"] for r in warm if r["threads"]==n),n) for n in (0,4,6,8))
(out/"selected_threads.json").write_text(json.dumps(best))
threads=best[1]
send(threads=threads,keep=0)
llm.OLLAMA_NUM_THREAD=threads
t=time.perf_counter()
assert llm.warm_ollama()
persist("prewarm",dict(elapsed=time.perf_counter()-t,threads=threads))
for q in ("p2_13","p4_08"):
    persist("sequential",send(q,threads))
t=time.perf_counter()
with ThreadPoolExecutor(max_workers=2) as pool:
    for row in pool.map(lambda q: send(q,threads),("p3_16","p3_12")):
        persist("concurrent",row)
persist("concurrent_wall",dict(elapsed=time.perf_counter()-t,threads=threads))
(out/"active_model.json").write_text(json.dumps(requests.get(base+"/api/ps",timeout=5).json(),indent=2))
