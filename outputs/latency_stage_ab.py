import json
import os
from collections import OrderedDict
from pathlib import Path
import subprocess
import time
import types
from unittest.mock import patch

os.environ.update(HF_HUB_OFFLINE="1", OLLAMA_BASE_URL="http://127.0.0.1:11434",
    OLLAMA_MODEL="qwen2.5:3b", OLLAMA_NUM_CTX="4096", OLLAMA_NUM_PREDICT="500",
    OLLAMA_TEMPERATURE="0.1", MIN_RELEVANCE_SCORE="", ANSWER_CACHE_TTL="0")
import torch
import bot
import generation
import hybrid_search
import llm
from evaluate_retrieval import load_benchmark

torch.set_num_threads(4)
out=Path("outputs/latency_stage_ab")
out.mkdir(exist_ok=True)
bot.configure_logging(out/"bot-stages.log")
base_code=subprocess.check_output(["git","show","c848e65:generation.py"]).decode("utf8")
base=types.ModuleType("baseline_generation")
base.__file__=str(Path("generation.py").resolve())
exec(compile(base_code,"baseline_generation.py","exec"),base.__dict__)

original_search=hybrid_search.hybrid_search
original_post=llm.requests.post
active={}
def search(*args,**kwargs):
    start=time.perf_counter()
    found=original_search(*args,**kwargs)
    active["search_s"]=time.perf_counter()-start
    active["retrieved"]=[c["chunk_id"] for c in found]
    return found

def post(*args,**kwargs):
    r=original_post(*args,**kwargs)
    if r.ok and args[0].endswith("/api/chat"):
        body=r.json()
        active["ollama"]={k:v for k,v in body.items() if k.endswith(("_duration","_count"))}
        active["prompt_chunks"]=kwargs["json"]["messages"][1]["content"].count("\n[")
    return r

llm.requests.post=post
original_post("http://127.0.0.1:11434/api/chat",json={"model":"qwen2.5:3b","messages":[{"role":"user","content":"ОК"}],"options":{"num_predict":3,"num_ctx":4096},"stream":False},timeout=120).raise_for_status()
initialized=hybrid_search.initialize_hybrid()
with patch.object(hybrid_search,"initialize_hybrid",return_value=initialized), patch.object(hybrid_search,"hybrid_search",search):
    after=bot.make_answerer(top_k=5,cache_ttl=0)
    with patch.object(generation,"generate_answer",base.generate_answer):
        before=bot.make_answerer(top_k=5,cache_ttl=0)
cases={q["id"]:q for q in load_benchmark()}
for n,i in enumerate(("p3_06","p4_13","p4_07","p4_09","p2_01","p2_13","p3_12","p3_16","p1_21","p1_12","p4_05","p4_20"),1):
    q=cases[i]
    paired=[]
    for k,(variant,answerer) in enumerate((("before",before),("after",after)) if n%2 else (("after",after),("before",before))):
        active.clear()
        answers=[]
        def send(peer,text):
            answers.append(text)
            return n*10+k
        start=time.perf_counter()
        bot.process_vk_message(dict(id=n*10+k,conversation_message_id=n*10+k,peer_id=1,text=q["question"]),answerer,send,OrderedDict())
        elapsed=time.perf_counter()-start
        rec=dict(id=i,variant=variant,question=q["question"],expected=q["expected_answer"],seconds=elapsed,answer="\n".join(answers),**active)
        paired.append(rec)
        print("RESULT",i,variant,round(elapsed,3),active.get("prompt_chunks"),active.get("ollama",{}).get("prompt_eval_count"),flush=True)
        with (out/"answers.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(rec,ensure_ascii=False)+"\n")
    assert paired[0]["retrieved"]==paired[1]["retrieved"]
