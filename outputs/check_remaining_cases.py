import json,time
from pathlib import Path
from collections import OrderedDict
from dotenv import load_dotenv
load_dotenv(".env")
from bot import make_answerer,process_vk_message
from config import load_config
from evaluate_retrieval import load_benchmark
import generation,hybrid_search

cases={r["id"]:r for r in load_benchmark()}
ids=("p1_12","p1_13","p4_05","p4_20","p1_21")
search=hybrid_search.hybrid_search
generate=generation.generate_text
capture={}
def observe_search(*a,**kw):
    r=search(*a,**kw)
    capture["ids"]=[x["chunk_id"] for x in r]
    return r
def observe_generate(*a,**kw):
    capture["ollama"]+=1
    return generate(*a,**kw)
hybrid_search.hybrid_search=observe_search
generation.generate_text=observe_generate
cfg=load_config()
answerer=make_answerer(cfg.top_k,cache_ttl=0)
out=[]
for number,i in enumerate(ids,1):
    q=cases[i]
    capture.clear()
    capture["ollama"]=0
    texts=[]
    def send(peer,text):
        texts.append(text)
        return number
    t=time.perf_counter()
    process_vk_message(dict(text=q["question"],peer_id=1,id=number,conversation_message_id=number),answerer,send,OrderedDict())
    ret=dict(id=i,question=q["question"],expected=q["expected_answer"],answer="\n".join(texts),
              local_s=time.perf_counter()-t,top_k=capture["ids"],gold=q["relevant_chunk_ids"],ollama_calls=capture["ollama"])
    out.append(ret)
    print(json.dumps(ret,ensure_ascii=False),flush=True)
Path("outputs/remaining_cases_retest.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
rows={r["id"]:r for r in out}
assert "очно или заочно" in rows["p4_05"]["answer"] and "Дом студента" in rows["p4_05"]["answer"]
assert rows["p4_05"]["ollama_calls"] == 0
assert "институт" in rows["p1_13"]["answer"].lower()
assert "1500" in rows["p4_20"]["answer"] and "?" not in rows["p4_20"]["answer"]
assert "личный номер" in rows["p1_21"]["answer"].lower() and not any(c.isdigit() for c in rows["p1_21"]["answer"])
