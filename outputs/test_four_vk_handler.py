import json, logging, time
from pathlib import Path
from dotenv import load_dotenv
load_dotenv(".env")
from bot import make_answerer, process_vk_message
from config import load_config
from collections import OrderedDict
from evaluate_retrieval import load_benchmark
import generation
logging.basicConfig(level=logging.WARNING)
config=load_config()
print("top_k",config.top_k,"threshold",generation.MIN_RELEVANCE_SCORE or "unset",flush=True)
original=generation.generate_text
calls=[]
def track(*args,**kw):
    calls.append(1)
    return original(*args,**kw)
generation.generate_text=track
answerer=make_answerer(config.top_k,cache_ttl=0)
queries={r["id"]:r for r in load_benchmark()}
checks={
"p1_21":lambda a:"личный номер" in a.lower() and not any(c.isdigit() for c in a),
"p4_19":lambda a:"38-62-66" in a,
"p3_02":lambda a:"25-го по 28-е" in a,
"p2_05":lambda a:"дирекци" in a.lower() and "деканат" in a.lower() and "сетей" not in a.lower(),
}
out=[]
for i,(k,check) in enumerate(checks.items(),1):
    q=queries[k]["question"]
    texts=[]
    def capture(peer,text):
        texts.append(text)
        return i
    start=time.perf_counter()
    calls.clear()
    process_vk_message(dict(text=q,peer_id=1,id=i,conversation_message_id=i),answerer,capture,OrderedDict())
    answer="\n".join(texts)
    out.append(dict(id=k,question=q,expected=queries[k]["expected_answer"],answer=answer,seconds=time.perf_counter()-start,ollama_calls=len(calls),passed=check(answer) and not calls))
    print(json.dumps(out[-1],ensure_ascii=False),flush=True)
Path("outputs/four_vk_handler_regressions.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf-8")
assert all(x["passed"] for x in out)
