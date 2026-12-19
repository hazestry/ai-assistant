import json,time
from pathlib import Path
from collections import OrderedDict
from dotenv import load_dotenv
load_dotenv(".env")
from bot import make_answerer,process_vk_message
from config import load_config
import generation,hybrid_search
from evaluate_retrieval import load_benchmark

rows=load_benchmark()
q=next(r["question"] for r in rows if r["id"]=="p1_12")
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
queries=[
("p1_12",q,"компьютерная аудитория"),
("suffix_alt","Что означает «к» в номере аудитории?","компьютерная аудитория"),
("letter_alt","Как расшифровать букву к после номера аудитории?","компьютерная аудитория"),
("uppercase","Что означает буква «М» после номера аудитории?","мультимедийная аудитория"),
("lowercase","Что означает буква «м» после номера аудитории?","мастерская"),
("unknown","Что означает буква «я» после номера аудитории?","нет однозначной расшифровки"),
("inventory","Сколько компьютеров в аудитории 283?","нет сведений"),
("dorm","Сколько денег мне нужно будет платить за проживание в общежитии?","очно или заочно"),
("dean","Где деканат?","институт или факультет"),
]
for n,(i,q,expected) in enumerate(queries,1):
    capture.clear()
    capture["ollama"]=0
    texts=[]
    def send(peer,text):
        texts.append(text)
        return n
    start=time.perf_counter()
    process_vk_message(dict(text=q,peer_id=1,id=n,conversation_message_id=n),answerer,send,OrderedDict())
    answer="\n".join(texts)
    passed=expected in answer.lower() and not capture["ollama"]
    if n<=5:
        passed=passed and "1_3_2_012" in capture["ids"]
    out.append(dict(id=i,question=q,answer=answer,seconds=time.perf_counter()-start,passed=passed,**capture))
    print(json.dumps(out[-1],ensure_ascii=False),flush=True)
Path("outputs/room_suffix_retest.json").write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding="utf8")
assert all(r["passed"] for r in out)
