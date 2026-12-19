import json,os,time
from pathlib import Path
from collections import OrderedDict
from dotenv import load_dotenv

load_dotenv(".env")
os.environ.update(HF_HUB_OFFLINE="1",OLLAMA_BASE_URL="http://127.0.0.1:11434",ANSWER_CACHE_TTL="0")
import bot,hybrid_search,generation
from vk_formatting import VkSourceReply

oldgen=generation.generate_text
count=0
def tracked(*args,**kwargs):
    global count
    count += 1
    return oldgen(*args,**kwargs)
generation.generate_text=tracked
oldsearch=hybrid_search.hybrid_search
ids=[]
def search(*args,**kwargs):
    found=oldsearch(*args,**kwargs)
    ids[:]=[c["chunk_id"] for c in found]
    return found
hybrid_search.hybrid_search=search
answerer=bot.make_answerer(top_k=5,cache_ttl=0,source_buttons=True)
questions={
"practice_vuz":"Где расположен Отдел практик МГТУ?",
"practice_college":"Где находится отдел практической подготовки Многопрофильного колледжа?",
"practice_phone":"Какой телефон Отдела практик МГТУ?",
"practice_clarify":"Куда мне обращаться по практике?",
"stipend_delay":"Не пришла стипуха, кому писать?",
}
results=[]
for key,question in questions.items():
    count=0
    start=time.perf_counter()
    reply=answerer(question)
    entry=dict(key=key,question=question,seconds=time.perf_counter()-start,ollama_calls=count,ids=ids[:],
               text=reply.text if isinstance(reply,VkSourceReply) else reply,
               plain=reply.plain_text if isinstance(reply,VkSourceReply) else reply,
               keyboard=json.loads(reply.keyboard) if isinstance(reply,VkSourceReply) and reply.keyboard else None)
    results.append(entry)
    print(json.dumps(entry,ensure_ascii=False),flush=True)
out=Path("outputs/merged_vk_review")
out.mkdir(exist_ok=True)
(out/"practice_and_stipend_before.json").write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf8")
