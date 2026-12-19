from pathlib import Path
import json, math, statistics
work=Path("outputs/vk_final_round")
local=json.loads(Path("outputs/runtime_ab/final.json").read_text(encoding="utf8"))["answers"]
vk=json.loads((work/"stages.json").read_text(encoding="utf8"))
assert len(vk)==len(local), (len(vk),len(local))
route_matches=[r["model_called"]==bool(l["ollama"]) for l,r in zip(local,vk)]
if not all(route_matches):
    print("Route mismatches", [i+1 for i,ok in enumerate(route_matches) if not ok])
    raise SystemExit(2)
def stats(values):
    result=sorted(values)
    return dict(mean=statistics.mean(result),median=statistics.median(result),
                p95_nearest_rank=result[math.ceil(.95*len(result))-1],
                within10=sum(t<=10 for t in result),total=sum(result))
def format_ms(x):
    return f"{x/1000:.3f}"
local_stats=stats([x["seconds"] for x in local])
vk_stats=stats([x["total_ms"]/1000 for x in vk])
metrics=dict(local=local_stats,vk=vk_stats,
    retrieval=stats([x["retrieval_ms"]/1000 for x in vk]),
    generation=stats([x["generation_ms"]/1000 for x in vk]),
    send=stats([x["send_ms"]/1000 for x in vk]))
for name,called in (("llm",True),("fast",False)):
    rows=[(a,b) for a,b in zip(local,vk) if b["model_called"]==called]
    metrics[name]=dict(n=len(rows),local=stats([a["seconds"] for a,b in rows]),
        vk=stats([b["total_ms"]/1000 for a,b in rows]),
        generation=stats([b["generation_ms"]/1000 for a,b in rows]))
print(json.dumps(metrics,ensure_ascii=False,indent=2))
lines=["# Парный замер 12 вопросов в VK и локально","",
"Сборка f38d495, Qwen 2.5 3B, прогрев включён, кэш выключен. Вопросы сопоставлены по порядку отправки и сверены по маршруту обработки. VK измерен от получения события сервером до подтверждения отправки последней части VK API. Пользовательское время от отправки до отображения ответа в клиенте в журнале отсутствует. Локальный замер использует ту же сборку и программную заглушку вместо сетевой отправки.","",
"| № | Вопрос | Поиск, с | Генерация, с | Отправка, с | VK, с | Локально, с | Δ, с |","|---|---|---:|---:|---:|---:|---:|---:|"]
for n,(a,b) in enumerate(zip(local,vk),1):
    lines.append(f"| {n} | {a['question']} | {format_ms(b['retrieval_ms'])} | {format_ms(b['generation_ms'])} | {format_ms(b['send_ms'])} | {format_ms(b['total_ms'])} | {a['seconds']:.3f} | {b['total_ms']/1000-a['seconds']:+.3f} |")
print("\n".join(lines))
(work/"Отчёт.md").write_text("\n".join(lines)+"\n",encoding="utf8")
(work/"summary.json").write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding="utf8")
