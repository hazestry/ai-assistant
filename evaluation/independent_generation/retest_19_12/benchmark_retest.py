import argparse
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from math import ceil

P=Path(__file__).resolve().parent
DATA=P/'data'
OUT=P.parent/'output'
OUT.mkdir(exist_ok=True)
K=5

def read(p):
    return [json.loads(line) for line in p.read_text(encoding='utf-8-sig').splitlines() if line.strip()]

def write(p,x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n')

def benchmark():
    rows=[row for file in sorted((DATA/'benchmark').glob('benchmark_*.jsonl')) for row in read(file)]
    assert len(rows)==len({r['id'] for r in rows})==100
    return rows

def metrics(rows, ref):
    rows={r['id']:r for r in rows}
    assert set(rows)=={r['id'] for r in ref}
    out=[]
    for r in ref:
        saved=rows[r['id']]
        assert r['question']==saved['question'], r['id']
        relevant=set(r['relevant_chunk_ids'])
        if not relevant: continue
        found=saved.get('retrieved_chunk_ids')
        if found is None: found=[c['chunk_id'] for c in saved['retrieved_chunks']]
        found=found[:K]
        matches=len(relevant.intersection(found))
        ranks=[i+1 for i,c in enumerate(found) if c in relevant]
        out.append((matches/len(relevant), matches/K, 1/ranks[0] if ranks else 0, bool(matches)))
    return {**dict(zip(('recall_at_5','precision_at_5','mrr_at_5','hitrate_at_5'), map(mean,zip(*out)))), 'evaluated':len(out),'hits':sum(x[3] for x in out),'total':len(ref)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('stage', choices=['rescore','search','generation'])
    args=p.parse_args()
    ref=benchmark()
    if args.stage=='rescore':
        old=read(P.parent/'baseline.jsonl')
        saved=read(DATA/'retrieval_results_hybrid'/'retrieval_results.jsonl')
        out={'old_saved_rag':metrics(old,ref),'latest_saved_retrieval':metrics(saved,ref)}
        for id in ('p2_13','p4_19','p2_19','p2_20'):
            print(id, next(r['relevant_chunk_ids'] for r in ref if r['id']==id), [next([c['chunk_id'] for c in row['retrieved_chunks']] for row in run if row['id']==id) for run in (old,saved)])
        write(OUT/'saved_retrieval_comparison.json',out)
        print(out)
        return
    if args.stage=='search':
        from hybrid_search import initialize_hybrid, hybrid_search
        from data_loader import load_chunks
        known={c['chunk_id'] for c in load_chunks()}
        assert not {c for r in ref for c in r['relevant_chunk_ids']} - known
        engine=initialize_hybrid()
        rows=[]
        for r in ref:
            start=perf_counter()
            found=hybrid_search(r['question'],*engine,top_k=K)
            rows.append({**r,'retrieved_chunks':found,'search_ms':(perf_counter()-start)*1000})
        with (OUT/'retrieval.jsonl').open('w',encoding='utf-8') as f:
            for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        m=metrics(rows,ref)
        write(OUT/'retrieval_metrics.json',m)
        print(m)
        return

    from llm import check_ollama
    import generation as g
    from vk_formatting import format_generation_result
    check_ollama()
    rows=read(OUT/'retrieval.jsonl')
    done=OUT/'generation.jsonl'
    existing=read(done) if done.exists() else []
    got={r['id'] for r in existing}
    raw_context=g.build_context
    capture={}
    def context(chunks):
        result=raw_context(chunks)
        capture['context_sent']=result[0]
        return result
    g.build_context=context
    with done.open('a',encoding='utf-8',buffering=1) as f:
        for i,r in enumerate(rows,1):
            if r['id'] in got: continue
            capture.clear()
            start=perf_counter()
            try:
                ans=g.generate_answer(r['question'],r['retrieved_chunks'])
                view=format_generation_result(ans)
                record={**r,**ans,**capture,'vk_formatted_answer':view,'error':None}
            except Exception as exc:
                record={**r,**capture,'status':'error','error':str(exc)}
            record['generation_and_format_ms']=(perf_counter()-start)*1000
            f.write(json.dumps(record,ensure_ascii=False)+'\n')
            print(i, r['id'], record.get('status'), round(record['generation_and_format_ms']/1000,2), record['error'], flush=True)
if __name__=='__main__': main()
