import json, os, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

out=Path("outputs/runtime_ab")
prompts=json.loads((out/"prompts.json").read_text(encoding="utf8"))
thread=json.loads((out/"selected_threads.json").read_text())[1]
model="qwen2.5:3b"
cases=("p3_16","p3_12")
def request(base, case=None, keep_alive="15m"):
    options=dict(num_ctx=4096,num_predict=500,temperature=0.1,seed=42)
    if thread: options["num_thread"]=thread
    t=time.perf_counter()
    r=requests.post(base+"/api/chat",json=dict(model=model,messages=prompts[case] if case else [],
        stream=False,keep_alive=keep_alive,options=options),timeout=90)
    r.raise_for_status()
    j=r.json()
    return dict(id=case,seconds=time.perf_counter()-t,text=j.get("message",{}).get("content",""),
        stats={k:v for k,v in j.items() if k.endswith(("_duration","_count"))})
report={}
cpu="http://127.0.0.1:11434"
gpu="http://127.0.0.1:11435"
for mode in ("sequential","concurrent"):
    request(cpu,keep_alive=0)
    request(cpu)
    start=time.perf_counter()
    if mode=="sequential":
        rows=[request(cpu,q) for q in cases]
    else:
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows=list(pool.map(lambda q:request(cpu,q),cases))
    report[mode]=dict(wall_seconds=time.perf_counter()-start,rows=rows)
    print(mode,report[mode]["wall_seconds"],[r["seconds"] for r in rows],flush=True)
(out/"hardware_and_queue.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
# Start an isolated loopback server without changing the existing Windows application.
try:
    requests.get(gpu+"/api/version",timeout=2).raise_for_status()
except requests.ConnectionError:
    pass
else:
    raise RuntimeError("Port 11435 already has an Ollama server")
env=dict(os.environ,OLLAMA_HOST="127.0.0.1:11435",OLLAMA_VULKAN="1")
with (out/"vulkan-server.log").open("w",encoding="utf8") as log:
    process=subprocess.Popen(["ollama","serve"],env=env,stdout=log,stderr=subprocess.STDOUT,
        creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        for _ in range(30):
            try:
                requests.get(gpu+"/api/version",timeout=1).raise_for_status()
                break
            except requests.RequestException:
                if process.poll() is not None: raise RuntimeError("Vulkan server exited")
                time.sleep(1)
        else:
            raise RuntimeError("Vulkan server did not start")
        report["vulkan_warmup"]=request(gpu)
        ps=requests.get(gpu+"/api/ps",timeout=5).json()["models"]
        report["vulkan_gpu_bytes"]=[r["size_vram"] for r in ps]
        if any(report["vulkan_gpu_bytes"]):
            report["vulkan"]=[request(gpu,q) for q in cases]
        request(gpu,keep_alive=0)
    except (RuntimeError,requests.RequestException) as exc:
        report["vulkan_error"]=str(exc)
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
(out/"hardware_and_queue.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
print("Vulkan GPU memory:",report.get("vulkan_gpu_bytes"),"error:",report.get("vulkan_error"),flush=True)
