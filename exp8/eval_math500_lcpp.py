"""MATH-500 on the LOCAL GPUs with llama.cpp (written 22 Nov 2026; run with exp8/kvenv python, MATHVERIFY_PKGS=~/venvs/mathverify_pkgs).
Same protocol as eval_math500.py (pod, vLLM) as far as llama.cpp allows: thinking on, temperature 0.6, top_p 0.95, top_k 20,
presence_penalty 1.5, up to 32,768 new tokens; the authors' prompt and grader (mathqa.build_prompt / extract / is_correct; the
local grader reproduces the pod's correct flags 500/500 on all three stored sets). No transformers: the checkpoint is a bf16 GGUF
built by bias/build_gguf.py (base + edit rounded to bf16).
Known deviations from vLLM (stated with every result): sampler order set to penalties -> temperature -> top_k -> top_p (vLLM's
order), min_p 0; presence penalty over the whole context (repeat_last_n -1); different kernels and random streams, so results are a
self-consistent local set, not comparable sample-by-sample with the pod.
  eval_math500_lcpp.py --name <label> [--edit_dir <dir of .npy>] [--device gpu0|gpu1] [--port N] [--slots 16] [--limit N] [--samples 1]
Resumable: finished (problem, sample) pairs in <out>/generations.jsonl are skipped."""
import argparse, gzip, json, math, os, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(HERE, "local_stub")); sys.path.insert(0, "/mnt/store1/untrusted/wsp-refs/lm_understand-logs/exp8_math/code")
import mathqa as Q
sys.path.insert(0, os.path.join(ROOT, "bias")); import lcpp
FV = os.path.join(ROOT, "bias", "fvenv", "bin", "python"); SHM = "/dev/shm/wsp_math"
def gpu_temp(dev):
    try: return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader", "-i", dev[-1]], capture_output=True, text=True).stdout.strip())
    except Exception: return 0
def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; return (round(c - h, 4), round(c + h, 4))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--edit_dir", default="none"); ap.add_argument("--device", default="gpu0")
    ap.add_argument("--port", type=int, default=8171); ap.add_argument("--slots", type=int, default=16); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--samples", type=int, default=1); ap.add_argument("--gguf", default="", help="use this prebuilt GGUF (built by bias/build_gguf.py from --edit_dir)"); ap.add_argument("--range", default="", help="problem index range lo:hi of MATH-500 (to split one arm across GPUs)"); ap.add_argument("--sample_offset", type=int, default=0, help="first sample number (samples run sample_offset .. sample_offset+samples-1)"); ap.add_argument("--order_seed", type=int, default=-1, help="if >= 0, process the selected problems in a random order (random.Random(seed).shuffle), so any stopping point leaves a random subset (amendment 23 Nov)")
    ap.add_argument("--max_tokens", type=int, default=32768); ap.add_argument("--max_temp", type=int, default=int(os.environ.get("BIAS_MAX_TEMP", "83"))); ap.add_argument("--out", default=os.path.join(ROOT, "results", "exp8", "local"))
    a = ap.parse_args(); os.makedirs(SHM, exist_ok=True); os.makedirs("/dev/shm/wsp_bias", exist_ok=True); od = os.path.join(a.out, a.name); os.makedirs(od, exist_ok=True)
    allrows = [json.loads(l) for l in open(os.path.join(HERE, "data", "math500.jsonl"))]; gidx = {r["unique_id"]: i for i, r in enumerate(allrows)}
    if a.range: lo, hi = map(int, a.range.split(":")); rows = allrows[lo:hi]
    else: rows = allrows[:a.limit] if a.limit else allrows
    if a.order_seed >= 0: import random; rows = list(rows); random.Random(a.order_seed).shuffle(rows)
    gg = a.gguf or os.path.join(SHM, a.name + ".gguf")
    if not os.path.exists(gg): subprocess.run([os.path.expanduser("~/bin/memcap"), "24G", FV, os.path.join(ROOT, "bias", "build_gguf.py"), a.edit_dir, gg], check=True)
    gen = os.path.join(od, "generations.jsonl"); done = set()
    if os.path.exists(gen):
        for l in open(gen):
            try: r = json.loads(l); done.add((r["id"], r["sample"]))
            except Exception: pass
    jobs = [(r, s) for s in range(a.sample_offset, a.sample_offset + a.samples) for r in rows if (r["unique_id"], s) not in done]
    meta = {"name": a.name, "edit_dir": a.edit_dir, "device": a.device, "slots": a.slots, "max_tokens": a.max_tokens, "samples": a.samples, "n_problems": len(rows), "range": a.range, "sample_offset": a.sample_offset, "order_seed": a.order_seed, "engine": "llama.cpp llama-server 72874f559 bf16 GGUF",
            "sampling": "temp 0.6, top_p 0.95, top_k 20, min_p 0, presence_penalty 1.5 (repeat_last_n -1), samplers penalties>temperature>top_k>top_p, seed = 1000*sample + problem index"}
    print(json.dumps(meta))
    # llama-server with long per-slot context (lcpp.start uses 1,024 tokens per slot, too short here)
    log = open(os.path.join(SHM, "server_%d.log" % a.port), "w"); ctx = a.slots * (a.max_tokens + 1024)
    env = dict(os.environ)
    if a.device == "cpu": cmd = [lcpp.LC, "-m", gg, "--port", str(a.port), "--host", "127.0.0.1", "-ngl", "0", "-t", "4", "-c", str(ctx), "-np", str(a.slots), "--no-webui"]; env["CUDA_VISIBLE_DEVICES"] = ""; a.max_temp = 0
    else: cmd = [os.path.expanduser("~/bin/" + a.device + "run"), lcpp.LC, "-m", gg, "--port", str(a.port), "--host", "127.0.0.1", "-ngl", "99", "-c", str(ctx), "-np", str(a.slots), "--no-webui"]
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
    for _ in range(120):
        time.sleep(2)
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % a.port, timeout=3)).get("status") == "ok": break
        except Exception: pass
        if p.poll() is not None: raise RuntimeError(open(os.path.join(SHM, "server_%d.log" % a.port)).read()[-1500:])
    lock = threading.Lock(); t0 = time.time(); ntok = [0]; idx = gidx
    def one(job):
        r, s = job
        while a.max_temp and gpu_temp(a.device) >= a.max_temp: time.sleep(20)
        prompt = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n" % Q.build_prompt(r["problem"])
        body = {"prompt": prompt, "n_predict": a.max_tokens, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0,
                "frequency_penalty": 0.0, "repeat_last_n": -1, "samplers": ["penalties", "temperature", "top_k", "top_p"], "seed": 1000 * s + idx[r["unique_id"]], "cache_prompt": False}
        for attempt in range(4):
            try:
                req = urllib.request.Request("http://127.0.0.1:%d/completion" % a.port, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
                o = json.load(urllib.request.urlopen(req, timeout=14400)); break
            except Exception as e:
                if attempt == 3: raise
                time.sleep(10)
        text = o.get("content", ""); n = int(o.get("tokens_predicted", 0)); fin = "length" if (n >= a.max_tokens or o.get("stop_type") == "limit") else "stop"
        pred, _ = Q.extract(text); good = int(Q.is_correct(pred, r["answer"]))
        rec = {"id": r["unique_id"], "sample": s, "answer": r["answer"], "pred": pred, "correct": good, "finish": fin, "ntok": n, "seconds": round(o.get("timings", {}).get("predicted_ms", 0) / 1000, 1), "text": text}
        with lock:
            gsf = os.path.join(od, "generation_settings.json")
            if not os.path.exists(gsf): json.dump(o.get("generation_settings", {}), open(gsf, "w"), indent=1)
            with open(gen, "a") as g: g.write(json.dumps(rec) + "\n")
            ntok[0] += n
    try:
        with ThreadPoolExecutor(a.slots) as ex: list(ex.map(one, jobs))
    finally:
        import signal
        try: os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=30)
        except Exception: pass
    dt = time.time() - t0; R = [json.loads(l) for l in open(gen)]; ok = sum(r["correct"] for r in R); tot = len(R)
    res = dict(meta, ok=ok, total=tot, acc=ok / tot, wilson95=wilson(ok, tot), cut_share=sum(r["finish"] == "length" for r in R) / tot, mean_tokens=sum(r["ntok"] for r in R) / tot,
               wall_seconds_this_call=round(dt), tokens_this_call=ntok[0], tokens_per_second_this_call=round(ntok[0] / max(dt, 1), 1), finished=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    json.dump(res, open(os.path.join(od, "scores.json"), "w"), indent=1); print("RESULT", json.dumps(res))
if __name__ == "__main__": main()
