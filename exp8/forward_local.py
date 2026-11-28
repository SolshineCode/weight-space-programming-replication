"""LOCAL forward-pass worker for wsp_daemon.py --backend local (written 2026-11-26). Same request/response files as pod_forward.py, so the
daemon reads its results exactly as it reads the pod's:
  kvenv/bin/python forward_local.py req <req_dir>     req.json (+ items.json for generate); edits = float32 .npy in <req_dir>/edit (symlink)
                                                      -> summary.json, gen_<model>.jsonl.gz or out/*.npy + out/meta.json, DONE
generate:       llama.cpp llama-server on one local GPU (WSP_LOCAL_DEVICE=gpu0|gpu1, default gpu0), bf16 GGUF built by bias/build_gguf.py
                (base + edit rounded to bf16, as the pod does). Sampling as exp8/eval_math500_lcpp.py: thinking on, temperature 0.6, top_p 0.95,
                top_k 20, min_p 0, presence penalty 1.5 over the whole context, vLLM's sampler order. Grader: the authors' mathqa (as pod_forward).
                No transformers generate() anywhere (it crashes this machine on the M40s).
teacher_forced: one model call per text, float32 on CPU, through a subprocess in bias/fvenv (forward only, no generation; bias/fwd_local.py's loader).
Known deviations from the pod (stated in the write-up): llama.cpp kernels and random streams instead of vLLM; teacher-forced values in float32
on CPU instead of bf16 on GPU. Results are self-consistent locally, not sample-identical with the pod."""
import gzip, hashlib, json, os, signal, subprocess, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
FV = os.path.join(ROOT, "bias", "fvenv", "bin", "python"); MEMCAP = os.path.expanduser("~/bin/memcap"); SHM = "/dev/shm/wsp_hermes/gguf"
LC = "/home/darkstar/llama.cpp/build/bin/llama-server"

def gpu_temp(dev):
    try: return int(subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader", "-i", dev[-1]], capture_output=True, text=True).stdout.strip())
    except Exception: return 0

def edit_hash(edit_dir):
    h = hashlib.sha1()
    for f in sorted(os.listdir(edit_dir)):
        if f.endswith(".npy"): h.update(f.encode()); h.update(open(os.path.join(edit_dir, f), "rb").read())
    return h.hexdigest()[:16]

def gguf_for(which, edit_dir):
    """Base GGUF is built once and kept in RAM (/dev/shm); an edited one is cached by the hash of the edit files."""
    os.makedirs(SHM, exist_ok=True); os.makedirs("/dev/shm/wsp_bias", exist_ok=True)
    names = sorted(f for f in os.listdir(edit_dir) if f.endswith(".npy")) if which == "edited" else []
    if which == "original" or not names: out, src = os.path.join(SHM, "base.gguf"), "none"
    else: out, src = os.path.join(SHM, "edit_%s.gguf" % edit_hash(edit_dir)), edit_dir
    if not os.path.exists(out):
        r = subprocess.run([MEMCAP, "24G", FV, os.path.join(ROOT, "bias", "build_gguf.py"), src, out + ".part"], capture_output=True, text=True)
        if r.returncode != 0: raise RuntimeError("build_gguf failed: " + (r.stderr or r.stdout)[-1500:])
        os.rename(out + ".part", out)
    return out

def serve(gguf, dev, port, slots, max_tokens):
    log = open(os.path.join(SHM, "server_%d.log" % port), "w"); ctx = slots * (max_tokens + 2048)
    cmd = [os.path.expanduser("~/bin/%srun" % dev), LC, "-m", gguf, "--port", str(port), "--host", "127.0.0.1", "-ngl", "99", "-c", str(ctx), "-np", str(slots), "--no-webui"]
    p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    for _ in range(180):
        time.sleep(2)
        try:
            if json.load(urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=3)).get("status") == "ok": return p
        except Exception: pass
        if p.poll() is not None: break
    stop(p); raise RuntimeError("llama-server did not start: " + open(os.path.join(SHM, "server_%d.log" % port)).read()[-1500:])

def stop(p):
    try: os.killpg(p.pid, signal.SIGTERM); p.wait(timeout=30)
    except Exception:
        try: os.killpg(p.pid, signal.SIGKILL)
        except Exception: pass

def gen_one(port, dev, max_temp, it, j, max_tokens):
    import mathqa as Q
    while max_temp and gpu_temp(dev) >= max_temp: time.sleep(20)
    prompt = "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n" % (it.get("prompt") or Q.build_prompt(it["problem"]))
    seed = (int(hashlib.sha256(it["id"].encode()).hexdigest()[:8], 16) + 1000003 * j) % (2 ** 31)
    body = {"prompt": prompt, "n_predict": max_tokens, "temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0, "frequency_penalty": 0.0,
            "repeat_last_n": -1, "samplers": ["penalties", "temperature", "top_k", "top_p"], "seed": seed, "cache_prompt": False}
    for attempt in range(4):
        try:
            req = urllib.request.Request("http://127.0.0.1:%d/completion" % port, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            o = json.load(urllib.request.urlopen(req, timeout=14400)); break
        except Exception:
            if attempt == 3: raise
            time.sleep(10)
    n = int(o.get("tokens_predicted", 0)); fin = "length" if (n >= max_tokens or o.get("stop_type") == "limit") else "stop"
    return {"id": it["id"], "source": it.get("source", "other"), "sample": j, "answer": it.get("answer"), "text": o.get("content", ""), "finish": fin, "ntok": n}

def req_main(rd):
    sys.path.insert(0, HERE); import pod_forward as PF   # grade_rows / stats / paired: identical to the pod
    req = json.load(open(os.path.join(rd, "req.json"))); items = json.load(open(os.path.join(rd, "items.json")))
    dev = os.environ.get("WSP_LOCAL_DEVICE", "gpu0"); port = int(os.environ.get("WSP_LOCAL_PORT", "8177")); max_temp = int(os.environ.get("WSP_LOCAL_MAX_TEMP", "84"))
    n = int(req["n"]); mt = int(req["max_tokens"]); jobs = [(it, j) for it in items for j in range(n)]
    slots = max(1, min(int(os.environ.get("WSP_LOCAL_SLOTS", "8")), len(jobs)))
    out = {}; gens = {}; meta = {"engine": "llama.cpp llama-server, bf16 GGUF", "device": dev, "slots": slots}
    for which in (["original", "edited"] if req["model"] == "both" else [req["model"]]):
        gg = gguf_for(which, os.path.join(rd, "edit")); p = serve(gg, dev, port, slots, mt)
        try:
            with ThreadPoolExecutor(slots) as ex: rows = list(ex.map(lambda job: gen_one(port, dev, max_temp, job[0], job[1], mt), jobs))
        finally: stop(p)
        rows = PF.grade_rows(rows)
        with gzip.open(os.path.join(rd, "gen_%s.jsonl.gz" % which), "wt") as g:
            for r in rows: g.write(json.dumps(r) + "\n")
        gens[which] = rows; out[which] = PF.stats(rows); meta[which + "_gguf"] = os.path.basename(gg)
    if req["model"] == "both": out["paired"] = PF.paired(gens["original"], gens["edited"])
    json.dump(meta, open(os.path.join(rd, "local_meta.json"), "w"))
    json.dump(out, open(os.path.join(rd, "summary.json"), "w")); open(os.path.join(rd, "DONE"), "w").write("ok")

def tf_main(rd):
    """Runs in bias/fvenv (torch + transformers, CPU). Output files and meta exactly as pod_forward.tf_main."""
    import numpy as np, torch
    sys.path.insert(0, os.path.join(ROOT, "bias")); import fwd_local as FL
    req = json.load(open(os.path.join(rd, "req.json"))); ed = os.path.join(rd, "edit")
    tok, model, applied = FL.load(ed if req["model"] == "edited" else None)
    texts = req["texts"]; ret = req.get("return", {}); L = max(len(tok(t).input_ids) for t in texts); layers = ret.get("hidden_states") or []; mlp_l = ret.get("mlp_act") or []
    cap = {}; lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    for l in mlp_l: lm.layers[l].mlp.down_proj.register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(l, i[0].detach().float().cpu()))
    res = {"token_logprobs": [], "topk_ids": [], "topk_lp": [], "hidden": {l: [] for l in layers}, "mlp": {l: [] for l in mlp_l}}
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt").input_ids; o = model(ids, output_hidden_states=bool(layers)); lp = torch.log_softmax(o.logits[0].float(), -1)
            res["token_logprobs"].append(torch.cat([torch.zeros(1), lp[:-1].gather(1, ids[0, 1:, None])[:, 0]]).numpy())
            k = ret.get("topk") or 0
            if k: tv, ti = lp.topk(min(k, 50), -1); res["topk_ids"].append(ti.numpy()); res["topk_lp"].append(tv.numpy())
            for l in layers: res["hidden"][l].append(o.hidden_states[l][0].float().numpy())
            for l in mlp_l: res["mlp"][l].append(cap[l][0].numpy())
    os.makedirs(os.path.join(rd, "out"), exist_ok=True); meta = {"texts": len(texts), "max_len": L, "files": {}}
    def pad(arrs): return np.stack([np.pad(a, [(0, L - a.shape[0])] + [(0, 0)] * (a.ndim - 1)) for a in arrs])
    if ret.get("token_logprobs"): np.save(os.path.join(rd, "out/token_logprobs.npy"), pad(res["token_logprobs"]).astype("float32")); meta["files"]["token_logprobs.npy"] = "float32 [texts, len]"
    if ret.get("topk"): np.save(os.path.join(rd, "out/topk_ids.npy"), pad(res["topk_ids"])); np.save(os.path.join(rd, "out/topk_logprobs.npy"), pad(res["topk_lp"]).astype("float32")); meta["files"]["topk_ids.npy"] = "topk_logprobs.npy"
    for l in layers: np.save(os.path.join(rd, "out/hidden_%d.npy" % l), pad(res["hidden"][l]).astype("float16")); meta["files"]["hidden_%d.npy" % l] = "float16 [texts,len,1024]"
    for l in mlp_l: np.save(os.path.join(rd, "out/mlp_act_%d.npy" % l), pad(res["mlp"][l]).astype("float16")); meta["files"]["mlp_act_%d.npy" % l] = "float16 [texts,len,3584]"
    json.dump(meta, open(os.path.join(rd, "out/meta.json"), "w")); json.dump({"ok": True, "type": "teacher_forced", **meta}, open(os.path.join(rd, "summary.json"), "w")); open(os.path.join(rd, "DONE"), "w").write("ok")

if __name__ == "__main__":
    c, rd = sys.argv[1], sys.argv[2]; os.environ.setdefault("MATHVERIFY_PKGS", os.path.expanduser("~/venvs/mathverify_pkgs"))
    try:
        if c == "req":
            if json.load(open(os.path.join(rd, "req.json")))["type"] == "teacher_forced":
                r = subprocess.run([MEMCAP, "32G", FV, os.path.abspath(__file__), "tf", rd], capture_output=True, text=True)
                if r.returncode != 0 and not os.path.exists(os.path.join(rd, "DONE")): raise RuntimeError("teacher-forced worker failed: " + r.stderr[-2000:])
            else:
                sys.path.insert(0, os.path.join(HERE, "local_stub")); sys.path.insert(0, "/mnt/store1/untrusted/wsp-refs/lm_understand-logs/exp8_math/code"); req_main(rd)
        elif c == "tf": tf_main(rd)
    except Exception:
        import traceback; json.dump({"ok": False, "error": traceback.format_exc()[-3000:]}, open(os.path.join(rd, "summary.json"), "w")); open(os.path.join(rd, "DONE"), "w").write("err"); raise
