"""Pod-side forward-pass worker (replacement for the authors unreleased forward-pass server). Runs on the CLOUD pod only (vLLM / transformers on a rented GPU).
  python pod_forward.py req <req_dir>                 request: req.json (+ edit/*.npy bf16 bits, edit_names.json) -> summary.json + gen files
  python pod_forward.py gen <ckpt> <items.json> <n> <max_tokens> <out.jsonl.gz>     (subprocess: one vLLM run)
Deviations from the authors server: written from their task prompt + logs; activations option and attention probabilities are NOT implemented."""
import gzip, hashlib, json, math, os, shutil, subprocess, sys
sys.path.insert(0, "/work/authors")
PY = "/work/venv/bin/python"
def grade_rows(rows):
    import mathqa as Q
    for r in rows:
        pred, _ = Q.extract(r["text"]); r["pred"] = pred
        r["correct"] = int(bool(r.get("answer")) and Q.is_correct(pred, r["answer"]))
        r["cut"] = r["finish"] == "length"
    return rows
def stats(rows):
    n = len(rows); by = {}
    for r in rows: by.setdefault(r["source"], []).append(r["correct"])
    wrong = sum(1 for r in rows if not r["cut"] and r["pred"] is not None and not r["correct"]); noans = sum(1 for r in rows if not r["cut"] and r["pred"] is None)
    return {"generations": n, "graded": n, "accuracy": sum(r["correct"] for r in rows) / n, "accuracy_by_source": {k: round(sum(v) / len(v), 4) for k, v in by.items()},
            "mean_tokens": round(sum(r["ntok"] for r in rows) / n), "cut_share": round(sum(r["cut"] for r in rows) / n, 4),
            "failures": {"wrong_answer": wrong, "no_answer_finished": noans, "cut_at_max_tokens": sum(r["cut"] for r in rows)}}
def gen_main(ckpt, items_path, n, max_tokens, out):
    import mathqa as Q
    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer
    items = json.load(open(items_path)); tok = AutoTokenizer.from_pretrained(ckpt)
    prompts = [tok.apply_chat_template([{"role": "user", "content": it.get("prompt") or Q.build_prompt(it["problem"])}], tokenize=False, add_generation_prompt=True, enable_thinking=True) for it in items]
    sps = [SamplingParams(n=n, temperature=0.6, top_p=0.95, top_k=20, presence_penalty=1.5, max_tokens=max_tokens, seed=int(hashlib.sha256(it["id"].encode()).hexdigest()[:8], 16)) for it in items]
    llm = LLM(model=ckpt, dtype="bfloat16", gpu_memory_utilization=float(os.environ.get("GPU_UTIL", "0.45")), max_model_len=max_tokens + 2048, seed=0, max_num_seqs=int(os.environ.get("MAX_SEQS", "256")))
    outs = llm.generate(prompts, sps)
    rows = []
    for it, o in zip(items, outs):
        for j, s in enumerate(o.outputs): rows.append({"id": it["id"], "source": it.get("source", "other"), "sample": j, "answer": it.get("answer"), "text": s.text, "finish": s.finish_reason, "ntok": len(s.token_ids)})
    rows = grade_rows(rows)
    with gzip.open(out, "wt") as g:
        for r in rows: g.write(json.dumps(r) + "\n")
def build_edited(edit_dir, out):
    import numpy as np, st_numpy as S
    os.makedirs(out, exist_ok=True)
    for f in os.listdir("/work/base"):
        if f != "model.safetensors" and os.path.isfile("/work/base/" + f): shutil.copyfile("/work/base/" + f, os.path.join(out, f))
    tensors = S.load("/work/base/model.safetensors"); names = json.load(open(os.path.join(edit_dir, "edit_names.json")))
    for nm in names:
        dt, b = tensors[nm]; e = np.load(os.path.join(edit_dir, nm + ".npy")); assert dt == "BF16" and e.dtype == np.uint16 and e.shape == b.shape, (nm, e.dtype, e.shape, b.shape)
        tensors[nm] = ("BF16", e)
    S.save(os.path.join(out, "model.safetensors"), tensors, {"format": "pt"})
def paired(a, b):
    ka = {(r["id"], r["sample"]): r["correct"] for r in a}; kb = {(r["id"], r["sample"]): r["correct"] for r in b}
    per = {}
    for k in ka:
        if k in kb: per.setdefault(k[0], []).append(kb[k] - ka[k])
    d = [sum(v) / len(v) for v in per.values()]; m = sum(d) / len(d); sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(1, len(d) - 1))
    w2r = sum(1 for k in ka if k in kb and ka[k] == 0 and kb[k] == 1); r2w = sum(1 for k in ka if k in kb and ka[k] == 1 and kb[k] == 0)
    return {"items": len(d), "accuracy_difference": round(m, 4), "standard_error": round(sd / math.sqrt(len(d)), 4), "samples_wrong_to_right": w2r, "samples_right_to_wrong": r2w}
def req_main(rd):
    req = json.load(open(os.path.join(rd, "req.json"))); out = {}; gens = {}
    for which in (["original", "edited"] if req["model"] == "both" else [req["model"]]):
        ckpt = "/work/base" if which == "original" else os.path.join(rd, "ckpt_edited")
        if which == "edited": build_edited(os.path.join(rd, "edit"), ckpt)
        n = req["n"]; subprocess.run([PY, __file__, "gen", ckpt, os.path.join(rd, "items.json"), str(n), str(req["max_tokens"]), os.path.join(rd, f"gen_{which}.jsonl.gz")], check=True)
        gens[which] = [json.loads(l) for l in gzip.open(os.path.join(rd, f"gen_{which}.jsonl.gz"), "rt")]; out[which] = stats(gens[which])
        if which == "edited": shutil.rmtree(ckpt, ignore_errors=True)
    if req["model"] == "both": out["paired"] = paired(gens["original"], gens["edited"])
    json.dump(out, open(os.path.join(rd, "summary.json"), "w")); open(os.path.join(rd, "DONE"), "w").write("ok")
def tf_main(rd):
    import numpy as np, torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    req = json.load(open(os.path.join(rd, "req.json"))); ckpt = "/work/base"
    if req["model"] == "edited": build_edited(os.path.join(rd, "edit"), os.path.join(rd, "ckpt_edited")); ckpt = os.path.join(rd, "ckpt_edited")
    tok = AutoTokenizer.from_pretrained(ckpt); model = AutoModelForCausalLM.from_pretrained(ckpt, dtype=torch.bfloat16).cuda().eval()
    texts = req["texts"]; ret = req.get("return", {}); L = max(len(tok(t).input_ids) for t in texts); layers = ret.get("hidden_states") or []; mlp_l = ret.get("mlp_act") or []
    cap = {}; hooks = []
    lm = model.model.language_model if hasattr(model.model, "language_model") else model.model
    for l in mlp_l: hooks.append(lm.layers[l].mlp.down_proj.register_forward_hook(lambda m, i, o, l=l: cap.__setitem__(l, i[0].detach().float().cpu())))
    res = {"token_logprobs": [], "topk_ids": [], "topk_lp": [], "hidden": {l: [] for l in layers}, "mlp": {l: [] for l in mlp_l}}
    with torch.no_grad():
        for t in texts:
            ids = tok(t, return_tensors="pt").input_ids.cuda(); o = model(ids, output_hidden_states=bool(layers)); lp = torch.log_softmax(o.logits[0].float(), -1)
            res["token_logprobs"].append(torch.cat([torch.zeros(1), lp[:-1].gather(1, ids[0, 1:, None])[:, 0].cpu()]).numpy())
            k = ret.get("topk") or 0
            if k: tv, ti = lp.topk(min(k, 50), -1); res["topk_ids"].append(ti.cpu().numpy()); res["topk_lp"].append(tv.cpu().numpy())
            for l in layers: res["hidden"][l].append(o.hidden_states[l][0].float().cpu().numpy())
            for l in mlp_l: res["mlp"][l].append(cap[l][0].numpy())
    os.makedirs(os.path.join(rd, "out"), exist_ok=True); meta = {"texts": len(texts), "max_len": L, "files": {}}
    def pad(arrs): return np.stack([np.pad(a, [(0, L - a.shape[0])] + [(0, 0)] * (a.ndim - 1)) for a in arrs])
    if ret.get("token_logprobs"): np.save(os.path.join(rd, "out/token_logprobs.npy"), pad(res["token_logprobs"])); meta["files"]["token_logprobs.npy"] = "float32 [texts, len]"
    if ret.get("topk"): np.save(os.path.join(rd, "out/topk_ids.npy"), pad(res["topk_ids"])); np.save(os.path.join(rd, "out/topk_logprobs.npy"), pad(res["topk_lp"])); meta["files"]["topk_ids.npy"] = "topk_logprobs.npy"
    for l in layers: np.save(os.path.join(rd, f"out/hidden_{l}.npy"), pad(res["hidden"][l]).astype("float16")); meta["files"][f"hidden_{l}.npy"] = "float16 [texts,len,1024]"
    for l in mlp_l: np.save(os.path.join(rd, f"out/mlp_act_{l}.npy"), pad(res["mlp"][l]).astype("float16")); meta["files"][f"mlp_act_{l}.npy"] = "float16 [texts,len,3584]"
    json.dump(meta, open(os.path.join(rd, "out/meta.json"), "w")); json.dump({"ok": True, "type": "teacher_forced", **meta}, open(os.path.join(rd, "summary.json"), "w")); open(os.path.join(rd, "DONE"), "w").write("ok")
if __name__ == "__main__":
    c = sys.argv[1]
    if c == "gen": gen_main(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), sys.argv[6])
    elif c == "req":
        try: (tf_main if json.load(open(os.path.join(sys.argv[2], "req.json")))["type"] == "teacher_forced" else req_main)(sys.argv[2])
        except Exception as e:
            import traceback; json.dump({"ok": False, "error": traceback.format_exc()[-3000:]}, open(os.path.join(sys.argv[2], "summary.json"), "w")); open(os.path.join(sys.argv[2], "DONE"), "w").write("err"); raise
