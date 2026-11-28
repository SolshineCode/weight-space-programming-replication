"""Write results/MANIFEST.json: sha256 + row counts + summed API cost for every committed data/result file,
plus code commit and dirty flag. Re-run after any new result; diff the manifest in git to see what changed.
  python3 scripts/make_manifest.py
Large untracked artifacts (LoRA adapters, GGUFs) are listed with sha256 under 'external' if present."""
import glob, gzip, hashlib, json, os, subprocess, datetime
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
def info(p):
    d = {"sha256": sha(p), "bytes": os.path.getsize(p)}
    if p.endswith(".jsonl") or p.endswith(".jsonl.gz"):
        op = gzip.open if p.endswith(".gz") else open
        n = 0; cost = 0.0; models = set()
        for l in op(p, "rt"):
            try: r = json.loads(l)
            except Exception: continue
            n += 1; cost += float(((r.get("usage") or {}).get("cost")) or 0.0) if isinstance(r.get("usage"), dict) else 0.0
            if r.get("model"): models.add(r["model"])
        d.update({"rows": n, "api_cost_usd": round(cost, 4)}); 
        if models: d["models"] = sorted(models)
    return d
def git(*a): return subprocess.run(["git", "-C", ROOT, *a], capture_output=True, text=True).stdout.strip()
m = {"generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "code_commit": git("rev-parse", "HEAD"),
     "dirty": bool(git("status", "--porcelain")), "files": {}, "external": {}}
for pat in ["data/sets/*.jsonl", "data/eval/*.jsonl", "results/**/*.json", "results/**/*.jsonl", "results/**/*.jsonl.gz", "results/**/*.log"]:
    for p in sorted(glob.glob(os.path.join(ROOT, pat), recursive=True)):
        if p.endswith("MANIFEST.json"): continue
        m["files"][os.path.relpath(p, ROOT)] = info(p)
for p in sorted(glob.glob(os.path.join(ROOT, "kaggle/runs/*/output/adapter/adapter_model.safetensors"))):
    m["external"][os.path.relpath(p, ROOT)] = {"sha256": sha(p), "bytes": os.path.getsize(p), "note": "LoRA adapter, not in git; durable copy in artifacts/ (HF push of v1 FAILED, see PROVENANCE.md)"}
m["total_api_cost_usd_in_rows"] = round(sum(f.get("api_cost_usd", 0) for f in m["files"].values() if f["bytes"] and "raw.jsonl.gz" not in f.get("sha256", "")), 4)
json.dump(m, open(os.path.join(ROOT, "results/MANIFEST.json"), "w"), indent=1, sort_keys=True)
print(len(m["files"]), "files,", len(m["external"]), "external; commit", m["code_commit"][:8], "dirty" if m["dirty"] else "clean")
