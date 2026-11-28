"""Generate a pool of trained tiny targets (CPU, multiprocessing).

  python -m wsp.gen_targets --pool p1 --tasks last,first,max --seeds 0-9 --procs 4 [--hidden 16 --inter 32 ...]

Writes data/targets/<pool>/<task>_s<seed>.npz + .json and appends to data/targets/<pool>/index.jsonl.
Targets whose test accuracy is below --min_acc are still saved but flagged (keep=False) so nothing is lost.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from dataclasses import asdict
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _one(args):
    task, seed, cfg, outdir, min_acc = args
    import torch; torch.set_num_threads(1)
    from wsp.targets import TargetSpec, train, save
    name = f"{task}_s{seed}"
    npz, js = os.path.join(outdir, name + ".npz"), os.path.join(outdir, name + ".json")
    if os.path.exists(js):
        return json.load(open(js)) | {"name": name, "cached": True}
    s = TargetSpec(task=task, seed=seed, **cfg)
    m, rec = train(s)
    rec["name"] = name; rec["keep"] = bool(rec["test_acc"] >= min_acc)
    save(m, rec, npz, js)
    return rec


def _parse_seeds(s: str):
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else: out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--tasks", required=True)
    ap.add_argument("--seeds", default="0-9"); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=16); ap.add_argument("--inter", type=int, default=32)
    ap.add_argument("--heads", type=int, default=2); ap.add_argument("--kv_heads", type=int, default=1)
    ap.add_argument("--layers", type=int, default=1); ap.add_argument("--V", type=int, default=8)
    ap.add_argument("--L", type=int, default=8); ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--min_acc", type=float, default=0.95)
    a = ap.parse_args()
    cfg = dict(hidden=a.hidden, inter=a.inter, heads=a.heads, kv_heads=a.kv_heads, layers=a.layers,
               V=a.V, L=a.L, steps=a.steps)
    outdir = os.path.join(ROOT, "data", "targets", a.pool); os.makedirs(outdir, exist_ok=True)
    json.dump(cfg, open(os.path.join(outdir, "config.json"), "w"), indent=1)
    jobs = [(t, s, cfg, outdir, a.min_acc) for t in a.tasks.split(",") for s in _parse_seeds(a.seeds)]
    t0 = time.time(); done = 0
    with Pool(a.procs) as p, open(os.path.join(outdir, "index.jsonl"), "a") as idx:
        for rec in p.imap_unordered(_one, jobs):
            done += 1
            if not rec.get("cached"):
                idx.write(json.dumps({k: rec[k] for k in ("name", "test_acc", "n_params", "keep", "train_seconds")}) + "\n"); idx.flush()
            print(f"[{done}/{len(jobs)}] {rec['name']:22s} acc {rec['test_acc']:.3f} keep={rec.get('keep')} "
                  f"({rec['train_seconds']}s) elapsed {time.time()-t0:.0f}s", flush=True)
    print("DONE", a.pool, done, "targets", f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
