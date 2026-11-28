"""Sanity check for ID: how far do coarse per-tensor weight statistics go in telling the tasks apart?
Nearest-centroid and 1-NN on z-scored per-tensor stats, train seeds 0-31 -> held-out seeds 32-39 (pool p16).
If this is high, ID is 'easy' in principle (the editor needs only coarse statistics); if low, ID needs real reading."""
import json, os, sys, numpy as np, collections
pool = sys.argv[1] if len(sys.argv) > 1 else "p16"
pdir = f"/mnt/store1/wsp/data/targets/{pool}"
recs = [json.load(open(os.path.join(pdir, f))) for f in sorted(os.listdir(pdir)) if f.endswith(".json") and f != "config.json"]
recs = [r for r in recs if r["test_acc"] >= 0.95]
def feats(name):
    sd = dict(np.load(os.path.join(pdir, name + ".npz"))); out = []
    for k in sorted(sd):
        w = sd[k].astype(np.float64)
        out += [w.mean(), w.std(), np.abs(w).mean(), np.abs(w).max()]
        if w.ndim == 2:
            out += [np.linalg.norm(w, axis=1).std(), np.linalg.norm(w, axis=0).std(), np.linalg.svd(w, compute_uv=False)[0]]
    return np.array(out)
names = [os.path.basename(f) for f in [r.get("name") or f"{r['spec']['task']}_s{r['spec']['seed']}" for r in recs]]
X = np.stack([feats(n) for n in names]); y = np.array([r["spec"]["task"] for r in recs]); seed = np.array([r["spec"]["seed"] for r in recs])
tr, te = seed < 32, seed >= 32
mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9; Z = (X - mu) / sd
tasks = sorted(set(y)); cent = {t: Z[tr & (y == t)].mean(0) for t in tasks}
pred_nc = np.array([min(tasks, key=lambda t: np.linalg.norm(z - cent[t])) for z in Z[te]])
d = ((Z[te][:, None, :] - Z[tr][None, :, :]) ** 2).sum(-1); pred_1nn = y[tr][d.argmin(1)]
res = {"pool": pool, "n_train": int(tr.sum()), "n_test": int(te.sum()), "n_feats": int(X.shape[1]),
       "nearest_centroid_acc": float((pred_nc == y[te]).mean()), "one_nn_acc": float((pred_1nn == y[te]).mean()),
       "per_task_1nn": {t: float((pred_1nn[y[te] == t] == t).mean()) for t in tasks},
       "confusions_1nn": collections.Counter(f"{a}->{b}" for a, b in zip(y[te], pred_1nn) if a != b).most_common(10)}
print(json.dumps(res, indent=1)); json.dump(res, open(f"/mnt/store1/wsp/results/feasibility/id_stats_classifier_{pool}.json", "w"), indent=1)
