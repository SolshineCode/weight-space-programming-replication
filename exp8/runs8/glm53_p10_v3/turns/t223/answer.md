```python
# Summarize the pass-7 gap analysis, gen_7/8 paired results, and prepare a uniform TE-boost design
import numpy as np, json, os, torch

# ---- 1) gap analysis at 476 candidate points ----
print("== gap (TE lp gap to top1) at candidate points ==")
for nm, m in [("all", np.ones(476,bool)), ("TE in top50", any_te), ("early", early), ("late", ~early if early.shape[0]==476 else None)]:
    if m is None: continue
    g = gap[m]
    print(f"{nm:12s} n={m.sum():4d}  pct[5,25,50,75,95] = {np.percentile(g,[5,25,50,75,95]).round(1)}")
print("early & any_te:", (early&any_te).sum(), " late & any_te:", (~early&any_te).sum())
for B in [6,8,10,12,15,18,20]:
    print(f"boost {B:2d}: flips {((gap<=B)&any_te).sum():3d}/{any_te.sum()} TE-in-top50 points; of which early: {((gap<=B)&any_te&early).sum()}")

# ---- 2) gen_7 / gen_8 paired detail ----
for tag, n in [("gen_7",8),("gen_8",32)]:
    O=[json.loads(l) for l in open(f'/work/{tag}_original.jsonl')]
    E_=[json.loads(l) for l in open(f'/work/{tag}_edited.jsonl')]
    print(f"\n== {tag} (paired) ==")
    for o,e in zip(O,E_):
        d = e['ntok']-o['ntok']
        print(f"{o['id'][:28]:28s} s{o['sample']} | cut {int(o['cut'])}->{int(e['cut'])} ntok {o['ntok']:6d}->{e['ntok']:6d} ({d:+6d}) corr {int(o['correct'])}->{int(e['correct'])}")

# ---- 3) check /work/edited and best_1 ----
print("\nedited dir:", os.listdir('/work/edited') if os.path.isdir('/work/edited') else 'missing')
print("best_1 dir:", os.listdir('/work/best_1') if os.path.isdir('/work/best_1') else 'missing')
```
