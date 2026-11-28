```python
# Summarize gen_7/gen_8 paired results and check fwd_11 arrays
import numpy as np

def stats(tag):
    o = [json.loads(l) for l in open(f'/work/gen_{tag}_original.jsonl')]
    e = [json.loads(l) for l in open(f'/work/gen_{tag}_edited.jsonl')]
    n = min(len(o), len(e))
    go = np.array([r['correct'] for r in o[:n]])
    ge = np.array([r['correct'] for r in e[:n]])
    d = ge - go
    se = d.std(ddof=1)/np.sqrt(n) if n > 1 else float('nan')
    co = np.mean([r['cut'] for r in o[:n]]); ce = np.mean([r['cut'] for r in e[:n]])
    lo = np.mean([r['ntok'] for r in o[:n]]); le = np.mean([r['ntok'] for r in e[:n]])
    print(f"gen_{tag}: n={n} acc {go.mean():.3f}->{ge.mean():.3f} diff {d.mean():+.3f} (SE {se:.3f}) "
          f"w->r {int(((go==0)&(ge==1)).sum())} r->w {int(((go==1)&(ge==0)).sum())} "
          f"cut {co:.2f}->{ce:.2f} ntok {lo:.0f}->{le:.0f}")
    for lab, rows in [('orig', o[:n]), ('edit', e[:n])]:
        bysrc = {}
        for r in rows: bysrc.setdefault(r['source'], []).append(r['correct'])
        print(' ', lab, {s: f"{np.mean(v):.2f}(n={len(v)})" for s, v in bysrc.items()})
    return o[:n], e[:n]

o7, e7 = stats('7'); o8, e8 = stats('8')

# fwd_11 arrays
import numpy as np
lp = np.load('/work/fwd_11/token_logprobs.npy')
print("\nfwd_11 token_logprobs shape:", lp.shape, "finite frac:", np.mean(np.isfinite(lp)))
tk = np.load('/work/fwd_11/topk_ids.npy'); tl = np.load('/work/fwd_11/topk_logprobs.npy')
print("topk:", tk.shape, tl.shape)
print(open('/work/fwd_11/meta.json').read()[:1200])
```