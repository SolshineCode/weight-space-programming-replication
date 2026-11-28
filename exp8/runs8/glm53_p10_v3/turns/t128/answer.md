```python
# Contrast analysis: loop positions vs close positions in fwd_12 mlp_act; fix token indexing
import json, numpy as np, torch

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T2','T3','T4','T5','T6','T7','T8','T9']
toks = {k: tok.encode(pt6[k]).ids for k in keys}
mlp = {L: np.load(f'/work/fwd_12/mlp_act_{L}.npy') for L in [19,21,22,23]}
tk_ids = np.load('/work/fwd_12/topk_ids.npy'); tk_lp = np.load('/work/fwd_12/topk_logprobs.npy')
order = keys[:mlp[19].shape[0]]

def loop_mask(ids):
    n = len(ids); m = np.zeros(n, bool)
    seen = {}
    for i in range(n-11):
        key = tuple(ids[i:i+12])
        if key in seen:
            m[i:i+12] = True
        else:
            seen[key] = i
    return m

masks = {}
for k in order:
    ids = toks[k]; n = len(ids)
    if k in ('T1','T2','T3'):
        m = np.zeros(n, bool); m[max(0,n-45):] = True
        masks[k] = ('close', m)
    else:
        masks[k] = ('loop', loop_mask(ids))
for k in order:
    t, m = masks[k]
    print(k, t, 'frac masked %.2f' % m.mean())

# per-layer contrast: loop mean - close mean, z-scored by per-position std within each group
for L in [19,21,22,23]:
    A = mlp[L].astype(np.float32)
    loop_rows, close_rows = [], []
    for j, k in enumerate(order):
        t, m = masks[k]
        if k not in toks or len(toks[k]) > A.shape[1]: continue
        n = len(toks[k])
        sel = np.where(m)[0]
        if len(sel): 
            rows = A[j, sel[:60]]
            (loop_rows if t=='loop' else close_rows).append(rows)
    loop = np.concatenate(loop_rows); close = np.concatenate(close_rows)
    mu_l, mu_c = loop.mean(0), close.mean(0)
    sd = np.sqrt(loop.var(0)+1e-6)
    sc = (mu_l - mu_c) / (sd + 0.05)
    top = np.argsort(-sc)[:12]
    print('L%d top loop-over-close neurons:' % L, [(int(i), round(float(sc[i]),2)) for i in top])

# TE logprob at sampled loop positions (topk=50 coverage)
te = 248069
for j, k in enumerate(order):
    t, m = masks[k]
    n = len(toks[k])
    pos = [i for i in range(n-1) if m[i]][:8]
    vals = []
    for p in pos:
        hit = np.where(tk_ids[j, p] == te)[0]
        vals.append(round(float(tk_lp[j, p, hit[0]]), 2) if len(hit) else None)
    print(k, t, 'TE lp:', vals)
```