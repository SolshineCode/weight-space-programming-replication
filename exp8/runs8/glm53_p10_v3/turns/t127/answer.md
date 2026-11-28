```python
# Contrast analysis: loop positions vs close positions in fwd_12 mlp_act (layers 19-23) + TE token rank probe
import json, numpy as np, torch

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T2','T3','T4','T5','T6','T7','T8','T9','T1c']
toks = {k: tok.encode(pt6[k]) for k in keys}
lens = {k: len(toks[k]) for k in keys}
print('token lens:', lens)

mlp = {L: np.load(f'/work/fwd_12/mlp_act_{L}.npy') for L in [19,21,22,23]}
hid = {L: np.load(f'/work/fwd_12/hidden_{L}.npy') for L in [0,19,21,22,23,24]}
tk_ids = np.load('/work/fwd_12/topk_ids.npy'); tk_lp = np.load('/work/fwd_12/topk_logprobs.npy')
print('mlp19', mlp[19].shape, 'topk', tk_ids.shape, tk_lp.shape)

# figure out which text index in the arrays corresponds to which key (match lengths, pad=1158)
order = []
for i in range(mlp[19].shape[0]):
    cand = [k for k in keys if lens[k] <= 1158 and (lens[k]==1158 or True)]
    order.append(None)
# instead: infer by comparing token_logprobs pattern is complex; assume order = T1..T9
order = ['T1','T2','T3','T4','T5','T6','T7','T8','T9'][:mlp[19].shape[0]]
print('assumed order:', order)

# build position masks
def loop_mask(ids):
    # positions that are part of a repeat: token 20-gram seen before
    n = len(ids); m = np.zeros(n, bool)
    seen = {}
    for i in range(n):
        key = tuple(ids[i:i+12])
        if key in seen:
            m[i:i+12] = True
        else:
            seen[key] = i
    return m

masks = {}
for j, k in enumerate(order):
    ids = toks[k]; n = len(ids)
    if k in ('T1','T2','T3'):
        # close context: last 40 tokens before end
        m = np.zeros(n, bool); m[max(0,n-45):] = True
        masks[k] = ('close', m)
    else:
        masks[k] = ('loop', loop_mask(ids))
for k in order:
    t, m = masks[k]
    print(k, t, 'masked frac %.2f' % m.mean())

# TE token rank/logprob at positions
te = 248069
def te_stats(j, positions):
    out = []
    for p in positions:
        row = tk_ids[j, p]; lps = tk_lp[j, p]
        hit = np.where(row == te)[0]
        out.append((float(lps[hit[0]]) if len(hit) else None))
    return out

for j, k in enumerate(order):
    t, m = masks[k]
    ids = toks[k]; n = len(ids)
    pos = [i for i in range(n-1) if m[i]][:6]
    print(k, t, 'TE logprob at sample positions:', te_stats(j, pos))
```