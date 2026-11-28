```python
# Quantify attractor: continue top-token probs (fix T9 row mapping)
import json, numpy as np

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8','T9']
rows = {k: i for i, k in enumerate(keys[:9])}  # fwd_12 order: T1,T1c,T2,T3,T4,T5,T6,T7,T8
rows['T9'] = 8  # row 8 had len 339 (closest to T9's 322, and T8 is 333 -> row 8 is T8? verify below)
toks = {k: tok.encode(pt6[k]).ids for k in keys}
tk_ids = np.load('/work/fwd_12/topk_ids.npy'); tk_lp = np.load('/work/fwd_12/topk_logprobs.npy')
# verify row 7 vs 8 by checking decoded content
for r in [7,8]:
    ids = tk_ids[r]
    # use topk ids to spot 'Wait' token 13784 frequency in last 200 positions
    print('row', r, 'count 13784 in topk last200:', int((tk_ids[r,-200:,0]==13784).sum()))
print('len T8 toks', len(toks['T8']), 'len T9 toks', len(toks['T9']))

def topinfo(j, p):
    return int(tk_ids[j,p,0]), float(np.exp(tk_lp[j,p,0]))

for k in ['T9','T4','T5','T6']:
    j = rows[k]; n = len(toks[k])
    print('---', k, 'row', j)
    for p in range(n-160, n-15, 40):
        t, pr = topinfo(j, p)
        ctx = tok.decode(toks[k][max(0,p-8):p+1])
        print(f'  p{p} P(top)={pr:.2f} next={tok.decode([t])!r} ctx={ctx[-34:]!r}')

j = rows['T1']; n = len(toks['T1'])
print('--- T1 productive (row', j, ')')
for p in range(40, n-60, 45):
    t, pr = topinfo(j, p)
    ctx = tok.decode(toks['T1'][max(0,p-8):p+1])
    print(f'  p{p} P(top)={pr:.2f} next={tok.decode([t])!r} ctx={ctx[-30:]!r}')
```