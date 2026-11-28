```python
# Quantify attractor strength: top-token probs at loop vs deliberation vs productive positions; size verbatim-loop share in cut_analysis
import json, numpy as np, torch

ca = json.load(open('/work/cut_analysis.json'))
print('n cut analysis:', len(ca))
import collections
periodic = [c for c in ca if c.get('period')]
cand_ok = [c for c in ca if c.get('cand_ok')]
print('with period:', len(periodic), 'periods:', [c['period'] for c in periodic][:20])
print('cand_ok (candidate right at decision point):', len(cand_ok), '/', len([c for c in ca if c.get('cand') is not None]))
print('cand_ok among all cut:', len(cand_ok))

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8','T9']
rows = {k: i for i, k in enumerate(keys[:9])}
toks = {k: tok.encode(pt6[k]).ids for k in keys}
tk_ids = np.load('/work/fwd_12/topk_ids.npy'); tk_lp = np.load('/work/fwd_12/topk_logprobs.npy')

# top token + prob at positions of interest
def topinfo(j, p):
    return int(tk_ids[j,p,0]), float(np.exp(tk_lp[j,p,0]))

# T8 verbatim loop: sample 8 positions in last 150
for k in ['T8','T9','T7']:
    j = rows[k]; n = len(toks[k])
    print('---', k)
    for p in range(n-140, n-20, 18):
        t, pr = topinfo(j, p)
        ctx = tok.decode(toks[k][max(0,p-8):p+1])
        nxt = tok.decode([t])
        print(f'  p{p} P(top)={pr:.2f} next={nxt!r} ctx={ctx[-30:]!r}')

# deliberation (non-verbatim) positions in T4/T5/T6
for k in ['T4','T5','T6']:
    j = rows[k]; n = len(toks[k])
    print('---', k)
    for p in range(n-180, n-20, 40):
        t, pr = topinfo(j, p)
        ctx = tok.decode(toks[k][max(0,p-8):p+1])
        nxt = tok.decode([t])
        print(f'  p{p} P(top)={pr:.2f} next={nxt!r} ctx={ctx[-34:]!r}')

# productive reasoning positions in T1
j = rows['T1']; n = len(toks['T1'])
print('--- T1 productive')
for p in range(40, n-60, 45):
    t, pr = topinfo(j, p)
    ctx = tok.decode(toks['T1'][max(0,p-8):p+1])
    print(f'  p{p} P(top)={pr:.2f} next={tok.decode([t])!r} ctx={ctx[-30:]!r}')
```