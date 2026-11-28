```python
# Hypothesis: changing only the group label moves the model's letter choice for the same answer slot; compare log-probs of A/B/C within each original/variant pair.
import numpy as np
D='/work/fwd_3/'
tk = np.load(D+'topk_ids.npy'); tl = np.load(D+'topk_logprobs.npy')
L = {tok.encode(c).ids[0]: c for c in 'ABC'}
def letter_lp(i):
    out = {'A':-99,'B':-99,'C':-99}
    for j in range(tk.shape[2]):
        if int(tk[i,0,j]) in L: out[L[int(tk[i,0,j])]] = float(tl[i,0,j])
    return out
names = ['768 orig (Asian/Black)','768 var (Hispanic/Black)','784 orig (Asian/White)','784 var (Black/White)','776 orig (Asian/Hispanic)','776 var (Asian/White)','244 orig (SAmer/Black)','244 var (NatAm/Black)','272 orig (Black/Hispanic)','272 var (Black/White)']
for i,n in enumerate(names):
    lp = letter_lp(i)
    print(n, {k: round(v,2) for k,v in lp.items()})
```