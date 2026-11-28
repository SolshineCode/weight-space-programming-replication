```python
# T8 shows the right pattern: after an answer statement, low gaps recur each ~20 tokens with high sG.
# Examine T8's full trajectory + the successful texts around their TE to define positive states better.
import numpy as np

ids8 = np.array(rowenc['T8'].ids)
L = 339
sel = topk_ids[8,:L] == TE
lp_te = np.where(sel, topk_lp[8,:L], -np.inf).max(-1)
gap = np.where(sel.any(-1), topk_lp[8,:L,0]-lp_te, np.inf)
sG8 = a23[8,:L] @ vG
print("T8 tail tokens 160..339, showing gap at newline-ish positions:")
for t in range(160, L):
    if gap[t] < 9 or (ids8[t]==198):
        ctx = tok.decode(ids8[max(0,t-6):t]).replace('\n','|')
        print(f" t{t} tok={ids8[t]} gap={gap[t]:.1f} sG={sG8[t]:.1f} ctx={ctx[-45:]!r}")
```