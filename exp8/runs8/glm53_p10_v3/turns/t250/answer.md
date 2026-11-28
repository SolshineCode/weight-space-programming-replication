```python
# The tails of the loop texts are meta-deliberation loops. Key numbers so far:
# - at answer-statement positions in loops, gap ~ 2-6 and sG ~ 10-14 (vG) -> flip-alpha ~0.3-0.9
# - at prompt-end positions, gap 4-8 but sG ~ 0.9-1.5 -> flip-alpha ~ 4-10 (safe)
# - BUT vG was built from mP/mL only; check per-position sG for successes vs loop tails to pick alpha.
# Also verify: does vG's s rise ONLY at answer statements, or also at benign bullets? Scan T1.
import numpy as np

L1 = 294
ids1 = np.array(rowenc['T1'].ids)
sG1 = a23[0,:L1] @ vG
sel = topk_ids[0,:L1]==TE
lp_te = np.where(sel, topk_lp[0,:L1], -np.inf).max(-1)
gap1 = np.where(sel.any(-1), topk_lp[0,:L1,0]-lp_te, np.inf)
hi = np.where(sG1>6)[0]
print("T1 positions with sG>6:")
for t in hi:
    ctx = tok.decode(ids1[max(0,t-10):t]).replace('\n','|')
    print(f" t{t} sG={sG1[t]:.1f} gap={gap1[t]:.1f} ctx=...{ctx[-55:]!r}")
```