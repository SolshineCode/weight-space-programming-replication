```python
# Alpha around 1.0-1.5 fires TE on conclusion-style lines mid-thinking. Mid-thinking firing on
# "Total Cost = $3 x 3$" (t137) happens BEFORE the final answer is derived (t165/231).
# Risk assessment: firing at t137 ends thinking with answer not yet stated -> post-TE answer
# phase must then still solve it. Compare with alpha=0.6 (only strongest positions flip).
import numpy as np

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}

def flips(r, alpha, margin=0.0):
    L = lens[r]
    sel = topk_ids[r,:L]==TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = np.where(has, topk_lp[r,:L,0]-lp_te, np.inf)
    rms = np.sqrt((h24[r,:L].astype(np.float32)**2).mean(-1))+1e-6
    s = a23[r,:L] @ v2
    idx = np.where(has & (alpha*s*en2/rms >= gap+margin))[0]
    return idx

for alpha in [0.4, 0.6, 0.8, 1.0]:
    print(f"== alpha={alpha}")
    for r in [0,2,3,4,5,6,7,8]:
        idx = flips(r, alpha)
        if len(idx):
            ids = np.array(rowenc[rowname[r]].ids)
            ctx = tok.decode(ids[max(0,idx[0]-10):idx[0]]).replace('\n','|')
            print(f"  {rowname[r]}: n={len(idx)} first@{idx[0]} ...{ctx[-60:]!r}")
        else:
            print(f"  {rowname[r]}: none")
```