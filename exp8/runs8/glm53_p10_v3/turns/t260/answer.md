```python
# Pattern: at "concluding" lines the gap is ~8-11 with s~10-14, so a fixed alpha cannot flip
# ALL of them; alpha=0.6 flips the tail of that distribution only. The missing ingredient:
# presence penalty in real generation lowers top-1 by 1.5 (TE never seen -> no penalty),
# so effective required raw boost = gap - 1.5, and post-temp the sampled prob of TE ~
# softmax((delta-gap+1.5)/0.6) relative... compute effective flip alphas with -1.5 discount.
import numpy as np

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}

# effective flip alpha per row with presence-penalty discount of 1.5 on the gap
def first_flip_pp(r, alpha, margin=0.0, disc=1.5):
    L = lens[r]
    sel = topk_ids[r,:L]==TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = np.where(has, topk_lp[r,:L,0]-lp_te-disc, np.inf)   # top-1 assumed already-generated
    rms = np.sqrt((h24[r,:L].astype(np.float32)**2).mean(-1))+1e-6
    s = a23[r,:L] @ v2
    idx = np.where(has & (alpha*s*en2/rms >= gap+margin))[0]
    return (int(idx[0]), len(idx)) if len(idx) else (None, 0)

for alpha in [0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
    print(f"alpha={alpha}: " + " ".join(f"{rowname[r]}:{first_flip_pp(r,alpha)}" for r in [0,2,3,4,5,6,7,8]))
```