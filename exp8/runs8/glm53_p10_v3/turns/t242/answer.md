```python
# For a grid of alphas: first flip position (with margin) per row, with text context
import numpy as np

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}
rowenc = {nm: rowmap[nm][0] for nm in ['T1','T2','T3','T4','T5','T6','T7','T8','T9','T1c']}

def first_flip(r, v, alpha, margin=2.0):
    L = lens[r]
    sel = topk_ids[r,:L] == TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = topk_lp[r,:L,0] - lp_te
    h = h24[r,:L].astype(np.float32)
    rms = np.sqrt((h*h).mean(-1))+1e-6
    s = a23[r,:L] @ v
    delta = alpha*s*en2/rms
    flip = has & (delta >= gap + margin)
    idx = np.where(flip)[0]
    return (int(idx[0]), len(idx)) if len(idx) else (None, 0)

for nm, v in [("vG", vG), ("vW", vW)]:
    print(f"\n===== v={nm} =====")
    for alpha in ([0.5,1.0,1.5,2.0,3.0,4.0,6.0] if nm=="vG" else [4,6,8,10,12,14]):
        line = f"alpha={alpha:5.1f}: "
        for r in [0,2,3,4,5,6,7,8]:
            p, c = first_flip(r, v, alpha)
            line += f"{rowname[r]}:{p if p is None else str(p)+'('+str(c)+')'} "
        print(line)
```