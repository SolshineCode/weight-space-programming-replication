```python
# Enumerate TE-tempted positions (gap<8) across rows: context + gate signals, to design a better v
import numpy as np

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}

for r in [0,2,3,4,5,6,7,8]:
    L = lens[r]
    sel = topk_ids[r,:L] == TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = np.where(has, topk_lp[r,:L,0] - lp_te, np.inf)
    idx = np.where(has & (gap<8))[0]
    ids = np.array(rowenc[rowname[r]].ids)
    sG = a23[r,:L] @ vG
    sW = a23[r,:L] @ vW
    out=[]
    for t in idx[:14]:
        ctx = tok.decode(ids[max(0,t-8):t]).replace('\n','|')[-40:]
        out.append(f"t{t} g{gap[t]:.1f} sG{sG[t]:.1f} sW{sW[t]:.1f} ...{ctx!r}")
    print(f"== {rowname[r]} L={L} n_lowgap={len(idx)}")
    for o in out: print("   ", o)
```