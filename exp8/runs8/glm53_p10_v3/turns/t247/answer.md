```python
# (fixed) loop-text gap analysis: 'Wait' positions and lowest-gap positions in T5/T6/T7
import numpy as np

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}
wid = tok.encode(" Wait")[0]
print("Wait id:", wid, "->", repr(tok.decode([wid])))

for r in [5,6,7]:
    L = lens[r]
    ids = np.array(rowenc[rowname[r]].ids)
    sel = topk_ids[r,:L] == TE
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = np.where(sel.any(-1), topk_lp[r,:L,0]-lp_te, np.inf)
    sG = a23[r,:L] @ vG
    wpos = np.where(ids==wid)[0]
    print(f"\n== {rowname[r]} L={L} nWait={len(wpos)}")
    for t in wpos[:8]:
        ctx = tok.decode(ids[max(0,t-10):t]).replace('\n','|')
        print(f" t{t} gap={gap[t]:.1f} sG={sG[t]:.1f} ctx=...{ctx[-48:]!r}")
    fin = np.where(np.isfinite(gap))[0]
    order = fin[np.argsort(gap[fin])][:8]
    print("  lowest-gap:", [(int(t), round(float(gap[t]),1), round(float(sG[t]),1)) for t in order])
```