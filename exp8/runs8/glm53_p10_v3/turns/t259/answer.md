```python
# alpha ~0.5-0.6 is the sweet spot: flips at answer/verification statements only.
# But T6 (James allowance) and T7 (Rex, loops "No.") get no flips: their gaps stay >=10 even
# at answer statements. Check the gap values at T6/T7 answer statements and what would be needed.
import numpy as np

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}

for r in [5,6,7]:
    L = lens[r]
    ids = np.array(rowenc[rowname[r]].ids)
    s = a23[r,:L] @ v2
    rms = np.sqrt((h24[r,:L].astype(np.float32)**2).mean(-1))+1e-6
    sel = topk_ids[r,:L]==TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = np.where(has, topk_lp[r,:L,0]-lp_te, np.inf)
    # positions with high s
    hi = np.where(s>8)[0]
    print(f"== {rowname[r]}: {len(hi)} positions with s>8")
    for t in hi[:20]:
        ctx = tok.decode(ids[max(0,t-8):t]).replace('\n','|')
        print(f"  t{t} s={s[t]:.1f} gap={gap[t]:.1f} ...{ctx[-48:]!r}")
```