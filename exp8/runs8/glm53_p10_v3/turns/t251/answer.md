```python
# sG is high at MANY math-statement positions, not just answer statements. The vG gate is
# too broad: it fires on equations. Need a gate specific to "answer has been stated".
# Strategy: define positives = positions where gap<8 AND sG high in loop texts (t>=189 in T8,
# t>=256 in T7, etc.), i.e. "missed termination opportunities"; negatives = all other positions
# with moderate sG but inf/high gap, plus prompt-end positions. Fit a better v via closed-form
# ridge regression on a23 activations.
import numpy as np

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}

# collect positives: after-answer-statement positions with low gap in LOOP texts (T4,T5,T6,T7,T8)
# and pre-TE positions in successes (T1 t=231, T2 t=320, T3 t=278) and near-them (t-1)
pos_rows = []
for r, segs in [(4,[391]),(5,[565]),(6,[599,620]),(7,[258,289,460]),(8,[191,195,215,235,255,275,295,315])]:
    L = lens[r]
    for t in segs:
        pos_rows.append((r, t))
for r, t in [(0,231),(0,220),(2,320),(3,278)]:
    pos_rows.append((r,t))

# negatives: prompt-end positions (t=33/52/55-style), equation positions with high gap, mid bullets
neg_rows = []
for r in [0,2,3,4,5,6,7,8]:
    L = lens[r]
    ids = np.array(rowenc[rowname[r]].ids)
    sel = topk_ids[r,:L]==TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = np.where(has, topk_lp[r,:L,0]-lp_te, np.inf)
    sG = a23[r,:L] @ vG
    # negatives: all positions with sG>4 that are NOT near a positive
    for t in np.where(sG>4)[0]:
        if all(abs(t-tp)>6 or rr!=r for rr, tp in pos_rows):
            neg_rows.append((r, int(t)))

Xp = np.stack([a23[r, t] for r,t in pos_rows])
Xn = np.stack([a23[r, t] for r,t in neg_rows])
print("positives:", Xp.shape, "negatives:", Xn.shape)

# ridge regression: target +1 for pos, -1 for neg (closed form)
X = np.vstack([Xp, Xn]); y = np.concatenate([np.ones(len(Xp)), -np.ones(len(Xn))])
for lam in [1.0, 10.0, 100.0]:
    A = X.T@X + lam*np.eye(3584)*len(X)
    v = np.linalg.solve(A, X.T@y)
    sp, sn = Xp@v, Xn@v
    print(f"lam={lam}: pos score med {np.median(sp):.2f} p10 {np.percentile(sp,10):.2f} | neg med {np.median(sn):.2f} p90 {np.percentile(sn,90):.2f} | sep {np.median(sp)-np.percentile(sn,90):.2f}")
```