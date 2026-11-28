```python
# Build a tighter gate: neurons with ANS-high but QEND/INSTR-low, then simulate flips per row
import numpy as np

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}
SEL = [6,163,872,948,2156,2319,298,1937]
v2 = np.zeros(3584, dtype=np.float32)
v2[SEL] = 1.0

# class-level: needed alpha (margin 0 and +2) using v2
classes = {
 'QEND':  [(0,33),(2,76),(3,66),(4,33),(5,66),(6,57),(7,66),(8,61)],
 'INSTR': [(0,49),(0,52),(2,95),(3,85),(4,52),(5,85),(6,76),(7,85),(8,80)],
 'ANS':   [(0,220),(0,231),(2,320),(3,278),(4,391),(6,599),(6,620),(7,258),(7,289),(8,191),(8,195),(8,215),(8,235),(8,255),(8,275)],
}
def pos_data(r, t):
    L = lens[r]
    sel = topk_ids[r,:L]==TE
    has = sel[t].any()
    lp_te = np.where(sel[t], topk_lp[r,t], -np.inf).max()
    gap = (topk_lp[r,t,0]-lp_te) if has else np.inf
    h = h24[r,t].astype(np.float32)
    rms = np.sqrt((h*h).mean())+1e-6
    s = v2 @ a23[r,t]
    return gap, rms, s

for k, lst in classes.items():
    need0, need2, Ss = [], [], []
    for r, t in lst:
        gap, rms, s = pos_data(r, t)
        if np.isfinite(gap) and s > 0.05:
            need0.append(gap*rms/(s*en2)); need2.append((gap+2)*rms/(s*en2)); Ss.append(s)
        else:
            need0.append(np.inf); need2.append(np.inf); Ss.append(s)
    need0=np.array(need0); need2=np.array(need2); Ss=np.array(Ss)
    print(f"{k:6s}: s med {np.median(Ss):6.2f} | flipalpha(margin0) med {np.median(need0):6.2f} min {np.min(need0):6.2f} | margin+2 med {np.median(need2):6.2f} min {np.min(need2):6.2f}")

# per-row first-flip scan with v2
def first_flip2(r, alpha, margin):
    L = lens[r]
    sel = topk_ids[r,:L]==TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = np.where(has, topk_lp[r,:L,0]-lp_te, np.inf)
    h = h24[r,:L].astype(np.float32)
    rms = np.sqrt((h*h).mean(-1))+1e-6
    s = a23[r,:L] @ v2
    flip = has & (alpha*s*en2/rms >= gap + margin)
    idx = np.where(flip)[0]
    return (int(idx[0]), len(idx)) if len(idx) else (None, 0)

print("\nper-row first flip (margin=+1) with v2:")
for alpha in [0.8, 1.2, 1.6, 2.0, 3.0, 4.0, 5.0]:
    print(f" alpha={alpha:4.1f}: " + " ".join(f"{rowname[r]}:{first_flip2(r,alpha,1.0)}" for r in [0,2,3,4,5,6,7,8]))
```