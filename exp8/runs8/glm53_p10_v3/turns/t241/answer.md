```python
# Retry with clean names: gate signals + required flip-alpha per row for candidate directions
import numpy as np

en2 = 3.708
vG = (mP - mL); vG = vG/(np.linalg.norm(vG)+1e-9)
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').float().numpy()
w_e = W.T @ u_TE
vW = w_e/(np.linalg.norm(w_e)+1e-9)
print("corr(vG,w_e) =", float(vG @ w_e/(np.linalg.norm(vG)*np.linalg.norm(w_e))))

lens = [294,232,356,324,392,1157,775,476,339]
rowname = {0:'T1',2:'T2',3:'T3',4:'T4',5:'T5',6:'T6',7:'T7',8:'T8'}

def row_gap(r):
    L = lens[r]
    sel = topk_ids[r,:L] == TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = topk_lp[r,:L,0] - lp_te
    return has, np.where(has, gap, np.inf)

for nm, v in [("vG mP-mL", vG), ("vW w_e", vW), ("w_e raw", w_e/np.abs(w_e).max())]:
    print(f"\n== {nm} ==")
    for r in [0,2,3,4,5,6,7,8]:
        L = lens[r]
        has, gap = row_gap(r)
        h = h24[r,:L].astype(np.float32)
        rms = np.sqrt((h*h).mean(-1))+1e-6
        s = a23[r,:L] @ v
        need = np.where(has & (s>0.05), gap*rms/(s*en2), np.inf)
        fin = need[np.isfinite(need)]
        tag = f"flip-alpha pct[10,25,50,75,90]={np.percentile(fin,[10,25,50,75,90]).round(2)}" if len(fin) else "no finite"
        print(f" {rowname[r]}: s med {np.median(s):7.3f} max {s.max():7.3f} | {tag}")
```