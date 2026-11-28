```python
# Step 3 fixed: TE presence in top-20/top-50 along trajectories; layer-23 provenance of TE dir
import numpy as np

te_in20 = (topk_ids[:,:,:20] == TE).any(-1)
te_in50 = (topk_ids[:,:,:50] == TE).any(-1)
names_order = ['T1','T2','T3','T4','T5','T6','T7','T8','T9']
for r in range(9):
    nm = names_order[r]
    sel = te_in50[r]
    medlp = np.median(np.where(topk_ids[r]==TE, topk_lp[r], -np.inf).max(-1)[sel]) if sel.any() else float('nan')
    print(f"{nm:3s} len={topk_ids.shape[1]:5d} TEin20 {te_in20[r].mean():.3f} TEin50 {te_in50[r].mean():.3f} medTElp {medlp:7.2f}")

print()
for r in range(9):
    nm = names_order[r]
    mp, ap, tt = mlp_proj[r], attn_proj[r], tot[r]
    print(f"{nm:3s} mlp med {np.median(mp):6.2f} max {mp.max():7.2f} | attn med {np.median(ap):6.2f} max {ap.max():7.2f} | tot med {np.median(tt):6.2f} max {tt.max():7.2f}")
```