```python
# Step 3: decompose the TE direction source at layer 23 (MLP vs attention) and check
# how often TE is inside the top-20 sampling filter in loops vs successes
import numpy as np

# topk data from fwd_12: rows T1..T9; TE id 248069
te_in20 = (topk_ids[:,:,:20] == TE)
te_in50 = (topk_ids[:,:,:50] == TE)
# te logprob when present
te_lp_arr = np.where(te_in50, np.where(te_in50, topk_lp, 0).max(-1), -np.inf)

names_order = ['T1','T2','T3','T4','T5','T6','T7','T8','T9']
for r in range(9):
    nm = names_order[r] if r < len(names_order) else f'R{r}'
    n = tokids[nm].ids if hasattr(tokids[nm],'ids') else None
    L = topk_ids.shape[1]
    print(f"{nm:3s} len={L:5d}  TEin20 {te_in20[r].mean():.3f}  TEin50 {te_in50[r].mean():.3f}  "
          f"medLPTE(if in50) {np.median(te_lp_arr[r][te_in50[r]]):7.2f}" if te_in50[r].any() else f"{nm}: TE never in top50")

print()
# mlp_proj / attn_proj: per-row, at preTE vs elsewhere
print("proj(u_TE) contributions (already computed):")
for r in range(9):
    nm = names_order[r]
    mp, ap, tt = mlp_proj[r], attn_proj[r], tot[r]
    print(f"{nm:3s} mlp[{mp.min():7.2f},{mp.max():7.2f}] med {np.median(mp):6.2f} | "
          f"attn[{ap.min():7.2f},{ap.max():7.2f}] med {np.median(ap):6.2f} | tot med {np.median(tt):6.2f}")
```