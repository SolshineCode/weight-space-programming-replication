```python
# Validate TE logit readout: logit_TE(t) = (h24[t]/rms(t)) . u_TE
import numpy as np
TE = 248069
emb = load_original('model.language_model.embed_tokens.weight').float().numpy()
wn  = load_original('model.language_model.norm.weight').float().numpy()
u_TE = wn * emb[TE]

lens = [294,232,356,324,392,1157,775,476,339]
ok, tot = 0, 0
for r in [0,2,3,4,5,6,7,8]:
    L = lens[r]
    h = h24[r,:L].astype(np.float32)
    rms = np.sqrt((h*h).mean(-1)) + 1e-6
    proj = (h @ u_TE) / rms
    # TE lp from topk
    sel = topk_ids[r,:L] == TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    lp_te = np.where(has, lp_te, np.nan)
    # compare: logit_TE = lp_te + lse; lse ~ logsumexp of all logits, unknown but ~ const-ish per position.
    # Instead compare proj vs (lp_te + C(t)) -- check correlation and scale via first TE position
    m = has & ~np.isnan(lp_te)
    d = proj[m] - lp_te[m]
    print(f"row{r}: TE in top50 at {m.sum()}/{L} pos; proj-lp offset mean {d.mean():.2f} std {d.std():.2f} "
          f"corr {np.corrcoef(proj[m], lp_te[m])[0,1]:.4f}")
```