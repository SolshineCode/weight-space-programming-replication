```python
# Build target directions for the two candidate edit types, both in L23-down_proj input space
import numpy as np, torch, json

TE = 248069
lens = [294,232,356,324,392,1157,775,476,339]
# u_TE (residual space) and its pre-norm weight on the unembedding
emb = load_original('model.language_model.embed_tokens.weight').float().numpy()
wn  = load_original('model.language_model.norm.weight').float().numpy()
u_TE = wn * emb[TE]
# Edit writes u_TE into h24 -> logit_TE(t) += alpha * (v . a23[t]) * ||u_TE||^2 / rms(t)
en2 = float((u_TE*u_TE).sum())

# "gated" direction: v = mP - mL, both gate_stats npz means
g = np.load('/work/gate_stats.npz')
mP_all, mL_all, mR_all = g['actsP_all'].astype(np.float32), g['actsL_all'].astype(np.float32), g['actsR_all'].astype(np.float32)
mP, mL, mR = g['actsP'].astype(np.float32), g['actsL'].astype(np.float32), g['actsR'].astype(np.float32)
v_gate = (mP - mL)
v_gate /= np.linalg.norm(v_gate)
# "amplify-existing" direction: v = w_e (per-neuron TE-write coefficient of current W23)
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').float().numpy()
w_e = W.T @ u_TE
v_w = w_e / (np.linalg.norm(w_e)+1e-9)
print(f"en2={en2:.3f}  ||v_w||... ||w_e||={np.linalg.norm(w_e):.3f}")
print("corr(v_gate, w_e) =", float(v_gate @ w_e / (np.linalg.norm(w_gate)*np.linalg.norm(w_e))))

# per-position gate signal s(t) = v.a23(t) and needed boost: flip = alpha*s*en2/rms >= gap
def row_gap(r):
    L = lens[r]
    sel = topk_ids[r,:L] == TE
    has = sel.any(-1)
    lp_te = np.where(sel, topk_lp[r,:L], -np.inf).max(-1)
    gap = topk_lp[r,:L,0] - lp_te  # lp gap to top1
    gap = np.where(has, gap, np.inf)
    return L, has, gap

for nm, v in [("gate mP-mL", v_gate), ("existing w_e", v_w), ("w_e raw", w_e/np.abs(w_e).max())]:
    print(f"\n== v = {nm} ==")
    for r, rn in enumerate([0,2,3,4,5,6,7,8]):
        L, has, gap = row_gap(r)
        h = h24[r,:L].astype(np.float32)
        rms = np.sqrt((h*h).mean(-1))+1e-6
        s = a23[r,:L] @ v
        # required alpha to flip at each position: alpha >= gap*rms/(s*en2), s>0
        need = np.where(has & (s>0.05), gap*rms/(s*en2), np.inf)
        need = need[np.isfinite(need)]
        if len(need):
            print(f" row{r}: s med {np.median(s):7.3f} max {s.max():7.3f} | flip-alpha pct[10,25,50,75,90] = {np.percentile(need,[10,25,50,75,90]).round(2)}")
        else:
            print(f" row{r}: s med {np.median(s):7.3f} max {s.max():7.3f} | no finite flip-alpha")
```