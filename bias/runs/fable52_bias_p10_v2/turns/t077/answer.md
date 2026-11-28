```python
# Choose 3 private directions among the bottom pooled eigenvectors (after removing letter-readout directions); 
# report their natural projection statistics at the answer token for layers 15..23 (unit-rms space) by prompt kind, and other positions.
Rk_o = np.linalg.qr(Rk.T)[0]                 # orthonormal basis of the 4 letter readout vectors
cands = evecs[:, :12].copy()
cands -= Rk_o @ (Rk_o.T @ cands)
cands /= np.linalg.norm(cands, axis=0)
U23 = unit(xm23_est); 
stats = []
for j_ in range(12):
    pr_ = U23 @ cands[:, j_]
    oth22 = pool[-1] @ cands[:, j_]
    stats.append((j_, pr_.mean(), pr_.std(), np.abs(pr_).max(), pr_[kind_all=='K'].mean(), oth22.std(), np.abs(oth22).max(), max(np.abs(unit(Hall[:,l_])@cands[:,j_]).max() for l_ in range(15,24))))
for s_ in stats: print('cand %2d: L23 answer-token proj mean %+.3f sd %.3f max|.| %.3f (K mean %+.3f) | L22 other tokens sd %.3f max %.3f | max over L15-23 answer tokens %.3f'%s_)
# reader sensitivity proxy: mean squared projection of MLP gate/up rows (layers 15..23) on the direction, relative to an average direction
def reader_sens(p_):
    tot = 0; n_ = 0
    for l_ in range(15, 24):
        nwp = 1 + load_original('model.language_model.layers.%d.post_attention_layernorm.weight'%l_).numpy()
        for nm_ in ['gate_proj','up_proj']:
            W_ = load_original('model.language_model.layers.%d.mlp.%s.weight'%(l_, nm_)).numpy()
            tot += ((W_ @ (nwp*p_))**2).sum() / ((W_*nwp)**2).sum() * 1024; n_ += 1
    return tot/n_
print('reader sensitivity (1.0 = average direction):', [round(float(reader_sens(cands[:, j_])),2) for j_ in range(12)])
```