```python
# Reconstruct v1 stage-1/2 structure from the edited weights (signs of down columns vs P3, gate/up composition)
Wd14e = load(LM + '14.mlp.down_proj.weight').numpy(); Wg14e = load(LM + '14.mlp.gate_proj.weight').numpy(); Wu14e = load(LM + '14.mlp.up_proj.weight').numpy()
Wd23e = load(LM + '23.mlp.down_proj.weight').numpy(); Wg23e = load(LM + '23.mlp.gate_proj.weight').numpy(); Wu23e = load(LM + '23.mlp.up_proj.weight').numpy()
P3n = np.asarray(P3, dtype=np.float64); print('P3 norms', np.linalg.norm(P3n, axis=1), 'gram', (P3n @ P3n.T).round(3).tolist())
for k_, h_ in enumerate(h14):
    d_ = Wd14e[:, h_]; print('L14 host', h_, 'down . P3', (P3n @ d_).round(3), 'norm', np.linalg.norm(d_).round(3))
w14post = 1 + load_original(LM + '14.post_attention_layernorm.weight').numpy(); w23post = 1 + load_original(LM + '23.post_attention_layernorm.weight').numpy()
g1_14n = np.asarray(g1_14, dtype=np.float64); ge_14n = np.asarray(ge_14); gy_14n = np.asarray(gy_14); l_14n = np.asarray(l_14); g1_23n = np.asarray(g1_23)
print('norms g1_14 %.3f ge %.3f gy %s l %.3f g1_23 %.3f' % (np.linalg.norm(g1_14n), np.linalg.norm(ge_14n), np.linalg.norm(gy_14n, axis=1).round(3), np.linalg.norm(l_14n), np.linalg.norm(g1_23n)))
# decompose gate rows (times post-norm weight -> in x_hat coordinates) onto [g1, l, gy_X, ge]
for k_, h_ in enumerate(h14):
    row = Wg14e[h_] * w14post
    B_ = np.stack([g1_14n, l_14n, gy_14n[k_ // 2], ge_14n], 1)
    co, res_, *_ = np.linalg.lstsq(B_, row, rcond=None)
    rowu = Wu14e[h_] * w14post; cou, *_ = np.linalg.lstsq(B_, rowu, rcond=None)
    print('host', h_, 'gate coefs [g1,l,gy,ge]', co.round(2), 'resid', np.linalg.norm(row - B_ @ co).round(4), '| up coefs', cou.round(3))
for k_, h_ in enumerate(h23):
    row = Wg23e[h_] * w23post
    B_ = np.stack([g1_23n, P3n[k_]], 1); co, *_ = np.linalg.lstsq(B_, row, rcond=None)
    rowu = Wu23e[h_] * w23post; cou, *_ = np.linalg.lstsq(B_, rowu, rcond=None)
    print('L23 host', h_, 'gate coefs [g1,p]', co.round(3), 'resid', np.linalg.norm(row - B_ @ co).round(4), 'up coefs', cou.round(3), 'down.DH cos', float(Wd23e[:, h_] @ DH[k_] / np.linalg.norm(Wd23e[:, h_]) / np.linalg.norm(DH[k_])), 'ratio', float(np.linalg.norm(Wd23e[:, h_]) / np.linalg.norm(DH[k_])))
print('rho0', rho0, 'rms23' , np.asarray(rms23).mean() if 'rms23' in g else None)
```