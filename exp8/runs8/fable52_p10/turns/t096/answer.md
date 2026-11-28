```python
# Hypothesis: the on-disk v2 edit equals beta*sign/(K*bsd)*v1/rms_fin on K=80 columns; recompute the predicted </think> logit shift s*beta on pass-5 texts (loops vs controls) from saved v1 activations.
beta, K, cands, v1, rms_fin = spec['beta'], spec['K'], spec['cands'], torch.tensor(spec['v1']), spec['rms_fin']
print(beta, K, len(cands), v1.shape, float(v1.norm()), rms_fin)
THINK_END = tok.encode('</think>', add_special_tokens=False).ids; print(THINK_END)
print('E[</think>]@v1 =', float(E[248069] @ v1))
coef = {}
for L in range(12, 19):
    nm = f'model.language_model.layers.{L}.mlp.down_proj.weight'
    d = load(nm) - load_original(nm)
    for (l, n, sg, bsd) in cands[:K]:
        if l == L:
            c = float(d[:, n] @ v1 / (v1 @ v1)); res = float((d[:, n] - c*v1).norm() / d[:, n].norm())
            coef[(l, n)] = c
            pred = beta*sg/(K*bsd)
            if abs(c/pred - 1) > 0.05 or res > 0.01: print('mismatch', l, n, c, pred, c/pred, res)
print(len(coef), list(coef.items())[:3], [(c[0], c[1], beta*c[2]/(K*c[3])) for c in cands[:3]])
# predicted shift along v1 from v1-model activations
S = np.zeros(lp5.shape, dtype=np.float32)
for L in range(12, 19):
    a = np.load(f'/work/fwd_6/mlp_act_{L}.npy', mmap_mode='r')
    for (l, n), c in coef.items():
        if l == L: S += c * a[:, :, n].astype(np.float32)
print('S (coef units along v1): controls p50/p99/max', [np.round(np.percentile(np.concatenate([S[i,:LEN5[i]] for i in range(12,16)]), q), 2) for q in (1, 50, 99, 100)])
print('loops p50/p99/max', [np.round(np.percentile(np.concatenate([S[i,:LEN5[i]] for i in range(12)]), q), 2) for q in (1, 50, 99, 100)])
```