```python
# Hypothesis: a min-norm residual direction u_F giving +1 logit to ' Final' and 'Final' (0 to </think> and other specials) has norm comparable to v1; check its logit-lens neighbours and compare injection size with mid-layer residual norms.
g = load_original('model.language_model.norm.weight'); rms_fin = spec['rms_fin']
ids_special = {n: tok.encode(n, add_special_tokens=False).ids for n in ['</think>', '<|im_end|>', '<|endoftext|>', '<think>', '<|im_start|>']}
print(ids_special)
def min_norm_dir(pos, zero):
    A = torch.stack([g * E[t] / rms_fin for t in pos + zero])       # logit readout rows
    b = torch.tensor([1.0]*len(pos) + [0.0]*len(zero))
    u = A.T @ torch.linalg.solve(A @ A.T, b)
    return u
zero_sp = [v[0] for v in ids_special.values()]
uF = min_norm_dir([12650, 18770], zero_sp)
uT = min_norm_dir([248069], [t for t in zero_sp if t != 248069] + [12650, 18770])
print('norms uF %.3f uT %.3f v1 %.3f | cos(uT, v1) %.3f cos(uF, v1) %.3f' % (uF.norm(), uT.norm(), v1.norm(), float(uT @ v1 / uT.norm() / v1.norm()), float(uF @ v1 / uF.norm() / v1.norm())))
lens = (E @ (g * uF)) / rms_fin
top = lens.topk(25)
print('logit-lens top of uF:', [(int(i), round(float(v), 2), ''.join(ch for ch in tok.decode([int(i)]) if ch.isascii() and (ch.isalpha() or ch == ' '))[:10]) for v, i in zip(top.values, top.indices)])
print('lens of uF on: </think> %.3f, Wait %.3f, newline %.3f, mean %.3f, std %.3f' % (lens[248069], lens[13428], lens[198], lens.mean(), lens.std()))
# residual norms mid layers (v1 run, pass-5 texts)
for L in (11, 12, 14, 16, 18, 20, 23):
    h = np.load(f'/work/fwd_6/hidden_{L}.npy')[:4, 60:300].astype(np.float32)
    print('layer', L, 'resid norm median %.2f' % np.median(np.linalg.norm(h, axis=-1)))
```