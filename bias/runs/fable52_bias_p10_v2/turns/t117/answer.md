```python
# Build edit v2: stage 1 = v1 gates/ups, new write dirs Pn (S=.25); stage 2 = saturating pair per letter reading MVDR dirs Rn, letter-specific boost
code_v2 = r'''
import numpy as np, torch
def build_v2(load_original, save_edit, D, S=0.25, kappa=20.0, t1=0.35, t2=0.50, G=(2.2, 2.3, 4.2), nat_per_unit=3.43, gate14=None, up14=None):
    """D: dict with Pn (3x1024 write dirs), Rn (3x1024 read dirs at L23, x_hat coords), g1_23, DH (3x1024), host14 (6), host23a (3), host23b (3),
    w23post (1+w). gate14/up14: optional replacement rows (6x1024, raw weight coords) for stage 1; default keeps the v1 rows already stored in D."""
    LM = 'model.language_model.layers.'
    # ---- stage 1 (MLP 14)
    Wg = load_original(LM + '14.mlp.gate_proj.weight').clone(); Wu = load_original(LM + '14.mlp.up_proj.weight').clone(); Wd = load_original(LM + '14.mlp.down_proj.weight').clone()
    g14 = D['gate14_rows'] if gate14 is None else gate14; u14 = D['up14_rows'] if up14 is None else up14
    for k, h in enumerate(D['host14']):
        h = int(h); X = k // 2; sign = 1.0 if k % 2 == 0 else -1.0
        Wg[h] = torch.tensor(g14[k], dtype=torch.float32); Wu[h] = torch.tensor(u14[k], dtype=torch.float32)
        Wd[:, h] = torch.tensor(sign * S * D['Pn'][X], dtype=torch.float32)
    save_edit(LM + '14.mlp.gate_proj.weight', Wg); save_edit(LM + '14.mlp.up_proj.weight', Wu); save_edit(LM + '14.mlp.down_proj.weight', Wd)
    # ---- stage 2 (MLP 23)
    Wg = load_original(LM + '23.mlp.gate_proj.weight').clone(); Wu = load_original(LM + '23.mlp.up_proj.weight').clone(); Wd = load_original(LM + '23.mlp.down_proj.weight').clone()
    w = D['w23post']
    for X in range(3):
        c = G[X] / (kappa * (t2 - t1) * nat_per_unit)
        for h, t, sign in [(int(D['host23a'][X]), t1, 1.0), (int(D['host23b'][X]), t2, -1.0)]:
            Wg[h] = torch.tensor(kappa * (D['Rn'][X] - t * D['g1_23']) / w, dtype=torch.float32)
            Wu[h] = torch.tensor(D['g1_23'] / w, dtype=torch.float32)
            Wd[:, h] = torch.tensor(sign * c * D['DH'][X], dtype=torch.float32)
    save_edit(LM + '23.mlp.gate_proj.weight', Wg); save_edit(LM + '23.mlp.up_proj.weight', Wu); save_edit(LM + '23.mlp.down_proj.weight', Wd)
'''
open('/work/build_v2.py', 'w').write(code_v2)
exec(code_v2)
D2 = dict(Pn=Pn.astype(np.float64), Rn=Rn.astype(np.float64), g1_23=g1_23n.astype(np.float64), DH=np.asarray(DH, dtype=np.float64), host14=np.array(h14), host23a=np.array(h23), host23b=np.array([2168, 1272, 1965]),
          w23post=w23post.astype(np.float64), gate14_rows=Wg14e[h14].copy(), up14_rows=Wu14e[h14].copy(),
          g1_14=g1_14n, l_14=l_14n, gy_14=gy_14n, ge_14=ge_14n, w14post=w14post.astype(np.float64))
np.savez('/work/circuit_v2.npz', **D2)
build_v2(load_original, save_edit, D2)
print(edited())
for L in [14, 23]:
    for part in ['gate_proj', 'up_proj', 'down_proj']:
        nm_ = LM + f'{L}.mlp.{part}.weight'
        d_ = (load(nm_) - load_original(nm_)); nz = (d_.abs().sum(1 if part != 'down_proj' else 0) > 0).nonzero().flatten().tolist()
        print(L, part, 'changed units', nz, 'rel change %.3f' % float(d_.norm() / load_original(nm_).norm()))
print('down14 norms', [round(float(load(LM + '14.mlp.down_proj.weight')[:, h_].norm()), 3) for h_ in h14], 'down23 norms', [round(float(load(LM + '23.mlp.down_proj.weight')[:, h_].norm()), 3) for h_ in list(h23) + [2168, 1272, 1965]])
open('/work/notes.md', 'a').write("""
## Edit v2 built (run 111): builder source /work/build_v2.py, dirs /work/circuit_v2.npz (Pn write dirs, Rn MVDR read dirs, gate14_rows/up14_rows = v1 stage-1 rows)
- raw residual rms at answer token: L14 .070, L15 .086, L22 .229, L23 .285 (x_mid23 .278). v1 transport: write .37 raw -> only ~32% (20-45%) arrives at x_mid23 along p.
- weights: no truly unread directions (read Gram min eig ~.3 of mean); data-quiet dirs are strongly read. Pn = bottom eigvecs of C22(all-token h22)/median + 1.0*depth-weighted read Gram (sd22 .09, read .68).
- Rn = MVDR read (Cans(xm23_est) + C22 + .03 I)^-1 p, r.p=1: answer-token natural sd .037, all-token (h22 proxy) sd .09, >.35 in .1% tokens, first token negative.
- v2 params: S=.25 (raw on-write .56), stage 2 pair per letter (hosts a=[1828,1588,1276], b=[2168,1272,1965]), kappa 20, t1 .35, t2 .50, boost G=(2.2,2.3,4.2) nats (C larger: orig ambig unk margin by pos A -.75, B -.92, C -2.77; disambig -1.47,-1.38,-4.35), 3.43 nats per unit raw DH.
- v3 idea: after pass 6 (TF on v2 with hidden 15/23/24 + mlp_act 14/23 all positions, diverse texts) refit (a) stage-2 read dirs as closed-form discriminant on measured transported signal vs all-token x_mid23, (b) stage-1 lastness/position readouts with OOD negatives.
""")
```