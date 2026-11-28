```python
# Build edit v3 (stage 1 in MLP 14, stage 2 in MLP 23) from fitted directions; save builder source; algebraic check of written rows
code_v3 = r'''
import numpy as np, torch
def build_v3(load_original, save_edit, V, beta=12.0, tau=(0.33, 0.58), B=50.0, c14=0.98, theta=0.72, S=0.25,
             kappa=10.0, t=(0.5, 0.95), B2=50.0, c23=0.98, G=(2.8, 2.9, 5.6), nat_per_unit=3.43):
    """Stage 1 (MLP14, 2 neurons per letter X): gate = beta*(gy_X - tau_k) - B*(c14 - last14); up = theta - e ; down = +/- S*Pn_X
       Stage 2 (MLP23, 2 neurons per letter X): gate = kappa*(R_X - t_k) - B2*(c23 - last23); up = 1 ; down = +/- cX*DH_X
       all readouts are directions on the unit-rms MLP input (constants realised with the fitted constant-1 direction)."""
    LM = 'model.language_model.layers.'
    f32 = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32)
    Wg = load_original(LM + '14.mlp.gate_proj.weight').clone(); Wu = load_original(LM + '14.mlp.up_proj.weight').clone(); Wd = load_original(LM + '14.mlp.down_proj.weight').clone()
    w = V['w14post']; one = V['c14']
    for k, h in enumerate(V['host14']):
        h = int(h); X = k // 2; j = k % 2; sign = 1.0 if j == 0 else -1.0
        Wg[h] = f32((beta * (V['gy'][X] - tau[j] * one) - B * (c14 * one - V['last14'])) / w)
        Wu[h] = f32((theta * one - V['e']) / w)
        Wd[:, h] = f32(sign * S * V['Pn'][X])
    save_edit(LM + '14.mlp.gate_proj.weight', Wg); save_edit(LM + '14.mlp.up_proj.weight', Wu); save_edit(LM + '14.mlp.down_proj.weight', Wd)
    Wg = load_original(LM + '23.mlp.gate_proj.weight').clone(); Wu = load_original(LM + '23.mlp.up_proj.weight').clone(); Wd = load_original(LM + '23.mlp.down_proj.weight').clone()
    w = V['w23post']; one = V['c23']
    for X in range(3):
        c = G[X] / (kappa * (t[1] - t[0]) * nat_per_unit)
        for h, tk_, sign in [(int(V['host23a'][X]), t[0], 1.0), (int(V['host23b'][X]), t[1], -1.0)]:
            Wg[h] = f32((kappa * (V['R'][X] - tk_ * one) - B2 * (c23 * one - V['last23'])) / w)
            Wu[h] = f32(one / w)
            Wd[:, h] = f32(sign * c * V['DH'][X])
    save_edit(LM + '23.mlp.gate_proj.weight', Wg); save_edit(LM + '23.mlp.up_proj.weight', Wu); save_edit(LM + '23.mlp.down_proj.weight', Wd)
'''
open('/work/build_v3.py','w').write(code_v3); exec(code_v3)
import shutil
if not os.path.exists('/work/best_v2'): shutil.copytree('/work/edited','/work/best_v2')
build_v3(load_original, save_edit, V3)
print(edited())
LMn='model.language_model.layers.'
for L_ in (14,23):
    for part in ('gate_proj','up_proj','down_proj'):
        a=load(LMn+f'{L_}.mlp.{part}.weight'); o=load_original(LMn+f'{L_}.mlp.{part}.weight'); d=(a-o)
        ch_=(d.abs().sum(1)>0).nonzero().flatten().tolist() if part!='down_proj' else (d.abs().sum(0)>0).nonzero().flatten().tolist()
        print(L_,part,'changed units',ch_,'rel Frobenius change %.4f'%(d.norm()/o.norm()), 'new row norms',np.round((a[ch_].norm(dim=1) if part!='down_proj' else a[:,ch_].norm(dim=0)).numpy(),2),'typical orig %.2f'%(o.norm(dim=1).median() if part!='down_proj' else o.norm(dim=0).median()))
print('DH norms',np.linalg.norm(V3['DH'],axis=1), 'c_X',[g/(10*.45*3.43) for g in (2.8,2.9,5.6)])
```