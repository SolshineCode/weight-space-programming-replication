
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
