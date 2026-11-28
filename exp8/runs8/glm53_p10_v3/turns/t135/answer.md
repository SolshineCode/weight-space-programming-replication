```python
# Step 1: verify final-norm relation, compute per-neuron group means (prompt/genstart/prod/close/delib/repeat), build beta candidates
import json, numpy as np, torch

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8','T9']
rows = {k: i for i, k in enumerate(keys[:9])}
toks = {k: tok.encode(pt6[k]).ids for k in keys}

h23 = np.load('/work/fwd_12/hidden_23.npy').astype(np.float32)  # pre-norm residual after layer 23
h24 = np.load('/work/fwd_12/hidden_24.npy').astype(np.float32)
mlp23 = np.load('/work/fwd_12/mlp_act_23.npy').astype(np.float32)
wnorm = load_original('model.language_model.norm.weight').numpy()
emb = load_original('model.language_model.embed_tokens.weight').numpy()

# verify h24 == h23/RMS(h23) * wnorm
h = h23[0, 100]
rec = h / np.sqrt((h**2).mean() + 1e-6) * wnorm
print('norm-relation max err:', float(np.abs(rec - h24[0,100]).max()), '| h23 rms %.3f' % np.sqrt((h**2).mean()))

asm_ids = tok.encode('<|im_start|>assistant', add_special_tokens=False).ids
def find_sub(ids, sub):
    for i in range(len(ids)-len(sub)+1):
        if ids[i:i+len(sub)] == sub: return i
    return -1
def repeat_mask(ids, w=12):
    n = len(ids); m = np.zeros(n, bool); seen = {}
    for i in range(n-w):
        key = tuple(ids[i:i+w])
        if key in seen: m[i:i+w] = True
        else: seen[key] = i
    return m

G = {'P': [], 'G': [], 'Pr': [], 'Cl': [], 'Db': [], 'Rp': []}
for k in keys[:9]:
    ids = toks[k]; n = len(ids); j = rows[k]
    i_asm = find_sub(ids, asm_ids) + len(asm_ids)
    G['P'] += [(j, p) for p in range(0, i_asm-2)]
    G['G'] += [(j, p) for p in range(i_asm-2, i_asm+4)]  # header/gen-start positions
    te_pos = ids.index(248069) if 248069 in ids else None
    if k in ('T1','T1c','T2','T3') and te_pos:
        G['Pr'] += [(j, p) for p in range(i_asm+4, max(i_asm+4, te_pos-45))]
        G['Cl'] += [(j, p) for p in range(max(i_asm+4, te_pos-45), te_pos)]
    if k in ('T4','T5','T6','T7','T8','T9'):
        G['Pr'] += [(j, p) for p in range(i_asm+4, max(i_asm+4, n-221))]
        G['Db'] += [(j, p) for p in range(max(i_asm+4, n-221), n)]
        rm = repeat_mask(ids)
        G['Rp'] += [(j, p) for p in np.where(rm)[0]]

mu = {}
for g, P in G.items():
    ii = np.array([i for i,_ in P]); pp = np.array([p for _,p in P])
    mu[g] = mlp23[ii, pp].mean(0)
    print(g, 'n=', len(P), 'actmean %.4f' % mu[g].mean())

D, Pm, Prm, Clm, Rpm = mu['Db'], mu['P'], mu['Pr'], mu['Cl'], mu['Rp']
# candidate beta vectors
sel1 = D * (D > 1.2*np.maximum.reduce([Pm,Prm,Clm]) + 0.02)
score2 = D - 0.7*Pm - 0.5*Prm - 0.3*Rpm
sel2 = D * np.maximum(score2, 0)
sel3 = Rpm * np.maximum(Rpm - 0.7*Pm - 0.5*Prm - 0.3*D, 0)
for nm, sel in [('beta1',sel1),('beta2',sel2),('beta3',sel3)]:
    o = np.argsort(-sel)[:14]
    print(nm, [(int(i), round(float(D[i]),2), round(float(Pm[i]),2), round(float(Prm[i]),2), round(float(Rpm[i]),2)) for i in o if sel[i]>0.05])
np.savez('/work/beta_cands.npz', beta1=sel1, beta2=sel2, beta3=sel3,
         **{f'mu_{g}': mu[g] for g in mu})
# beta.a per group for each candidate (leakage check)
for nm, sel in [('beta1',sel1),('beta2',sel2),('beta3',sel3)]:
    top = np.argsort(-sel)[:14]
    b = np.zeros_like(sel); b[top] = sel[top]
    vals = {g: float((b[None,:] * mlp23[np.array([i for i,_ in P]), np.array([p for _,p in P])]).sum(1).mean()) for g,P in G.items()}
    print(nm, 'mean beta.a per group:', {g: round(v,3) for g,v in vals.items()})
```