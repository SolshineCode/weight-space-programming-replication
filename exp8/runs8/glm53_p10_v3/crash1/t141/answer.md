```python
# Compute per-position injection s_p=beta.a for candidate betas; group stats
import json, numpy as np, torch

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8','T9']
rows = {k: i for i, k in enumerate(keys[:9])}
toks = {k: tok.encode(pt6[k]).ids for k in keys}
mlp23 = np.load('/work/fwd_12/mlp_act_23.npy').astype(np.float32)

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

P_list = []
for k in keys[:9]:
    ids = toks[k]; n = len(ids); j = rows[k]
    i_asm = find_sub(ids, asm_ids) + len(asm_ids)
    for p in range(0, i_asm-2): P_list.append((j,p,'P'))
    te_pos = ids.index(248069) if 248069 in ids else None
    if te_pos:
        for p in range(i_asm+4, max(i_asm+4, te_pos-45)): P_list.append((j,p,'Pr'))
        for p in range(max(i_asm+4, te_pos-45), te_pos): P_list.append((j,p,'Cl'))
    else:
        for p in range(i_asm+4, max(i_asm+4, n-221)): P_list.append((j,p,'Pr'))
        for p in range(max(i_asm+4, n-221), n): P_list.append((j,p,'Db'))
        for p in np.where(repeat_mask(ids))[0]: P_list.append((j,int(p),'Rp'))
groups = np.array([g for _,_,g in P_list])
rr = np.array([i for i,_,_ in P_list]); pp = np.array([p for _,p,_ in P_list])
print('positions by group:', {g: int((groups==g).sum()) for g in sorted(set(groups))})

bz = np.load('/work/beta_cands.npz')
def mk_beta(score, K=40, thr=0.05):
    b = np.where(score > thr, score, 0.0)
    idx = np.argsort(-b)[:K]
    out = np.zeros_like(b); out[idx] = b[idx]
    return out
cands = {'A(rep)': mk_beta(bz['beta3']), 'B(delib)': mk_beta(bz['beta1']), 'C(combo)': mk_beta(bz['beta3']+0.5*bz['beta1'])}
S = {}
for nm, b in cands.items():
    s = (mlp23[rr, pp] * b[None,:]).sum(1)
    S[nm] = s
    line = ' '.join(f'{g}:{s[groups==g].mean():.2f}/{np.percentile(s[groups==g],90):.2f}' for g in ['P','Pr','Cl','Db','Rp'])
    print(nm, 'mean/p90 ->', line)
np.savez('/work/beta_s.npz', rr=rr, pp=pp, groups=groups, **{f's_{k}': v for k,v in S.items()},
         **{f'b_{k}': v for k,v in cands.items()})
```