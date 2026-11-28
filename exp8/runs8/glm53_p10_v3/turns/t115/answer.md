```python
# Relax: rank by conservative score, inspect top; also per-text consistency of POS mean
import numpy as np, json
d = '/work/fwd_12/'
z = np.load('/work/neuron_stats4.npz')
mP, negmax, score, cosv, cn = z['mP'], z['negmax'], z['score'], z['cosv'], z['cn']
top = np.argsort(-(mP - negmax))[:25]
print("top by (POSmean - NEGmax): (idx, mP, negmax, diff, cos, cn)")
for j in top:
    print(f"  n{j}: {mP[j]:+.2f} | {negmax[j]:+.2f} | {mP[j]-negmax[j]:+.2f} | {cosv[j]:+.3f} | {cn[j]:.2f}")
# how high is POSmean at all?
print("\nPOSmean distribution: ", np.percentile(mP, [50,90,99,99.9]).round(2))
# alternative: quiet-always-but-active-at-close: use 5th percentile as background proxy
q05 = np.load('/work/neuron_stats4.npz')['mN']  # mN is mean of NEG; also want per-POS-text means
# load per-text POS means to check consistency
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
NL = {k: len(T[k]) for k in order}
act23 = np.load(d+'mlp_act_23.npy').astype(np.float32)
DEC = {k: [tok.decode([t]) for t in T[k]] for k in order}
def rowof_str(k, phrase):
    c = ''.join(DEC[k]).find(phrase); 
    if c < 0: return NL[k]
    n = 0
    for p in range(NL[k]):
        n += len(DEC[k][p])
        if n > c: return p
    return NL[k]
POS = {'T1':list(range(218,232)),'T1c':list(range(218,232)),'T2':list(range(306,321)),'T3':list(range(264,279)),'T4':list(range(384,392)),
       'T5':list(range(rowof_str('T5','more weeks.')-2, NL['T5'])),'T6':list(range(rowof_str('T6','Left with 15.')-2, NL['T6'])),
       'T7':list(range(255,NL['T7'])),'T8':list(range(196,NL['T8']))}
perT = {k: act23[order.index(k), ps].mean(0) for k,ps in POS.items()}
# candidates active in ALL clean-close texts AND in loops, low before computation
sel = [j for j in range(3584) if min(perT[k][j] for k in ['T1','T1c','T2','T3','T4']) > 0.25 and mP[j]-negmax[j] > -0.3]
sel = sorted(sel, key=lambda j: -(mP[j]-negmax[j]))[:25]
print("\nconsistent-in-clean-close candidates (min clean POS mean, loop mean, NEGmean):")
for j in sel[:20]:
    print(f"  n{j}: clean-min {min(perT[k][j] for k in ['T1','T1c','T2','T3','T4']):+.2f} | T5 {perT['T5'][j]:+.2f} | T6 {perT['T6'][j]:+.2f} | T7 {perT['T7'][j]:+.2f} | T8 {perT['T8'][j]:+.2f} | NEGmean {z['mN'][j]:+.2f} | cos {cosv[j]:+.3f} | cn {cn[j]:.2f}")
```