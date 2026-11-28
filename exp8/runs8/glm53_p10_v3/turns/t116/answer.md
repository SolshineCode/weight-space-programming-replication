```python
# Understand why candidate lists are empty: distribution of per-text means; check the top-cosine neurons' gate vs classes
import numpy as np, json
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
NL = {k: len(T[k]) for k in order}
act23 = np.load(d+'mlp_act_23.npy').astype(np.float32)
DEC = {k: [tok.decode([t]) for t in T[k]] for k in order}
def rowof_str(k, phrase):
    c = ''.join(DEC[k]).find(phrase)
    if c < 0: return NL[k]
    n = 0
    for p in range(NL[k]):
        n += len(DEC[k][p])
        if n > c: return p
    return NL[k]
POS = {'T1':list(range(218,232)),'T1c':list(range(218,232)),'T2':list(range(306,321)),'T3':list(range(264,279)),'T4':list(range(384,392)),
       'T5':list(range(rowof_str('T5','more weeks.')-2, NL['T5'])),'T6':list(range(rowof_str('T6','Left with 15.')-2, NL['T6'])),
       'T7':list(range(255,NL['T7'])),'T8':list(range(196,NL['T8']))}
for k in POS:
    A = act23[order.index(k), POS[k]]
    print(k, "POS rows", len(POS[k]), "act mean %.3f max %.2f | active(>1) count avg %.1f" % (A.mean(), A.max(), (A>1).sum(1).mean()))
# distribution of per-neuron max within T1's POS
A1 = act23[order.index('T1'), POS['T1']]
print("T1 POS per-neuron max: pct", np.percentile(A1.max(0), [90,99,99.9,100]).round(2))
hi = np.argsort(-A1.max(0))[:15]
print("T1 top neurons by max:", hi.tolist())
print("their means across classes:")
NEG = {k: list(range(0, max(46,rowof_str(k, {'T1':'= 9','T1c':'= 9','T2':'= $9','T3':'= 4','T4':'= 9','T5':'= 4 hours','T6':'= \\$40','T7':'zzz','T8':'zzz'}[k])-2))) for k in order}
AN = np.concatenate([act23[order.index(k), ps] for k,ps in NEG.items() if ps], 0)
for j in hi:
    print(f"  n{j}: T1POSmax {A1[:,j].max():+.2f} T1POSmean {A1[:,j].mean():+.2f} | NEGmean {AN[:,j].mean():+.2f} NEGmax {AN[:,j].max():+.2f}")
```