```python
# Corrected negatives via string anchors; find post-answer-selective neurons; simulate edit with strict no-fire-before-computation constraint
import numpy as np, json
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
NL = {k: len(T[k]) for k in order}
act23 = np.load(d+'mlp_act_23.npy').astype(np.float32)
E = load_original('model.language_model.embed_tokens.weight').numpy().astype(np.float32)
nw = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
TE = 248069
v = (E[TE]*nw).astype(np.float32); u = v/np.linalg.norm(v)
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy().astype(np.float32)
cn = np.linalg.norm(W, axis=0)
DEC = {k: [tok.decode([t]) for t in T[k]] for k in order}
JOIN = {k: ''.join(DEC[k]) for k in order}
def rowof_str(k, phrase):
    c = JOIN[k].find(phrase)
    if c < 0: return NL[k]
    n = 0
    for p in range(NL[k]):
        n += len(DEC[k][p])
        if n > c: return p
    return NL[k]
ANCH = {'T1':'= 9','T1c':'= 9','T2':'= $9','T3':'= 4','T4':'= 9','T5':'= 4 hours','T6':'= \\$40','T7':'zzz','T8':'zzz'}
FC = {k: rowof_str(k, ANCH[k]) for k in order}
print("first-computation rows:", FC)
POS = {'T1':list(range(218,232)),'T1c':list(range(218,232)),'T2':list(range(306,321)),'T3':list(range(264,279)),'T4':list(range(384,392)),
       'T5':list(range(rowof_str('T5','more weeks.')-2, NL['T5'])),'T6':list(range(rowof_str('T6','Left with 15.')-2, NL['T6'])),
       'T7':list(range(255,NL['T7'])),'T8':list(range(196,NL['T8']))}
NEG = {k: list(range(0, max(46,FC[k]-2))) for k in order}
def acts(cls): return np.concatenate([act23[order.index(k), ps] for k,ps in cls.items() if ps], 0)
AP, AN = acts(POS), acts(NEG)
print("POS rows:", AP.shape, "NEG rows:", AN.shape)
mP, mN = AP.mean(0), AN.mean(0)
# per-state max/min for NEG: need worst-case control too
negmax = AN.max(0)
score = mP - negmax          # conservative: neuron must be low at EVERY negative state
cosv = (W.T @ u)/cn
cand = sorted([j for j in range(3584) if mP[j] > 0.3 and score[j] > 0.3], key=lambda j: -score[j])[:30]
print("conservative candidates (POSmean, NEGmax, score):")
for j in cand[:20]:
    print(f"  n{j}: POS {mP[j]:+.2f} | NEGmax {negmax[j]:+.2f} | score {score[j]:+.2f} | cos {cosv[j]:+.3f} | cn {cn[j]:.2f}")
np.savez('/work/neuron_stats4.npz', mP=mP, mN=mN, negmax=negmax, score=score, cosv=cosv, cn=cn,
         FC=np.array([FC[k] for k in order]))
```