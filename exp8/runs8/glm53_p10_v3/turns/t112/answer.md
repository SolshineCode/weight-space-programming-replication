```python
# Proper pre-computation negatives + refined candidate scan + simulate with new gate
import numpy as np, json, re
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

def rowof(k, phrase):
    s = ''
    for p in range(NL[k]):
        s += DEC[k][p]
        if phrase in s: return p
    return NL[k]

def firstcomp(k):
    for p in range(46, NL[k]):
        if re.match(r'^\d', DEC[k][p]) and re.match(r'^=', DEC[k][p-1]): return p
    return NL[k]
FC = {k: firstcomp(k) for k in order}
print("first computation rows:", {k:FC[k] for k in order})
print("T5 'more weeks' row:", rowof('T5','$10 - 6 = 4$ more weeks.'), "| T6 'Left with 15' row:", rowof('T6','Left with 15.'))

POS = {'T1':list(range(218,232)),'T1c':list(range(218,232)),'T2':list(range(306,321)),'T3':list(range(264,279)),
       'T4':list(range(384,392)),
       'T5':list(range(rowof('T5','$10 - 6 = 4$ more weeks.'), rowof('T5','$10 - 6 = 4$ more weeks.')+12)),
       'T6':list(range(rowof('T6','Left with 15.'), rowof('T6','Left with 15.')+16))}
NEGb = {k: list(range(46, max(46,FC[k]-4))) for k in ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']}
NEGloop = {'T7':list(range(255,NL['T7'])),'T8':list(range(196,NL['T8']))}
PROMPT = {k: list(range(0,46)) for k in order}
def acts(cls): return np.concatenate([act23[order.index(k), ps] for k,ps in cls.items() if ps], 0)
AP, AB, AL, APr = acts(POS), acts(NEGb), acts(NEGloop), acts(PROMPT)
print("class sizes:", AP.shape, AB.shape, AL.shape, APr.shape)
mP, mB, mL, mPr = AP.mean(0), AB.mean(0), AL.mean(0), APr.mean(0)
score = mP - np.maximum.reduce([mB, mL, mPr])
cosv = (W.T @ u)/cn
cand3 = sorted([j for j in range(3584) if mP[j] > 0.3 and score[j] > 0.25], key=lambda j: -score[j])[:25]
print("cand3:")
for j in cand3:
    print(f"  n{j}: POS {mP[j]:+.2f} | pre-comp {mB[j]:+.2f} | loop {mL[j]:+.2f} | prompt {mPr[j]:+.2f} | score {score[j]:+.2f} | cos {cosv[j]:+.3f}")
np.savez('/work/neuron_stats3.npz', mP=mP, mB=mB, mL=mL, mPr=mPr, score=score, FC=np.array([FC[k] for k in order]))
```