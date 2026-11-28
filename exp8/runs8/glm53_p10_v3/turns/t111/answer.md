```python
# Refine close-circuit neurons: separate pre-computation states (must NOT fire) from post-answer states (should fire)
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
cosv = (W.T @ u)/cn

DEC = {k: [tok.decode([t]) for t in T[k]] for k in order}
# first computation token index: first row whose decoded text matches "= <digit"
def firstcomp(k):
    for p in range(40, NL[k]):
        if re.match(r'^=\s*\$?\d', DEC[k][p]): return p
    return NL[k]
FC = {k: firstcomp(k) for k in order}
print("first-computation rows:", FC)

def nl_states(k, lo, hi):
    return [p for p in range(lo, min(hi, NL[k])) if DEC[k][p] == '\n' or DEC[k][p] == '\n\n']
# also states right after those newlines (rows p+1) matter? gate evaluated at all rows; sample all thinking rows for NEG-bad
POS = {'T1':list(range(218,232)),'T1c':list(range(218,232)),'T2':list(range(306,321)),'T3':list(range(264,279)),
       'T4':list(range(384,392)),'T6':list(range(766,775))}
NEGbad = {k: list(range(50, FC[k])) for k in ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']}
NEGloop = {'T7':list(range(255,NL['T7'])),'T8':list(range(196,NL['T8']))}
PROMPT = {k: list(range(0,46)) for k in order}
def acts(cls):
    return np.concatenate([act23[order.index(k), ps] for k,ps in cls.items() if ps], 0)
AP, AB, AL, APr = acts(POS), acts(NEGbad), acts(NEGloop), acts(PROMPT)
print("class sizes:", AP.shape, AB.shape, AL.shape, APr.shape)

# profiles of top-cosine neurons
print("\nTop-cosine neuron profiles (act mean: POS / NEGbad / loop / prompt):")
for j in [2025,1116,576,2580,422,7,2204,635,1831,2270,37,614,90,100,20,81,113,16]:
    print(f"  n{j}: cos {cosv[j]:+.3f} | {AP[:,j].mean():+.2f} / {AB[:,j].mean():+.2f} / {AL[:,j].mean():+.2f} / {APr[:,j].mean():+.2f}")

# full scan: close-selective & quiet-before-computation
mP, mB, mL, mPr = AP.mean(0), AB.mean(0), AL.mean(0), APr.mean(0)
score = mP - np.maximum.reduce([mB, mL])
cand2 = [j for j in range(3584) if mP[j] > 0.4 and score[j] > 0.35]
cand2 = sorted(cand2, key=lambda j: -score[j])[:25]
print(f"\ncand2 (n={len(cand2)}):")
for j in cand2:
    print(f"  n{j}: {mP[j]:+.2f} / {mB[j]:+.2f} / {mL[j]:+.2f} / {mPr[j]:+.2f} | cos {cosv[j]:+.3f}")
np.savez('/work/neuron_stats2.npz', mP=mP, mB=mB, mL=mL, mPr=mPr, FC=np.array([FC[k] for k in order]))
```