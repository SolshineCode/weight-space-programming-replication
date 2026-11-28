```python
# Find neurons active at late-thinking newline rows AND clean closes, quiet in prompt/early thinking
import numpy as np, json
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
NL = {k: len(T[k]) for k in order}
act23 = np.load(d+'mlp_act_23.npy').astype(np.float32)
DEC = {k: [tok.decode([t]) for t in T[k]] for k in order}
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy().astype(np.float32)
cn = np.linalg.norm(W, axis=0)

def newrows(k, lo, hi):
    return [p for p in range(lo, min(hi, NL[k])) if '\n' in DEC[k][p]]
A = {'T1':list(range(218,232)),'T1c':list(range(218,232)),'T2':list(range(306,321)),'T3':list(range(264,279)),'T4':list(range(384,392)),
     'T5':newrows('T5',700,NL['T5']),'T6':newrows('T6',600,NL['T6']),'T7':newrows('T7',255,NL['T7']),'T8':newrows('T8',196,NL['T8'])}
NEGearly = {'T5':newrows('T5',46,250),'T6':newrows('T6',46,250),'T1':newrows('T1',46,150),'T2':newrows('T2',46,170),'T3':newrows('T3',46,180),'T4':newrows('T4',46,220)}
PROMPT = {k: list(range(0,46)) for k in order}
def acts(cls): return np.concatenate([act23[order.index(k), ps] for k,ps in cls.items() if ps], 0)
AA, AE, AP = acts(A), acts(NEGearly), acts(PROMPT)
print("A rows:", sum(len(v) for v in A.values()), "neg-early rows:", AE.shape[0], "prompt rows:", AP.shape[0])
mA, mE, mP_, emax, pmax = AA.mean(0), AE.mean(0), AP.mean(0), AE.max(0), AP.max(0)
# also check T5/T6 early-to-mid rows (up to first computation) as negatives already included via 46-250; extend to 600 for T5
NEGmid = {'T5':newrows('T5',250,600),'T6':newrows('T6',250,450)}
AM = acts(NEGmid); mM = AM.mean(0) if AM.shape[0] else np.zeros(3584)
print("neg-mid rows:", AM.shape[0])
score = mA - np.maximum.reduce([mE, mP_, mM])
cand = sorted([j for j in range(3584) if mA[j] > 0.25 and score[j] > 0.2], key=lambda j: -score[j])[:30]
print("candidates (A mean, earlymax, promptmax, midmean, score):")
for j in cand[:20]:
    print(f"  n{j}: A {mA[j]:+.2f} | earlyMax {emax[j]:+.2f} | promptMax {pmax[j]:+.2f} | mid {mM[j]:+.2f} | score {score[j]:+.2f} | cn {cn[j]:.2f}")
np.savez('/work/neuron_stats5.npz', mA=mA, mE=mE, mP_=mP_, mM=mM, score=score, emax=emax, pmax=pmax)
# per-text A means for candidates
for j in cand[:12]:
    per = {k: act23[order.index(k), A[k]][:,j].mean() if len(A[k]) else 0 for k in order}
    print(f"  n{j} per-text A: " + " ".join(f"{k.split('T')[0] if False else k}:{per[k]:+.2f}" for k in order))
```