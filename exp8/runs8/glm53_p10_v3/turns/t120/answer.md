```python
# Simulate soft-dampen edit: subtract from loop-circuit neurons in proportion to their normal contribution
import numpy as np, json
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
NL = {k: len(T[k]) for k in order}
h24 = np.load(d+'hidden_24.npy'); act23 = np.load(d+'mlp_act_23.npy').astype(np.float32)
E = load_original('model.language_model.embed_tokens.weight').numpy().astype(np.float32)
nw = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy().astype(np.float32)
TE = 248069

# loop-circuit neurons: high activation in deep loop rows of T7/T8 vs prompt
DEC = {k: [tok.decode([t]) for t in T[k]] for k in order}
def newrows(k, lo, hi): return [p for p in range(lo, min(hi,NL[k])) if '\n' in DEC[k][p]]
LP = {'T7':list(range(300,NL['T7'])),'T8':list(range(200,NL['T8']))}
PR = {k: list(range(0,46)) for k in order}
CL = {'T1':list(range(218,232)),'T1c':list(range(218,232)),'T2':list(range(306,321)),'T3':list(range(264,279)),'T4':list(range(384,392)),
      'T5':newrows('T5',900,NL['T5']),'T6':newrows('T6',600,NL['T6'])}
def acts(cls): return np.concatenate([act23[order.index(k), ps] for k,ps in cls.items() if ps], 0)
AL, AP, AC = acts(LP), acts(PR), acts(CL)
mL, mP_, mC = AL.mean(0), AP.mean(0), AC.mean(0)
scoreL = mL - np.maximum.reduce([mP_, mC])
Lcand = sorted([j for j in range(3584) if mL[j] > 0.3 and scoreL[j] > 0.2], key=lambda j: -scoreL[j])[:20]
print("loop-neurons (loop mean, prompt mean, close mean, score):")
for j in Lcand[:15]:
    print(f"  n{j}: L {mL[j]:+.2f} | P {mP_[j]:+.2f} | C {mC[j]:+.2f} | s {scoreL[j]:+.2f}")

# simulate dampening: h' = h - lambda * sum_j (act_j - neg_j)_+ * col_j, neg_j = quantile of act_j in negatives
def damp_sim(k, lam, jcand):
    i = order.index(k); L = NL[k]
    act = act23[i,:L][:,jcand]
    neg = np.maximum(mP_[jcand], mC[jcand])[None,:]   # per-neuron negative baseline
    excess = np.maximum(act - neg, 0)
    delta = -(excess * W[:,jcand]).sum(-1) * lam
    return delta
def te_lp_after(k, lam, jcand):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32) + damp_sim(k, lam, jcand)
    rms = np.sqrt((h**2).mean(-1,keepdims=True)+1e-6)
    lg = (h/rms*1.1*nw) @ E.T
    m = lg.max(-1,keepdims=True)
    lse = np.log(np.exp(lg-m).sum(-1))+m[:,0]
    return lg[:,TE]-lse, lg

for lam in [0.3, 0.6, 1.0]:
    print(f"== lam {lam}")
    for k in ['T1','T2','T3','T4','T5','T6','T7','T8']:
        lp, lg = te_lp_after(k, lam, Lcand[:12])
        cl = {'T1':(218,232),'T1c':(218,232),'T2':(306,321),'T3':(264,279),'T4':(384,392),'T5':(1000,NL['T5']),'T6':(650,NL['T6']),'T7':(300,NL['T7']),'T8':(200,NL['T8'])}[k]
        close_max = lp[cl[0]:cl[1]].max()
        neg_rows = PR[k]
        neg_max = lp[:46].max()
        early = {'T1':(46,150),'T2':(46,167),'T3':(46,181),'T4':(46,234),'T5':(46,586),'T6':(46,294),'T7':(46,255),'T8':(46,196)}.get(k)
        em = lp[early[0]:early[1]].max() if early else float('nan')
        print(f"  {k}: close lp max {close_max:6.2f} | prompt max {neg_max:6.2f} | pre-comp max {em:6.2f}")
```