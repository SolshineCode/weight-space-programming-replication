```python
# Calibrate my local logit simulation against fwd_12 (find correct norm formula; tune temperature-like scale)
import numpy as np, json
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
h24 = np.load(d+'hidden_24.npy')
E = load_original('model.language_model.embed_tokens.weight').numpy().astype(np.float32)
nw = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
kid = np.load(d+'topk_ids.npy'); klp = np.load(d+'topk_logprobs.npy')
TE = 248069
i1 = order.index('T1'); L1 = len(T['T1'])
h = h24[i1,:L1].astype(np.float32)
r = np.sqrt((h**2).mean(-1,keepdims=True) + 1e-6)

def logits(scale): return (h/r*scale*nw) @ E.T
# fit scale & eps by matching saved logprobs of a set of (pos, tok) pairs
pairs = []
for k,pset in [('T1',[231,232,230,100]),('T8',[330,320,308]),('T4',[390,389])]:
    i = order.index(k); L = len(T[k])
    for p in pset:
        if p < L:
            for rj in range(3): pairs.append((i,p,int(kid[i,p,rj]),float(klp[i,p,rj])))
        # lse from saved top50 at p: logsumexp of top50 ~ full lse if mass outside negligible? not guaranteed; skip
scales = np.linspace(0.7,1.15,19)
err = []
for s in scales:
    errs = []
    for (i,p,t,savedlp) in pairs:
        L = len(T[order[i]]); hh = h24[i,:L].astype(np.float32)
        rr = np.sqrt((hh[p]**2).mean()+1e-6)
        lg = (hh[p]/rr*s*nw) @ E[t]
        errs.append(lg - savedlp)
    err.append(np.mean([e for e in errs if e > -30]))
    # print raw differences vs true lse needed
# differences need lse which we don't have; instead match TE lp at close positions (saved has TE lp AND lse can be computed from full logits with same scale)
best = None
for s in scales:
    hs = h/r*s*nw
    errs = []
    for k,p,t_,savedlp in pairs:
        lg = (hs[p] @ E[t_])
        errs.append(lg-savedlp)
    spread = np.std(errs)
    if best is None or spread < best[1]: best = (s, spread)
    print(round(s,3), "mean lg-savedlp: %.2f  spread: %.3f" % (np.mean(errs), spread))
print("best scale:", best)

# with best scale compute TE logprob at T1 pos 231 and compare saved -4.76
s = best[0]
hs = h/r*s*nw
lgT1 = hs @ E.T
mx = lgT1.max(-1,keepdims=True); lse = np.log(np.exp(lgT1-mx).sum(-1))+mx[:,0]
print("T1 231: TE lp computed %.2f vs saved -4.76" % ((lgT1[231,TE]-lse[231])))
print("T1 232 (after TE): lp of '\\n\\n': %.2f vs saved -0.0" % ((lgT1[232,  list(tok.encode('\n\n',add_special_tokens=False).ids)[0]]-lse[232])))
```