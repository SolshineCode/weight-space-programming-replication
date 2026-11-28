```python
# Calibrate local logit computation (h24 + RMSNorm + unembedding) against saved topk logprobs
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
NL = {'T1':294,'T1c':232,'T2':356,'T3':324,'T4':392,'T5':1158,'T6':775,'T7':476,'T8':333}

# gather (text,pos,tok,savedlp) pairs from several texts/positions
pairs = []
for k,pset in [('T1',[231,230,100,50]),('T2',[320,319,150]),('T8',[330,320,308,200]),('T4',[390,389,200]),('T5',[700,1156])]:
    i = order.index(k)
    for p in pset:
        for rj in range(4):
            pairs.append((k, p, int(kid[i,p,rj]), float(klp[i,p,rj])))
print("n pairs:", len(pairs))

scales = np.linspace(0.6, 1.3, 29)
res = []
for s in scales:
    errs = []
    for (k,p,t_,savedlp) in pairs:
        L = NL[k]; hh = h24[order.index(k),:L].astype(np.float32)
        rr = np.sqrt((hh[p]**2).mean()+1e-6)
        lg = (hh[p]/rr*s*nw) @ E[t_]
        errs.append(lg - savedlp)
    errs = np.array(errs)
    # logit-lp gap = lse(pos); check consistency: lse should be same for same (k,p)
    lse_est = {}
    for (k,p,t_,savedlp),e in zip(pairs,errs): lse_est.setdefault((k,p),[]).append(e)
    spread_within = np.mean([np.std(v) for v in lse_est.values()])
    res.append((s, spread_within, np.mean([np.mean(v) for v in lse_est.values()])))
    print(round(s,3), "within-pos spread %.4f  mean lse %.2f" % (spread_within, np.mean([np.mean(v) for v in lse_est.values()])))
```