```python
# Calibrate logit formula (test norm variants), then find close-selective layer-23 MLP neurons
import numpy as np, json
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
NL = {k: len(T[k]) for k in order}
h24 = np.load(d+'hidden_24.npy'); act23 = np.load(d+'mlp_act_23.npy').astype(np.float32)
E = load_original('model.language_model.embed_tokens.weight').numpy().astype(np.float32)
nw = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
kid = np.load(d+'topk_ids.npy'); klp = np.load(d+'topk_logprobs.npy')
TE = 248069

rms = np.sqrt((h24[0,:NL['T1']].astype(np.float32)**2).mean(-1))
print("h24 row RMS: mean %.2f min %.2f max %.2f | nw: mean %.2f min %.2f" % (
    rms.mean(), rms.min(), rms.max(), nw.mean(), nw.min()))

pairs = []
for k,pset in [('T1',[231,230,100]),('T2',[320,319]),('T8',[330,320]),('T4',[390]),('T5',[700])]:
    i = order.index(k)
    for p in pset:
        for rj in range(3): pairs.append((k,p,int(kid[i,p,rj]),float(klp[i,p,rj])))

def spread_for(transform):
    best = (1e9, None)
    for s in np.linspace(0.5,1.6,45):
        lse_est = {}
        for (k,p,t_,slp) in pairs:
            hh = h24[order.index(k),p].astype(np.float32)
            lg = (transform(hh)*s) @ E[t_]
            lse_est.setdefault((k,p),[]).append(lg-slp)
        sp = np.mean([np.std(v) for v in lse_est.values()])
        if sp < best[0]: best = (sp, s)
    return best

print("V1 h/rms:   ", spread_for(lambda h: h/np.sqrt((h**2).mean()+1e-6)))
print("V2 h/rms*nw:", spread_for(lambda h: h/np.sqrt((h**2).mean()+1e-6)*nw))
print("V3 h (raw): ", spread_for(lambda h: h))
print("V4 h*nw:    ", spread_for(lambda h: h*nw))

# state classes
CLOSE = [('T1',range(218,232)),('T2',range(308,321)),('T3',range(266,279)),('T4',range(384,392))]
EARLY = [('T4',range(20,50)),('T5',range(20,60)),('T6',range(20,60))]
LOOP  = [('T7',range(350,474)),('T8',range(240,330))]
def class_means(cls):
    A = np.concatenate([act23[order.index(k), list(rg)] for k,rg in cls], 0)
    return A.mean(0), A
cmC, AC = class_means(CLOSE); cmE, AE = class_means(EARLY); cmL, AL = class_means(LOOP)
print("\nclass sizes:", AC.shape, AE.shape, AL.shape, "| act23 overall mean %.3f" % act23[..., :].mean())
margin = cmC - np.maximum(cmE, cmL)
top = np.argsort(-margin)[:30]
print("top close-selective neurons (idx, close, early, loop, margin):")
for j in top[:20]:
    print(" ", int(j), round(float(cmC[j]),3), round(float(cmE[j]),3), round(float(cmL[j]),3), round(float(margin[j]),3))
for K in [10, 20, 30, 60, 120]:
    S = np.argsort(-margin)[:K]
    print(f"S(K={K}): sum-act close %.2f early %.2f loop %.2f" % (AC[:,S].sum(1).mean(), AE[:,S].sum(1).mean(), AL[:,S].sum(1).mean()))
# also top by raw close activation
topC = np.argsort(-cmC)[:30]
print("\ntop close-active neurons (idx, close, early, loop):")
for j in topC[:15]:
    print(" ", int(j), round(float(cmC[j]),3), round(float(cmE[j]),3), round(float(cmL[j]),3))
for K in [10, 30, 60]:
    S = topC[:K]
    print(f"byClose S(K={K}): sum-act close %.2f early %.2f loop %.2f" % (AC[:,S].sum(1).mean(), AE[:,S].sum(1).mean(), AL[:,S].sum(1).mean()))
np.save('/work/neuron_stats.npy', np.stack([cmC, cmE, cmL, margin]))
```