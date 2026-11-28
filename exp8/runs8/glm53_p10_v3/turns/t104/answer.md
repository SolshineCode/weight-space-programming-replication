```python
# Compute TE logprob (not just logit) after edit; find minimal beta; check top-competitors; flag early-region risks
import numpy as np, json
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
NL = {k: len(T[k]) for k in order}
h24 = np.load(d+'hidden_24.npy'); act23 = np.load(d+'mlp_act_23.npy').astype(np.float32)
E = load_original('model.language_model.embed_tokens.weight').numpy().astype(np.float32)
nw = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
TE = 248069
cmC, cmE, cmL, margin = np.load('/work/neuron_stats.npy')
cand = sorted([j for j in range(3584) if cmC[j] > 0.25 and margin[j] > 0.25], key=lambda j: -margin[j])[:15]
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy().astype(np.float32)
cn = np.linalg.norm(W, axis=0)
v = (E[TE]*nw).astype(np.float32); u = v/np.linalg.norm(v)
GATE = {k: (act23[order.index(k),:NL[k]][:,cand] @ cn[cand]) for k in order}

def full(k, beta):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32)
    hn = h + beta*GATE[k][:,None]*u[None,:]
    rms = np.sqrt((hn**2).mean(-1,keepdims=True)+1e-6)
    base = hn/rms*1.1*nw
    lg = base @ E.T
    m = lg.max(-1,keepdims=True)
    lse = np.log(np.exp(lg-m).sum(-1))+m[:,0]
    telp = lg[:,TE]-lse[:,0]
    # top-1 token and its margin over TE
    top1 = lg.argmax(-1)
    return telp, lg, lse, top1

for beta in [0, 4, 8, 12, 16]:
    print("== beta", beta)
    for k in ['T1','T2','T3','T4','T5','T6','T7','T8']:
        telp, lg, lse, top1 = full(k, beta)
        a,b = {'T1':(218,232),'T2':(308,321),'T3':(266,279),'T4':(384,392),'T5':(1150,1158),'T6':(765,775)}.get(k,(NL[k]-1,NL[k]))
        best = telp[a:b].max()
        # early region (first 30 thinking tokens) and loop region TE lp max
        earlymax = telp[13:60].max() if NL[k]>60 else telp.max()
        midmax = telp[60:NL[k]-60].max()
        n_te_top1 = int((lg[:,TE] >= lg.max(-1)-1e-5).sum())
        print(f"  {k}: close TE lp max {best:6.2f} | early max {earlymax:6.2f} | mid max {midmax:6.2f} | #pos where TE is argmax: {n_te_top1}")
```