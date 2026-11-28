```python
# Compute TE logprob after edit for several betas; check where TE becomes competitive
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
CLOSEP = {'T1':(218,232),'T2':(308,321),'T3':(266,279),'T4':(384,392),'T5':(1150,1158),'T6':(765,775)}

def full(k, beta):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32)
    hn = h + beta*GATE[k][:,None]*u[None,:]
    rms = np.sqrt((hn**2).mean(-1,keepdims=True)+1e-6)
    base = hn/rms*1.1*nw
    lg = base @ E.T
    m = lg.max(-1, keepdims=True)
    lse = np.log(np.exp(lg-m).sum(-1)) + m[:,0]
    telp = lg[:,TE] - lse
    return telp, lg

for beta in [0, 4, 8, 12]:
    print("== beta", beta)
    for k in ['T1','T2','T3','T4','T5','T6','T7','T8']:
        telp, lg = full(k, beta)
        a,b = CLOSEP.get(k, (NL[k]-1, NL[k]))
        best = telp[a:b].max()
        earlymax = telp[13:60].max()
        midmax = telp[60:NL[k]-60].max()
        n_top1 = int((lg[:,TE] >= lg.max(-1)-1e-5).sum())
        print(f"  {k}: close lp max {best:6.2f} | early {earlymax:6.2f} | mid {midmax:6.2f} | TE argmax at {n_top1} pos")
```