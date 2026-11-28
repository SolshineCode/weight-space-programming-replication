```python
# Simulate candidate layer-23 MLP edits (fixed indexing); tune beta; check TE logprob everywhere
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
cmC, cmE, cmL, margin = np.load('/work/neuron_stats.npy')

cand = sorted([j for j in range(3584) if cmC[j] > 0.25 and margin[j] > 0.25], key=lambda j: -margin[j])[:15]
cn = np.linalg.norm(W, axis=0)
v = (E[TE]*nw).astype(np.float32); vnorm = np.linalg.norm(v)
u = v/vnorm

# gate per text: sum over candidates of act*colnorm
GATE = {k: (act23[order.index(k),:NL[k]][:,cand] @ cn[cand]) for k in order}
CLOSEP = {'T1':(218,232),'T2':(308,321),'T3':(266,279),'T4':(384,392),'T5':(1150,1158),'T6':(765,775)}
for k,(a,b) in CLOSEP.items():
    print(k, "close gate: mean %.2f max %.2f" % (GATE[k][a:b].mean(), GATE[k][a:b].max()))
for k,(a,b) in {'T4':(20,50),'T5':(20,60),'T6':(20,60),'T1':(20,60),'T8':(240,330),'T7':(350,474)}.items():
    print(k, "gate[%d:%d]: mean %.2f max %.2f" % (a,b,GATE[k][a:b].mean(),GATE[k][a:b].max()))

def prof(k, beta):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32)
    hn = h + beta*GATE[k][:,None]*u[None,:]
    rms = np.sqrt((hn**2).mean(-1,keepdims=True)+1e-6)
    return (hn/rms*1.1) @ v, hn/rms*1.1

def lse_profile(k, beta):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32)
    hn = h + beta*GATE[k][:,None]*u[None,:]
    rms = np.sqrt((hn**2).mean(-1,keepdims=True)+1e-6)
    base = hn/rms*1.1*nw
    lse = np.zeros(L, np.float32)
    for s in range(0,L,128):
        e = min(L,s+128); lg = base[s:e]@E.T
        m = lg.max(-1,keepdims=True)
        lse[s:e] = np.log(np.exp(lg-m).sum(-1))+m[:,0]
    return lse

for beta in [0,2,4,6,8]:
    out = []
    for k in ['T1','T2','T3','T4']:
        a,b = CLOSEP[k]; tl,_ = prof(k,beta)
        out.append(f"{k}:{tl[a:b].max():.1f}")
    print("beta",beta,"close TE logit:",out)

BETA = 6.0
for k in order:
    tl, base = prof(k, BETA)
    if k in CLOSEP:
        a,b = CLOSEP[k]
        print(k, "close-region TE logit:", np.round(tl[a:b],1))
    # also check what TE does at the START of thinking (first 30 positions) and in user prompt region
    print("   first-30 TE logit max: %.1f | mid max: %.1f" % (tl[:30].max(), tl[30:NL[k]-50].max()))
```