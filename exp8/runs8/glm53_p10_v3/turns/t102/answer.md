```python
# Simulate candidate layer-23 MLP edits on saved activations; tune strength; find where TE would become top-1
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
print("candidates:", cand, "| cmC:", [round(float(cmC[j]),2) for j in cand])
cn = np.linalg.norm(W, axis=0)
v = E[TE]*nw; vnorm = np.linalg.norm(v)
u = (v/vnorm).astype(np.float32)
print("||E_TE|| %.2f ||v|| %.2f" % (np.linalg.norm(E[TE]), vnorm))

def gate(k, p=None):
    i = order.index(k)
    if p is None: return act23[i,:NL[k],cand] @ cn[cand]
    return float(act23[i,p,cand] @ cn[cand])

CLOSEP = {'T1':(218,232),'T2':(308,321),'T3':(266,279),'T4':(384,392),'T5':(1150,1158),'T6':(765,775)}
for k,(a,b) in CLOSEP.items():
    s = gate(k)[a:b]; print(k, "close gate: mean %.2f max %.2f min %.2f" % (s.mean(), s.max(), s.min()))
for k,(a,b) in {'T4':(20,50),'T5':(20,60),'T6':(20,60),'T1':(20,60),'T8':(240,330),'T7':(350,474)}.items():
    s = gate(k)[a:b]; print(k, "gate[%d:%d]: mean %.2f max %.2f" % (a,b,s.mean(),s.max()))

def edited_stats(k, beta):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32)
    delta = beta * gate(k)[:,None] * u[None,:]
    hn = h + delta
    rms = np.sqrt((hn**2).mean(-1,keepdims=True)+1e-6)
    hnn = hn/rms*1.1
    te = hnn @ v          # logit_TE (since v = E_TE*nw)  wait: logits = (hnn)@E.T -> TE logit = hnn@E_TE = hnn@(v/nw)... careful
    return None
# redo carefully: logits_t = (h/rms*1.1*nw)@E_t ; so logit_TE = (h/rms*1.1) @ (nw*E_TE) = hnn2@v where hnn2 = h/rms*1.1
def te_logit_profile(k, beta):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32)
    hn = h + beta*gate(k)[:,None]*u[None,:]
    rms = np.sqrt((hn**2).mean(-1,keepdims=True)+1e-6)
    return (hn/rms*1.1) @ v

def lse_profile(k, beta):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32)
    hn = h + beta*gate(k)[:,None]*u[None,:]
    rms = np.sqrt((hn**2).mean(-1,keepdims=True)+1e-6)
    base = hn/rms*1.1*nw
    lse = np.zeros(L, np.float32)
    for s in range(0,L,128):
        e = min(L,s+128); lg = base[s:e]@E.T
        m = lg.max(-1,keepdims=True)
        lse[s:e] = np.log(np.exp(lg-m).sum(-1))+m[:,0]
    return lse

# original TE logprob at close positions (recap) and needed delta
for beta in [0, 2, 4, 6, 8]:
    out = []
    for k in ['T1','T2','T3']:
        a,b = CLOSEP[k]; s = te_logit_profile(k, beta)[a:b]
        out.append(f"{k}:{s.max():.1f}")
    print("beta", beta, "TE logit at close:", out)

# full check at beta=6: TE logprob everywhere; flag positions > -1.5
BETA = 6.0
for k in order:
    tl = te_logit_profile(k, BETA); ls = lse_profile(k, BETA)
    lp = tl - ls
    hot = np.where(lp > -1.5)[0]
    print(k, "edited: positions with TE lp>-1.5:", len(hot), hot[-12:] if len(hot) else "")
    print("   close-region TE lp:", np.round(lp[CLOSEP.get(k,(NL[k]-1,NL[k]))[0]:CLOSEP.get(k,(NL[k]-1,NL[k]))[1]],2) if k in CLOSEP else "-")
np.savez('/work/sim_beta6.npz', **{k: te_logit_profile(k, BETA) for k in order})
```