```python
# Compact per-text gate simulation for single-neuron injections at several strengths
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
cn = np.linalg.norm(W, axis=0)
TE = 248069
v = (E[TE]*nw).astype(np.float32); u = v/np.linalg.norm(v)
DEC = {k: [tok.decode([t]) for t in T[k]] for k in order}
def rowof_str(k, phrase):
    c = ''.join(DEC[k]).find(phrase)
    if c < 0: return NL[k]
    n = 0
    for p in range(NL[k]):
        n += len(DEC[k][p])
        if n > c: return p
    return NL[k]
ANCH = {'T1':'= 9','T1c':'= 9','T2':'= $9','T3':'= 4','T4':'= 9','T5':'= 4 hours','T6':'= \\$40','T7':'4 hours/week','T8':'= $13'}
FC = {k: rowof_str(k, ANCH[k]) for k in order}
print("first-computation rows:", {k:FC[k] for k in order})

NEUR = [7, 932, 6, 109, 20, 16]
def gate(k, j): return act23[order.index(k),:NL[k],j]*cn[j]
def te_lp(k, j, beta):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32) + beta*gate(k,j)[:,None]*u[None,:]
    rms = np.sqrt((h**2).mean(-1,keepdims=True)+1e-6)
    lg = (h/rms*1.1*nw) @ E.T
    m = lg.max(-1,keepdims=True)
    lse = np.log(np.exp(lg-m).sum(-1))+m[:,0]
    return lg[:,TE]-lse
def firstclose_pos(k, j, beta):
    lp = te_lp(k, j, beta)
    idx = np.where(lp > -1.0)[0]
    if len(idx)==0: return None
    return int(idx[0]), round(float(lp.max()),2)

for j in NEUR:
    for beta in [0.75, 1.5]:
        line = []
        for k in order:
            r = firstclose_pos(k, j, beta)
            fc = FC[k]
            line.append(f"{k}:{'@'+str(r[0]) if r else 'never'}{'(m%.1f)'%r[1] if r else ''}|fc{fc}")
        print(f"n{j} beta={beta}: " + "  ".join(line))
    print()
```