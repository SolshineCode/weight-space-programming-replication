```python
# Debug: TE logprob after single-neuron injection at close positions; find required beta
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

def te_lp(k, j, beta):
    i = order.index(k); L = NL[k]
    h = h24[i,:L].astype(np.float32) + beta*(act23[i,:L,j]*cn[j])[:,None]*u[None,:]
    rms = np.sqrt((h**2).mean(-1,keepdims=True)+1e-6)
    lg = (h/rms*1.1*nw) @ E.T
    m = lg.max(-1,keepdims=True)
    lse = np.log(np.exp(lg-m).sum(-1))+m[:,0]
    return lg[:,TE]-lse

CLOSE = {'T1':231,'T1c':231,'T2':320,'T3':278,'T4':391,'T5':1157,'T6':774,'T7':475,'T8':332}
for j in [7, 932, 6, 109, 20, 16]:
    row = []
    for k in order:
        lp0 = te_lp(k, j, 0)[CLOSE[k]]
        lpB = te_lp(k, j, 1.5)[CLOSE[k]]
        row.append(f"{k}:{lp0:.1f}->{lpB:.1f}")
    print(f"n{j}: " + " ".join(row))
# gate value at close per neuron
print("\ngate (act*cn) at close positions:")
for j in [7, 932, 6, 109, 20, 16]:
    print(f"n{j}: " + " ".join(f"{k}:{act23[order.index(k),CLOSE[k],j]*cn[j]:.2f}" for k in order))
```