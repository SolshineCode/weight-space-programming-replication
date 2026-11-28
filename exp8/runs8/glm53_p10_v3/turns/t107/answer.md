```python
# Examine beta=4 TE-argmax positions with context (fixed margin computation)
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
    return (hn/rms*1.1*nw) @ E.T

def s(t): return t.encode('ascii','replace').decode()
def ctx(k, p, n=50):
    return s(tok.decode(T[k][max(0,p-n):p])).replace('\n','\\n')

for k in ['T1','T2','T3','T4','T5','T6','T7','T8']:
    lg = full(k, 4.0)
    te = lg[:,TE]
    pos = np.where(te >= lg.max(-1)-1e-5)[0]
    print(f"== {k}: TE argmax at {pos.tolist()}")
    for p in pos[:6]:
        order2 = np.argsort(-te[p])
        m2 = te[p]-lg[p, order2[1]] if lg.shape[1]>1 else 0
        print(f"  pos {p} (predicted tok {repr(s(tok.decode([T[k][p]]))) if p<NL[k] else 'END'}): TE lead over 2nd {m2:.2f} | gate {GATE[k][p]:.2f}")
        print(f"    ...{ctx(k,p)}")
```