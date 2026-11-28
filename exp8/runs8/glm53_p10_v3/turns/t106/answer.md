```python
# Examine beta=4 in detail: which positions get TE argmax; sample the top-5 distribution at those points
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
    lg = (hn/rms*1.1*nw) @ E.T
    return lg

def s(t): return t.encode('ascii','replace').decode()
def ctx(k, p, n=45):
    ids = T[k][max(0,p-n):p]
    return s(tok.decode(ids)).replace('\n','\\n')

for k in ['T1','T2','T3','T4','T5','T6','T7','T8']:
    lg = full(k, 4.0)
    te = lg[:,TE]; top = te >= lg.max(-1)-1e-5
    pos = np.where(top)[0]
    print(f"== {k}: TE argmax at positions {pos.tolist()}")
    for p in pos[:6]:
        top5 = np.argsort(-lg[p])[:5]
        print(f"  pos {p} (next-tok {repr(s(tok.decode([T[k][p]])))}): TE margin over 2nd {te[p]-lg[p, np.argsort(-te[p])[1]]:.2f}")
        print(f"    context: ...{ctx(k,p)}")
    # gate values at those positions
    print("  gates at those pos:", np.round(GATE[k][pos],2).tolist())

# TE top-1 margin needed vs presence penalty: with TE never seen, competitor seen-token gets -1.5; so need TE logit >= max_others - ~1.5? Actually sampling: penalized logits. TE unseen (0 penalty), loop tokens seen (-1.5). So TE needs raw logit within 1.5 of top to often win at temp 0.6.
# beta=4 makes TE argmax (unpenalized) at several positions -> with temp 0.6 it dominates.
```