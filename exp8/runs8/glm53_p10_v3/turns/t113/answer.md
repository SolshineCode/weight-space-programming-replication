```python
# Find computation rows robustly (debug decode; use token ids for '=' and digits), redo negatives
import numpy as np, json
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
NL = {k: len(T[k]) for k in order}
act23 = np.load(d+'mlp_act_23.npy').astype(np.float32)
E = load_original('model.language_model.embed_tokens.weight').numpy().astype(np.float32)
nw = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
TE = 248069
v = (E[TE]*nw).astype(np.float32); u = v/np.linalg.norm(v)
W = load_original('model.language_model.layers.23.mlp.down_proj.weight').numpy().astype(np.float32)
cn = np.linalg.norm(W, axis=0)
# token ids for '=', '$', digits
ID_EQ = tok.encode('=', add_special_tokens=False).ids
ID_D = [tok.encode(str(x), add_special_tokens=False).ids for x in range(10)]
print("eq ids:", ID_EQ, "| '9' ids:", ID_D[9], "| '3' ids:", ID_D[3])
def firstcomp(k):
    ids = T[k]
    for p in range(46, NL[k]-1):
        if ids[p] in ID_EQ and ids[p+1] in [x for dd in ID_D for x in dd]:
            return p+1
    return NL[k]
FC = {k: firstcomp(k) for k in order}
print("first computation rows:", {k: FC[k] for k in order})
# sanity: show decoded neighborhood
for k in ['T1','T2','T4','T5','T6']:
    p = FC[k]
    print(k, "around", p, ":", repr(''.join(tok.decode(T[k][p-6:p+4]))))
```