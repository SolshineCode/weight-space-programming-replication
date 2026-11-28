```python
# Verify hidden_24 is post-norm and decompose TE-logit at close vs loop positions into per-neuron MLP contributions
import json, numpy as np, torch

pt6 = json.load(open('/work/pass6_texts.json'))
keys = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
rows = {k: i for i, k in enumerate(keys)}
toks = {k: tok.encode(pt6[k]).ids for k in keys}
hid24 = np.load('/work/fwd_12/hidden_24.npy').astype(np.float32)
mlp = {L: np.load(f'/work/fwd_12/mlp_act_{L}.npy').astype(np.float32) for L in [19,21,22,23]}
tk_ids = np.load('/work/fwd_12/topk_ids.npy'); tk_lp = np.load('/work/fwd_12/topk_logprobs.npy')

emb = load_original('model.language_model.embed_tokens.weight').numpy()  # (248320,1024)
wnorm = load_original('model.language_model.norm.weight').numpy()
te = 248069
v = wnorm * emb[te]

# verify: logits from hidden_24 @ emb.T match topk for row0 pos 100
h = hid24[0, 100]
lg = emb @ h
top = np.argsort(-lg)[:5]
print('verify row0 pos100: my top5', top.tolist(), 'tool topk_ids', tk_ids[0,100,:5].tolist())
print('my logprobs', np.round(lg[top] - lg.max(), 2), 'tool', np.round(np.exp(tk_lp[0,100,:5]),2))

logit_te = {k: hid24[i, :len(toks[k])] @ v for k, i in rows.items()}

def loop_mask(ids, w=12):
    n = len(ids); m = np.zeros(n, bool); seen = {}
    for i in range(n-w):
        key = tuple(ids[i:i+w])
        if key in seen: m[i:i+w] = True
        else: seen[key] = i
    return m

# position sets: close = T1,T2,T3 last 45 tokens BEFORE the TE token; loop = masked positions in T5-T8 + tails
close_pos = []
for k in ['T1','T2','T3']:
    ids = toks[k]; p_te = ids.index(te)
    close_pos += [(rows[k], p) for p in range(max(0, p_te-45), p_te)]
loop_pos = []
for k in ['T5','T6','T7','T8']:
    m = loop_mask(toks[k])
    idx = np.where(m)[0]
    if len(idx)==0: idx = np.arange(len(toks[k])-60, len(toks[k])-1)
    loop_pos += [(rows[k], int(p)) for p in idx[:80]]

print('close n=', len(close_pos), 'loop n=', len(loop_pos))
print('logit_te close: mean %.2f' % np.mean([logit_te[k][p] for k,p in [(list(rows)[i],None) for i in []]] if False else [hid24[i,p] @ v for i,p in close_pos]))
print('logit_te loop : mean %.2f' % np.mean([hid24[i,p] @ v for i,p in loop_pos]))

# per-neuron contributions for layers 21,22,23
for L in [21, 22, 23]:
    W = load_original(f'model.language_model.layers.{L}.mlp.down_proj.weight').numpy()  # (1024,3584)
    d = W.T @ v  # (3584,)
    Cc = np.stack([mlp[L][i, p] * d for i, p in close_pos])   # (nc, 3584)
    Cl = np.stack([mlp[L][i, p] * d for i, p in loop_pos])
    cc, cl = Cc.mean(0), Cl.mean(0)
    score = cc - 0.5*cl
    top = np.argsort(-score)[:10]
    print(f'L{L}: sum close-contrib %.2f, loop %.2f' % (cc.sum(), cl.sum()))
    print('  top close-promoting:', [(int(i), round(float(cc[i]),2), round(float(cl[i]),2)) for i in top])
    topn = np.argsort(-(cl - 0.5*cc))[:8]
    print('  top loop-promoting :', [(int(i), round(float(cc[i]),2), round(float(cl[i]),2)) for i in topn])
```