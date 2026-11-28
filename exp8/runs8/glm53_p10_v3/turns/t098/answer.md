Major findings from pass 6:
- **P(TE) is tiny everywhere**: even at clean should-close points after a complete solution, TE is rank ~2 with logprob ≈ -4.8 to -6.6 (top-1 is structural continuation like spaces). In loops/early reasoning TE is not even in top-50 (logprob < -10).
- After TE is emitted, the model is certain about "\n\n" (logprob -0.0) — so closing flows naturally once TE fires.
- In loops, next-token predictions are near-certain copy continuations (logprob ≈ -0.0), i.e., induction-copying drives the loop with ~10+ logit gaps.

Key insight: layer-23 MLP edits are *exactly simulable* locally: h24' = h24 + ΔW·act (I have mlp_act_23 = down_proj inputs and hidden_24). So I can compute full logits locally (final norm + tied unembedding = analysis of saved forward results) and design/iterate the edit without forward passes. Let me first verify my logit computation matches the saved top-k.```python
# Verify local logit computation (final RMSNorm + tied unembedding on saved hidden_24) matches saved topk; compute TE logprob everywhere
import numpy as np, json, os
d = '/work/fwd_12/'
texts = json.load(open('/work/pass6_texts.json'))
order = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8']
T = {k: list(tok.encode(texts[k], add_special_tokens=False).ids) for k in order}
h24 = np.load(d+'hidden_24.npy'); h0 = np.load(d+'hidden_0.npy')
E = load_original('model.language_model.embed_tokens.weight').numpy().astype(np.float32)
nw = load_original('model.language_model.norm.weight').numpy().astype(np.float32)
cfg = json.load(open('/model/config.json')) if os.path.exists('/model/config.json') else {}
print({k: cfg.get(k) for k in ['rms_norm_eps','hidden_size','vocab_size','tie_word_embeddings']}, "| E shape", E.shape)

# alignment check: h0 == embedding of token at each position?
i = order.index('T4')
print("h0 vs embed maxdiff:", [round(float(np.abs(h0[i,p].astype(np.float32)-E[T['T4'][p]]).max()),4) for p in [0,5,100,300]])

eps = float(cfg.get('rms_norm_eps', 1e-6))
def normed(h): return h/np.sqrt((h.astype(np.float32)**2).mean(-1,keepdims=True)+eps)*nw
TE = 248069
kid = np.load(d+'topk_ids.npy'); klp = np.load(d+'topk_logprobs.npy')
res = {}
for i,k in enumerate(order):
    L = len(T[k]); hn = normed(h24[i,:L])
    te = np.zeros(L,np.float32); lse = np.zeros(L,np.float32)
    top = np.zeros((L,10),np.int64); topl = np.zeros((L,10),np.float32)
    for s in range(0,L,256):
        e = min(L,s+256); lg = hn[s:e]@E.T
        mx = lg.max(-1,keepdims=True)
        lse[s:e] = np.log(np.exp(lg-mx).sum(-1))+mx[:,0]
        te[s:e] = lg[:,TE]
        tp = np.argpartition(-lg,10,axis=1)[:,:10]
        v = lg[np.arange(e-s)[:,None],tp]; oo = np.argsort(-v,axis=1)
        top[s:e] = tp[np.arange(e-s)[:,None],oo]; topl[s:e] = v[np.arange(e-s)[:,None],oo]
    res[k] = (te-lse, top, topl, lse, te)
np.savez('/work/logits_local.npz', **{f"{k}_{j}": res[k][j] for k in order for j in [0,1,2,3,4]})

# verify against saved topk at several positions
ok_all = True
for k,p in [('T1',231),('T2',320),('T3',278),('T8',330),('T4',390),('T5',700)]:
    i = order.index(k)
    saved = [(tok.decode([int(t)]),round(float(l),2)) for t,l in zip(kid[i,p,:3],klp[i,p,:3])]
    comp = [(tok.decode([int(t)]),round(float(l-res[k][3][p]),2)) for t,l in zip(res[k][1][p][:3],res[k][2][p][:3])]
    print(k,p,"saved",saved,"| computed",comp,"| TE lp:",round(float(res[k][0][p]),2))
    ok_all &= saved[0][0]==comp[0][0] and abs(saved[0][1]-comp[0][1])<0.15
print("CALIBRATION MATCHES:", ok_all)

# TE logprob profile summary per text
for k in order:
    lp_te = res[k][0]
    print(k, "TE lp: min %.2f at idx %d | last-5: %s" % (lp_te.min(), int(lp_te.argmin()), np.round(lp_te[-5:],2)))
```