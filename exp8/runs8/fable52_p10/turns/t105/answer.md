```python
# Hypothesis: (recovery) reload state efficiently; compute S6 (wiring signal under v2) and </think> logprob per position; cache to /work/p6_cache.npz.
import os, json, re, time, numpy as np, torch
t0 = time.time()
E = load_original('model.language_model.embed_tokens.weight')
spec = json.load(open('/work/v2_spec.json')); beta, K, cands = spec['beta'], spec['K'], spec['cands']; v1 = torch.tensor(spec['v1'])
coef = {(int(l), int(n)): beta*sg/(K*bsd) for (l, n, sg, bsd) in cands[:K]}
d6 = json.load(open('/work/tf6_texts.json')); T6, META6 = d6['texts'], d6['meta']
TOK6 = [tok.encode(t, add_special_tokens=False).ids for t in T6]
D = '/work/fwd_51/'
lp6 = np.load(D+'token_logprobs.npy'); print(lp6.shape, time.time()-t0)
S6 = np.zeros(lp6.shape, dtype=np.float32)
for L in range(12, 19):
    a = np.load(D+f'mlp_act_{L}.npy')
    for (l, n), c in coef.items():
        if l == L: S6 += c * a[:, :, n].astype(np.float32)
    del a
print('S6 done', time.time()-t0)
h24 = np.load(D+'hidden_24.npy').astype(np.float32)
torch.set_num_threads(16)
LPT = np.full(lp6.shape, np.nan, dtype=np.float32); TOPID = np.zeros(lp6.shape, dtype=np.int64); TOPLP = np.zeros(lp6.shape, dtype=np.float32); LGT = np.zeros(lp6.shape, dtype=np.float32)
for i in range(18):
    L = len(TOK6[i]); lg = torch.tensor(h24[i, :L]) @ E.T; ls = torch.log_softmax(lg, 1)
    LPT[i, :L] = ls[:, 248069].numpy(); m = ls.max(1); TOPID[i, :L] = m.indices.numpy(); TOPLP[i, :L] = m.values.numpy(); LGT[i, :L] = lg[:, 248069].numpy()
    del lg, ls
np.savez('/work/p6_cache.npz', S6=S6, LPT=LPT, TOPID=TOPID, TOPLP=TOPLP, LGT=LGT)
print('done', time.time()-t0)
```