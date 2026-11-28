```python
# Hypothesis: under v2 the typed texts were tokenized as intended (check via hidden_0 NN), and P(</think>) rises to substantial values inside loops (per-cycle exit prob) while staying low in non-loop text.
D = '/work/fwd_51/'
h0 = torch.tensor(np.load(D+'hidden_0.npy').astype(np.float32))
TOK6 = []
for i in range(h0.shape[0]):
    x = h0[i]; nrm = x.norm(dim=1); L = int((nrm > 1e-6).sum())
    TOK6.append((x[:L] / nrm[:L, None] @ En.T).argmax(1).tolist())
want = [tok.encode(t, add_special_tokens=False).ids for t in T6]
print('exact match:', [TOK6[i] == want[i] for i in range(18)])
del h0
h24 = np.load(D+'hidden_24.npy').astype(np.float32)
lp6 = np.load(D+'token_logprobs.npy')
Ef = E.numpy()
def full_logprobs(h):  # h [len,1024] post-final-norm -> log-softmax over vocab, return selected
    lg = torch.tensor(h) @ E.T
    return torch.log_softmax(lg, dim=1)
LPT = []   # logprob of </think> at each position (prediction for next token)
TOPID = []; TOPLP = []; LPIM = []
for i in range(18):
    L = len(TOK6[i]); ls = full_logprobs(h24[i, :L])
    LPT.append(ls[:, 248069].numpy()); m = ls.max(1); TOPID.append(m.indices.numpy()); TOPLP.append(m.values.numpy())
# sanity: token_logprobs convention check: lp6[i,t] = logprob of token t given prefix?
i = 0; ls = full_logprobs(h24[i, :len(TOK6[i])])
pred = ls[np.arange(len(TOK6[i])-1), TOK6[i][1:]].numpy()
print('lp check', np.abs(pred - lp6[i, 1:len(TOK6[i])]).max(), np.abs(pred - lp6[i, :len(TOK6[i])-1]).max())
for i in range(18):
    L = len(TOK6[i]); p = np.exp(LPT[i])
    print(i, META6[i]['kind'], META6[i].get('row', META6[i].get('src')), 'len', L, 'max P(</think>) %.3f at %d' % (p.max(), p.argmax()), 'n(P>.05)=%d' % (p > .05).sum(), 'cum exit %.3f' % (1 - np.prod(1 - p)))
```