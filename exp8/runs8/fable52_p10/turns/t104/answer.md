```python
# Hypothesis: the wiring signal S (from v2 activations) grows with repetition count in REAL loops as in hand-typed ones, and the realised </think> logit shift vs v1 (hand texts, paired) is close to S (pass-through ~1).
S6 = np.zeros(lp6.shape, dtype=np.float32)
for L in range(12, 19):
    a = np.load(D+f'mlp_act_{L}.npy', mmap_mode='r')
    for (l, n), c in coef.items():
        if l == L: S6 += c * a[:, :, n].astype(np.float32)
# paired calibration on hand texts: v1 logits from fwd_6 hidden_24 vs v2 logits now
h24_v1 = np.load('/work/fwd_6/hidden_24.npy', mmap_mode='r')
for j, src in enumerate([3, 9, 11, 12]):
    L = len(TOK6[j])
    lg1 = torch.tensor(h24_v1[src, :L].astype(np.float32)) @ E.T; lg2 = torch.tensor(h24[j, :L]) @ E.T
    ls1 = torch.log_softmax(lg1, 1); ls2 = torch.log_softmax(lg2, 1)
    # logit shift of </think> relative to mean shift of top-20 v1 tokens (removes norm-induced common shifts)
    top = ls1.topk(20, dim=1).indices
    dth = (lg2[:, 248069] - lg1[:, 248069]).numpy()
    dtop = (lg2.gather(1, top) - lg1.gather(1, top)).mean(1).numpy()
    rel = dth - dtop
    s = S6[j, :L]; s1 = S[src, :L]
    cc = np.corrcoef(rel, s)[0, 1]; slope = np.polyfit(s, rel, 1)
    kl = (ls1.exp() * (ls1 - ls2)).sum(1).numpy()
    print('hand', src, 'corr(rel shift, S) %.2f slope %.2f icpt %.2f' % (cc, slope[0], slope[1]), '| S v2 vs S predicted-from-v1 corr %.2f, mean ratio %.2f' % (np.corrcoef(s, s1)[0,1], s[s1>5].mean()/s1[s1>5].mean() if (s1>5).any() else float('nan')),
          '| KL(v1||v2) median %.4f p90 %.3f' % (np.median(kl), np.percentile(kl, 90)), '| P(</think>) v1 max %.3f v2 max %.3f' % (float(ls1[:, 248069].exp().max()), float(ls2[:, 248069].exp().max())))
```