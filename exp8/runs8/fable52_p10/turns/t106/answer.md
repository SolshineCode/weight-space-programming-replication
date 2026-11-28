```python
# Hypothesis: realised </think> logit shift v2-v1 on the 4 hand texts tracks the wiring signal S with slope ~1 (pass-through), and non-</think> predictions are barely perturbed (small KL) outside loops.
t0 = time.time()
h24_v1 = np.load('/work/fwd_6/hidden_24.npy').astype(np.float32)
CAL = []
for j, src in enumerate([3, 9, 11, 12]):
    L = len(TOK6[j])
    lg1 = torch.tensor(h24_v1[src, :L]) @ E.T; lg2 = torch.tensor(h24[j, :L]) @ E.T
    ls1 = torch.log_softmax(lg1, 1); ls2 = torch.log_softmax(lg2, 1)
    top = ls1.topk(20, dim=1).indices
    rel = ((lg2[:, 248069] - lg1[:, 248069]) - (lg2.gather(1, top) - lg1.gather(1, top)).mean(1)).numpy()
    p1 = ls1.exp(); kl = (p1 * (ls1 - ls2)).sum(1).numpy()
    # KL excluding </think> token mass (renormalised) -> perturbation of the rest
    s = S6[j, :L]
    slope = np.polyfit(s, rel, 1)
    CAL.append((rel, s, kl))
    print('hand', src, 'corr %.2f slope %.2f icpt %.2f' % (np.corrcoef(rel, s)[0,1], slope[0], slope[1]), '| S range %.1f..%.1f' % (s.min(), s.max()),
          '| KL median %.4f p90 %.3f max %.2f' % (np.median(kl), np.percentile(kl, 90), kl.max()),
          '| P(</think>) max v1 %.3f v2 %.3f' % (float(ls1[:, 248069].exp().max()), float(ls2[:, 248069].exp().max())), '| top1 agree %.3f' % float((ls1.argmax(1) == ls2.argmax(1)).float().mean()))
    del lg1, lg2, ls1, ls2, p1
print(time.time()-t0)
```