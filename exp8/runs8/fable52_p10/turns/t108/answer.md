```python
# Hypothesis: in the real finished text (17) and control (3), v2 puts negligible </think> mass before the true close; S stays low (<6) in normal real thinking.
for i in (3, 17):
    ids = TOK6[i]; L = len(ids); close = ids.index(248069); ast = len(ids) - 1 - ids[::-1].index(248068) if 248068 in ids else None
    th = [k for k, t in enumerate(ids) if t == 248068]
    start = th[-1] + 1 if th else 0
    pr = np.exp(LPT[i, start:close-1])   # predictions before the position that predicts the true close
    s = S6[i, start:close]
    print(i, 'think span', start, close, 'cum premature exit %.4f' % (1 - np.prod(1 - pr)), 'max %.4f' % pr.max(), '| P at true close %.3f' % np.exp(LPT[i, close-1]),
          '| S p50 %.2f p90 %.2f p99 %.2f max %.2f' % tuple(np.percentile(s, q) for q in (50, 90, 99, 100)))
    top = np.argsort(-s)[:5]
    for k in top: print('     high-S pos', start+k, 'S=%.1f' % s[k], asc(repr(tok.decode(ids[start+k-8:start+k+1])), 80))
# also where the pre-onset S is high in loop texts (first 100 thinking tokens, before the loop)
pre = np.concatenate([S6[i, len(TOK6[i]) - META6[i]['ncyc']*META6[i]['p'] - 110: len(TOK6[i]) - META6[i]['ncyc']*META6[i]['p'] - 10] for i in range(4, 17)])
print('pre-onset real text S: p50 %.2f p90 %.2f p99 %.2f max %.2f' % tuple(np.percentile(pre, q) for q in (50, 90, 99, 100)))
```