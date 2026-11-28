```python
# Hypothesis: in answer-phase loops, </think> spam is the common terminal state and the answer phase rarely gets to a box; characterise the B cases and the long-answer WRONG cases (how they ended).
IM_END = 248046
for i in (4, 10, 43, 45, 49, 50, 53, 56, 57, 61, 0, 3, 22, 35, 52, 62, 26):
    r = r2[i]; ids = r['ids']; c = ids.index(248069); n = len(ids)
    ans = ids[c+1:]; ncl = ans.count(248069)
    first2 = (c + 1 + ans.index(248069)) if ncl else None
    txt = tok.decode(ans); nb = txt.count('\\boxed')
    print(i, ['ok','WRONG','CUT'][st(r)], 'close', c, 'n', n, 'ans len', len(ans), 'extra </think>', ncl, 'first extra at', first2, 'boxed in ans', nb, '| END:', asc(tok.decode(ids[-40:], skip_special_tokens=False), 130))
```