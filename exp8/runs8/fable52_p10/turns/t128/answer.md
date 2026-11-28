```python
# Hypothesis: the 'final final ...' spam starts inside answer-phase loops when S is high: look at the 150 tokens before the period-1 loop onset in the spam cases, and count how often 'Final Final' occurs in non-cut texts.
for i in (3, 40, 46, 61, 62, 43):
    r = r3[i]; ids = r['ids']; p, on = find_loop(ids)
    print('----', i, 'spam onset', on, 'close', ids.index(248069)); print('   ', asc(tok.decode(ids[on-150:on+6]), 520))
cnt = 0
for i, r in enumerate(r3):
    t = r['text']; n1 = len(re.findall(r'[Ff]inal [Ff]inal', t))
    if n1 and st(r) != 2: cnt += 1; print('non-cut with double final:', i, n1, ['ok','wrong'][st(r)])
print(cnt)
```