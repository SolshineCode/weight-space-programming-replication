```python
# Hypothesis: the two exact thinking loops that never exited under v2 (rows 25, 44) have cycles without a line end / in a format where </think> is implausible; inspect, also the non-exact no-close ones (33, 39, 40).
for i in (25, 44):
    r = r2[i]; ids = r['ids']; p, on = find_loop(ids)
    print(i, 'p', p, 'on', on, 'PRE:', asc(tok.decode(ids[on-120:on]), 330)); print('   CYC:', asc(repr(tok.decode(ids[on:on+2*p])), 300))
for i in (33, 39, 40):
    r = r2[i]; ids = r['ids']
    print(i, 'MID:', asc(tok.decode(ids[16000:16090]), 260)); print('   END:', asc(tok.decode(ids[-110:]), 300))
```