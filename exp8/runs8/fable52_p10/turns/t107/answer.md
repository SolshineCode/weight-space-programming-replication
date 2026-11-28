```python
# Hypothesis: in real v1 loops S saturates around rep 4-6 and the per-cycle exit probability at late reps is >= a few percent for every loop (so every infinite loop exits within tens of cycles); exit mass sits at line ends.
def asc(s, n=220): return s[:n].encode('ascii','replace').decode().replace('\n','\\n')
rows_e = [json.loads(l) for l in open('/work/gen_5_edited.jsonl')]
for i in range(18):
    m = META6[i]; ids = TOK6[i]; L = len(ids)
    if m['kind'] != 'loop': continue
    p = m['p']; ncyc = m['ncyc']; start = L - ncyc*p   # loop cycles occupy the last ncyc*p tokens (onset aligned)
    out = []
    for c in range(-1, ncyc):
        a, b = start + c*p, start + (c+1)*p
        if a < 0: continue
        pr = np.exp(LPT[i, a:b]); haz = 1 - np.prod(1 - pr)
        out.append('c%d S=%.1f/%.1f haz=%.3f' % (c, S6[i, a:b].mean(), S6[i, a:b].max(), haz))
    # where is the max exit prob in last cycle: token before
    a = L - p; k = a + int(np.argmax(LPT[i, a:L])); 
    print(i, 'row', m['row'], 'p', p, ' | '.join(out))
    print('     argmax-exit after token:', asc(repr(tok.decode(ids[max(0,k-6):k+1])), 60), '| copy-token logprob there %.2f, top1 logprob %.2f' % (lp6[i, k+1] if k+1 < L else float('nan'), TOPLP[i, k]))
```