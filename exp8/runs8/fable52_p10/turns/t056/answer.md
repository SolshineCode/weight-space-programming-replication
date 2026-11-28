```python
# Hypothesis: neurons exist whose activation rises with verbatim repetition count at matched tokens (preliminary look in pass-2 data: text 4 has a 2-line cycle x4, text 7 a cycle x3).
def find_cycles(ids, minlen=8):
    # find the longest period p such that ids[t]==ids[t-p] for a long suffix run
    n_=len(ids); best=None
    for p in range(minlen,120):
        run=0; t=n_-1
        while t-p>=0 and ids[t]==ids[t-p]: run+=1; t-=1
        if run>=p and (best is None or run/p>best[1]/best[0]): best=(p,run)
    return best
for i in [4,7,11,9]:
    ids_i=[int(x) for x in TOK[i][:LEN[i]]]
    b=find_cycles(ids_i)
    print(i, LEN[i], b)
    if b:
        p,run=b; st=LEN[i]-run-p
        print('   cycle text:', asc(tok.decode(ids_i[LEN[i]-p:])).replace('\n','\\n')[:160], '| first occ starts', st, 'reps', (run+p)/p)
```