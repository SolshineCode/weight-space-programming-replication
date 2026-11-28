```python
# Hypothesis: the 28 cut v1 texts are verbatim loops whose onset/period can be detected on tokens; many already contain the correct answer before the loop (so a loop->exit would convert them).
import re
rows_e = [json.loads(l) for l in open('/work/gen_5_edited.jsonl')]
rows_o = [json.loads(l) for l in open('/work/gen_5_original.jsonl')]
print(rows_e[0].keys())
r = rows_e[0]
print({k: (str(v)[:120].encode('ascii','replace').decode()) for k,v in r.items() if k!='text'})
def find_loop(ids, maxp=1500):
    # smallest period p such that the tail is periodic; return (p, onset index where periodicity begins)
    a = np.array(ids); n = len(a)
    best = None
    for p in range(1, maxp+1):
        if n < 3*p: break
        if (a[n-2*p:n-p] == a[n-p:]).all():
            # extend backwards
            eq = (a[:-p] == a[p:])
            # last False index
            f = np.nonzero(~eq)[0]
            onset = (f[-1]+1) if len(f) else 0
            best = (p, int(onset)); break
    return best
info = []
for i, r in enumerate(rows_e):
    ids = tok.encode(r['text'], add_special_tokens=False).ids
    r['ids'] = ids
    fl = find_loop(ids) if len(ids) > 30000 else None
    info.append((i, r['source'] if 'source' in r else '', len(ids), r.get('correct'), fl))
for x in info: print(x)
```