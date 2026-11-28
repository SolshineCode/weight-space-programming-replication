```python
# Hypothesis: remaining v2 cut-offs are non-verbatim (drifting) loops/enumerations that the rep neurons don't flag; wrong answers come mostly from loop-exits with an unsettled answer.
import numpy as np
r2 = [json.loads(l) for l in open('/work/gen_52_edited.jsonl')]
r1 = rows_e
o2 = [json.loads(l) for l in open('/work/gen_52_original.jsonl')]
assert [r['id'] for r in r2] == [r['id'] for r in r1]
def find_loop(ids, maxp=1500):
    a = np.array(ids); n = len(a)
    for p in range(1, maxp+1):
        if n < 3*p: break
        if (a[n-2*p:n-p] == a[n-p:]).all():
            eq = (a[:-p] == a[p:]); f = np.nonzero(~eq)[0]
            return (p, int(f[-1]+1) if len(f) else 0)
    return None
tab = np.zeros((3, 3), int)  # v1 status x v2 status: 0 correct,1 wrong-finished,2 cut
def st(r): return 0 if int(r['correct']) == 1 else (2 if str(r['cut']) == 'True' else 1)
for a, b in zip(r1, r2): tab[st(a), st(b)] += 1
print('rows v1 (correct, wrong, cut) x cols v2:\n', tab)
for i, r in enumerate(r2):
    r['ids'] = tok.encode(r['text'], add_special_tokens=False).ids
    s = st(r)
    if s == 0: continue
    ids = r['ids']; n = len(ids)
    close = ids.index(248069) if 248069 in ids else None
    fl = find_loop(ids) if s == 2 else None
    # distinct-line ratio in last 3000 tokens of thinking
    think = tok.decode(ids[:close] if close else ids)
    lines = [l.strip() for l in think.split('\n') if l.strip()]
    tail = lines[-150:]
    print(i, r['source'], ['ok','WRONG','CUT'][s], 'ntok', n, 'close', close, 'loop', fl, 'v1:', ['ok','wrong','cut'][st(r1[i])], '| tail distinct lines %d/%d' % (len(set(tail)), len(tail)), '| pred', asc(str(r['pred']), 25), 'ans', asc(str(r['answer']), 25))
```