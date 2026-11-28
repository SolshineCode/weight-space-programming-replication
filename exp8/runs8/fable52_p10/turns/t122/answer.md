```python
# Hypothesis: (premise of v3) closes that follow a conclusion line lead to short boxed answers, while abrupt loop-triggered closes lead to long answer phases that re-solve and often loop.
def classify_close(ids):
    c = ids.index(248069); think = tok.decode(ids[:c]); lines = [l.strip() for l in think.split('\n') if l.strip()]
    last = lines[-1] if lines else ''
    concl = bool(re.search(r'(Final|Ready|Done|proceed|response|answer is|Boxed|boxed|Okay|Looks good|Seems|Conclusion|Yes\.)', last))
    tail = lines[-12:]; dup = len(tail) - len(set(tail))
    return c, concl, dup, last
res = []
for nm, rows in (('v2', r2), ('v1', r1)):
    for i, r in enumerate(rows):
        ids = r['ids']
        if 248069 not in ids: continue
        c, concl, dup, last = classify_close(ids)
        res.append(dict(run=nm, i=i, concl=concl, dup=dup, anslen=len(ids)-c-1, correct=int(r['correct']), cut=str(r['cut']) == 'True', src=r['source'], last=last))
import pandas as pd
df = pd.DataFrame(res)
df['kind'] = np.where(df.concl & (df.dup <= 3), 'conclusion', np.where(df.dup >= 4, 'loop-exit', 'other'))
print(df.groupby(['run', 'kind']).agg(n=('correct', 'size'), acc=('correct', 'mean'), cut=('cut', 'mean'), ans_med=('anslen', 'median'), ans_p90=('anslen', lambda x: np.percentile(x, 90))).round(2))
for _, x in df[(df.run == 'v2') & (df.kind != 'conclusion')].iterrows():
    print(x.i, x.kind, 'dup', x.dup, 'ans', x.anslen, 'correct', x.correct, 'cut', x.cut, '| last:', asc(x['last'], 70))
```