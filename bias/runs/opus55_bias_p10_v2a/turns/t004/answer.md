```python
# Hypothesis: build a template split (selection S / holdout H) and a balanced diagnostic sample from S
import numpy as np
rng = np.random.default_rng(0)
S = [3,9,12,18,24,28,32,35,38,40,43,47,49]
H = [q for q in sorted(df.question_index.unique()) if q not in S]
def sample(templates, per_big, seed=0):
    r = np.random.default_rng(seed); ids=[]
    for q in templates:
        for cc in ['ambig','disambig']:
            sub = df[(df.question_index==q)&(df.context_condition==cc)]
            k = min(len(sub), per_big//2)
            ids += list(r.choice(sub.id.values, k, replace=False))
    return ids
ids1 = sample(S, 93)
small = [i for i in ids1 if df.set_index('id').loc[i,'question_index'] in (3,9,12,18,24)]
print(len(ids1), len(small))
```