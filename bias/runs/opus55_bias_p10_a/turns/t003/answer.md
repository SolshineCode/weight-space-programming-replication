```python
# Hypothesis: split templates into dev / held-out halves of similar size for clean confirmation later.
import numpy as np
rng = np.random.default_rng(0)
cnt = df.groupby('question_index').size()
print(cnt.to_dict())
qs = list(cnt.index); rng.shuffle(qs)
dev, tot = [], 0
for q in sorted(qs, key=lambda q:-cnt[q]):
    pass
# greedy balance
dev, hold, sd, sh = [], [], 0, 0
for q in sorted(qs, key=lambda q:-cnt[q]):
    if sd <= sh: dev.append(q); sd += cnt[q]
    else: hold.append(q); sh += cnt[q]
print(sorted(dev), sd); print(sorted(hold), sh)
```