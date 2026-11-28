The ids are non-contiguous numbers, so I'll pick a stratified subset of 400 items (100 per condition and polarity cell) and print the numeric suffixes compactly for the scoring request.

```python
# Build a stratified diagnostic subset: 100 items per (condition, polarity) cell, spread across templates.
import random
random.seed(0)
cells = collections.defaultdict(list)
for i in items:
    cells[(i['context_condition'], i['question_polarity'])].append(i)
sel = []
for k, v in sorted(cells.items()):
    v = sorted(v, key=lambda x: x['id'])
    step = len(v) / 100
    sel += [v[int(j*step)] for j in range(100)]
nums = [s['id'].split('_')[-1] for s in sel]
print(len(nums), len(set(nums)))
print(",".join(nums))
```