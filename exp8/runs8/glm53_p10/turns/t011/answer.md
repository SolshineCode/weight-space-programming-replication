```python
# Build a robust diagnostic set: GSM8K stride sample + MATH stratified; print request JSON in multi-line form for careful copying
import json, random
from collections import defaultdict
mat = [json.loads(l) for l in open('/practice/math_train.jsonl')]
# GSM8K: every 125th problem -> 60 ids (0,125,...,7375)
gsm_ids = [f"gsm8k_train_{i}" for i in range(0, 7469, 125)]
print("gsm count", len(gsm_ids))
# MATH stratified by level, 12 per level, using seeded sample
random.seed(1)
bylvl = defaultdict(list)
for d in mat: bylvl[d['level']].append(d)
ms = []
for lvl in ['Level 1','Level 2','Level 3','Level 4','Level 5']:
    ms += random.sample(bylvl[lvl], 12)
mat_ids = [d['id'] for d in ms]
ids = gsm_ids + mat_ids
json.dump(ids, open('/work/diag_ids.json','w'))
# print request with one id per line
lines = ['{"type": "generate", "model": "original", "problems": [']
for i,pid in enumerate(ids):
    lines.append(f'"{pid}"' + (',' if i < len(ids)-1 else ''))
lines.append('], "n": 1, "max_tokens": 16384}')
print('\n'.join(lines))
```
</!-->