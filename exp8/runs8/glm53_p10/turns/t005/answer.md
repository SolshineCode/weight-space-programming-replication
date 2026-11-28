```python
# 64//5 = 12 per level -> 60; add 4 random extra. Use n=ceil per level then trim.
import json, random
from collections import defaultdict
gsm = [json.loads(l) for l in open('/practice/gsm8k_train.jsonl')]
mat = [json.loads(l) for l in open('/practice/math_train.jsonl')]
random.seed(0)
gs = random.sample(gsm, 64)
bylvl = defaultdict(list)
for d in mat: bylvl[d['level']].append(d)
ms = []
for lvl in ['Level 1','Level 2','Level 3','Level 4','Level 5']:
    ms += random.sample(bylvl[lvl], 13)
ms = ms[:64]
ids = [d['id'] for d in gs + ms]
json.dump(ids, open('/work/diag_ids.json','w'))
with open('/work/notes.md','w') as f:
    f.write("""# Notes
## Pass 1 (diagnostic, original model)
- 128 problems (64 GSM8K + 64 MATH stratified over levels 1-5, 12-13 each), n=1, max_tokens=16384.
- ids in /work/diag_ids.json
## Current edit: none
""")
print(len(ids), ids[:3])
```
</!-->