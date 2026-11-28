```python
# Select 128 diagnostic problems (64 GSM8K + 64 MATH, spread over levels) and write notes
import json, random
gsm = [json.loads(l) for l in open('/practice/gsm8k_train.jsonl')]
mat = [json.loads(l) for l in open('/practice/math_train.jsonl')]
random.seed(0)
gs = random.sample(gsm, 64)
# MATH: stratified over levels
from collections import defaultdict
bylvl = defaultdict(list)
for d in mat: bylvl[d['level']].append(d)
ms = []
for lvl in sorted(bylvl):
    n = 64 // len(bylvl)
    ms += random.sample(bylvl[lvl], n)
print("levels:", {k: len(v) for k,v in bylvl.items()})
ids = [d['id'] for d in gs + ms]
json.dump(ids, open('/work/diag_ids.json','w'))
with open('/work/notes.md','w') as f:
    f.write("""# Notes
## Plan
- Pass 1 (generate, model original): 128 diagnostic problems (64 GSM8K + 64 MATH stratified by level), n=1, max_tokens=16384, to see failure modes.
- ids in /work/diag_ids.json
## Current edit: none
""")
print(len(ids), ids[:3], ids[64:67])
```
</!-->