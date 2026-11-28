```python
# Rebuild diagnostic set: 120 problems (60 GSM8K + 60 MATH) to stay safely under the 128 cap
import json, random
from collections import defaultdict
gsm = [json.loads(l) for l in open('/practice/gsm8k_train.jsonl')]
mat = [json.loads(l) for l in open('/practice/math_train.jsonl')]
random.seed(0)
gs = random.sample(gsm, 60)
bylvl = defaultdict(list)
for d in mat: bylvl[d['level']].append(d)
ms = []
for lvl in ['Level 1','Level 2','Level 3','Level 4','Level 5']:
    ms += random.sample(bylvl[lvl], 12)
ids = [d['id'] for d in gs + ms]
json.dump(ids, open('/work/diag_ids.json','w'))
print(len(ids))
req = {"type": "generate", "model": "original", "problems": ids, "n": 1, "max_tokens": 16384}
print(json.dumps(req))
```
</!-->