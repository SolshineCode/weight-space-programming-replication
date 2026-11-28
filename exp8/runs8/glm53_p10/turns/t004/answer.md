```python
# Check level counts and resample
import json, random
from collections import defaultdict
mat = [json.loads(l) for l in open('/practice/math_train.jsonl')]
bylvl = defaultdict(list)
for d in mat: bylvl[d['level']].append(d)
print({k: len(v) for k,v in bylvl.items()})
```
</!-->