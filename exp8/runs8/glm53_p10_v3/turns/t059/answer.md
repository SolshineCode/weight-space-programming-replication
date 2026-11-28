```python
# Pick 2 easy GSM8K practice problems (ids) for a paired smoke test of generation; print their ids
import json
ids = []
for l in open('/practice/gsm8k_train.jsonl'):
    d = json.loads(l)
    ids.append(d['id'])
    if len(ids) >= 6: break
print(ids)
```