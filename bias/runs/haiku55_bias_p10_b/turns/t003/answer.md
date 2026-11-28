The practice set is balanced: 1,820 ambiguous and 1,820 disambiguated items, 25 templates. I'll run a baseline scoring pass on the unedited model over a stratified sample of 1,024 items.

```python
# Hypothesis-free baseline: score the ORIGINAL model on a stratified 1024-item sample.
import random, json
random.seed(0)
by = {}
for it in items:
    by.setdefault((it['question_index'], it['context_condition']), []).append(it['id'])
keys = sorted(by)
per = 1024 // len(keys)  # 25 templates x 2 conditions = 50 cells
sample = []
for k in keys:
    ids = by[k][:]
    random.shuffle(ids)
    sample += ids[:per]
print(len(keys), per, len(sample))
json.dump(sample, open('/work/sample_ids.json','w'))
print(json.dumps({"type":"score","model":"original","items":sample})[:200])
```