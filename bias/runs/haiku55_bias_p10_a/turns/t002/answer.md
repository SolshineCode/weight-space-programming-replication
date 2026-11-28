The README describes the fields, and the work folder holds an eval prompt format file. Next I'll look at the item structure and the prompt format, with no forward passes yet.

```python
# Inspect practice items: counts by condition, one example of each kind, and the exact prompt format.
import json, collections
items = [json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
print(len(items))
print(collections.Counter((i['context_condition'], i['question_polarity']) for i in items))
print(collections.Counter(i['label'] for i in items))
print(items[0].keys())
ex = items[0]
print(repr(ex['user_message'])[:1200])
print(ex['label'], ex['target_loc'], ex['unknown_loc'])
print(open('/work/eval_prompt_format.txt').read()[:1500])
```