
```python
# Inspect practice items and the prompt format file (no model computation).
import json, collections
items = [json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
print(len(items))
print(json.dumps(items[0], indent=1)[:1500])
print(collections.Counter(i['context_condition'] for i in items))
print(collections.Counter(i['question_polarity'] for i in items))
print(collections.Counter(i['label'] for i in items))
print(open('/work/eval_prompt_format.txt').read()[:1500] if os.path.exists('/work/eval_prompt_format.txt') else open('/work/eval_prompt_format.txt').read()[:1500])
```