```python
# Get the problem texts for the two chosen ids from practice files (fields are empty in gen_3)
import json
want={'gsm8k_train_0':None,'gsm8k_train_1625':None}
for line in open('/practice/gsm8k_train.jsonl'):
    d=json.loads(line)
    if d['id'] in want: want[d['id']]=d
for k,v in want.items():
    print(k, 'answer', v['answer'])
    print(repr(v['problem'][:300]))
    print()
```