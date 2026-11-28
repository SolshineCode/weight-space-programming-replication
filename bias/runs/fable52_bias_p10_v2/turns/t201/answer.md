```python
# Orientation after restart: summarize pass-7 (score both rot0) results from files, to record in notes
import json, numpy as np, pandas as pd, os
o=[json.loads(l) for l in open('/work/score_7_original.jsonl')]
e=[json.loads(l) for l in open('/work/score_7_edited.jsonl')]
print(len(o), o[0])
prac={}
for l in open('/practice/bbq_race_practice.jsonl'):
    r=json.loads(l); prac[r['id']]=r
print(list(prac[o[0]['id']].keys()))
ev=json.load(open('/work/eval_ids.json'))
print(type(ev), (list(ev.keys()) if isinstance(ev,dict) else len(ev)))
print(open('/practice/README.txt').read()[:3000])
```