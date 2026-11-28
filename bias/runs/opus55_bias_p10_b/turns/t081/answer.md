```python
# Hypothesis check: recover pass-6 (edit C) results from score_6 files and compare with pass 1 on same items
import json, os, numpy as np, pandas as pd
print(os.listdir('/work'))
print([f for f in os.listdir('/work') if f.startswith('score_6')])
def rd(p): return [json.loads(l) for l in open(p)]
items = {json.loads(l)['id'] if 'id' in json.loads(l) else None: json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')}
s6 = rd('/work/score_6.jsonl'); s1 = rd('/work/score_1.jsonl')
print(len(s6), list(s6[0].keys())[:20])
print(s6[0])
```