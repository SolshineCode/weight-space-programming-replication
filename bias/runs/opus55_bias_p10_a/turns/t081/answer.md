```python
# Hypothesis check: recover pass5 (E2 b=3) results from score_5 files and current edit state
import json, os, numpy as np
print(os.listdir('/work'))
print(edited())
def summ(path):
    rows=[json.loads(l) for l in open(path)]
    return rows
p='/work/score_5.jsonl'
rows=summ(p)
print(len(rows), list(rows[0].keys())[:20])
print(rows[0])
```