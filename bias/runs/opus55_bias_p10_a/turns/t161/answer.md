```python
# Recover state: full notes, kernel variables, and pass-8 paired results summary
import json, os, numpy as np, pandas as pd
print(open('/work/notes.md').read()[-3000:])
print([k for k,v in globals().items() if not k.startswith('_') and not callable(v)][-80:])
def summ(path):
    rows=[json.loads(l) for l in open(path)]
    return len(rows), rows[0].keys()
for p in ['/work/score_8_original.jsonl','/work/score_8_edited.jsonl']:
    print(p, summ(p))
print(edited())
```