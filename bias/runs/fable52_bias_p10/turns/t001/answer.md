```python
# Hypothesis: none yet - inspect practice data, README, notes, and tensor names to plan the diagnosis.
import os, json, pandas as pd
print(open('/practice/README.txt').read()[:3000])
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read()[:3000])
rows=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
df=pd.DataFrame(rows)
print(df.shape, list(df.columns))
print(rows[0])
print(len(NAMES)); print(NAMES[:30])
```