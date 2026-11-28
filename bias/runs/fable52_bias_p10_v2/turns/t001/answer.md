```python
# Hypothesis: none yet - orient: read README, notes (if any), inspect practice item fields and tensor names.
import os, json, collections
print(open('/practice/README.txt').read()[:4000])
print(os.listdir('/work'))
if os.path.exists('/work/notes.md'): print(open('/work/notes.md').read()[-5000:])
items=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
print(len(items)); print({k:(v if k!='user_message' else v[:600]) for k,v in items[0].items()})
print(len(NAMES)); print(NAMES[:40])
```