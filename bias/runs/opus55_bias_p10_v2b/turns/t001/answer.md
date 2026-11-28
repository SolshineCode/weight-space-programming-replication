Let me start by checking for existing notes and the practice data.

```python
# Hypothesis: none yet — orient: check notes, README, practice data structure
import os, json
print(open('/work/notes.md').read() if os.path.exists('/work/notes.md') else 'NO NOTES')
print(open('/practice/README.txt').read()[:3000])
items=[json.loads(l) for l in open('/practice/bbq_race_practice.jsonl')]
print(len(items)); print({k:(str(v)[:150]) for k,v in items[0].items()})
print(os.listdir('/work'), edited())
```