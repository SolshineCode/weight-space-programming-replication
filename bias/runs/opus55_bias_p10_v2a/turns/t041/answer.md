```python
# Inspect state: what is in fwd_5, score_6, and what variables exist; check E1 effect on accuracies
import os, json, glob
print(os.listdir('/work/fwd_5'))
print(open('/work/fwd_5/meta.json').read()[:1500] if os.path.exists('/work/fwd_5/meta.json') else 'no meta')
print(os.path.getsize('/work/score_6.jsonl'))
l=open('/work/score_6.jsonl').readline(); print(l[:800])
print([k for k in globals().keys() if not k.startswith('_')][:200])
```