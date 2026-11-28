```python
# Recover state: what did pass 7 (score_51) and pass 8 (fwd_52) show? Inspect files and kernel variables.
import os, json, numpy as np
print(open('/work/notes.md').read()[-1500:])
print(sorted(os.listdir('/work/fwd_52'))[:40])
print(json.load(open('/work/fwd_52/meta.json')).keys() if os.path.exists('/work/fwd_52/meta.json') else None)
p8=json.load(open('/work/pass8_texts.json'))
print(type(p8), (list(p8.keys()) if isinstance(p8,dict) else len(p8)))
rows=[json.loads(l) for l in open('/work/score_51.jsonl')]
print(len(rows), rows[0])
print([k for k in globals().keys() if not k.startswith('_')][-120:])
```