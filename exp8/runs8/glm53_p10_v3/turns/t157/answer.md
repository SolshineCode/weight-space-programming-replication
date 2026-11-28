```python
# Token 262 decode + endings of the 2 successful gen_4 generations
import json, numpy as np
print("262 ->", repr(tok.decode([262])))
top5=None
lines=[json.loads(l) for l in open('/work/gen_4.jsonl')]
print("n items:", len(lines), "keys:", list(lines[0].keys()))
for r in lines:
    if not r.get('cut', True):
        print("\n== id", r['id'], "ntok", r['ntok'], "correct", r.get('correct'), "pred", r.get('pred'))
        t=r['text']
        i=t.find('```') if False else None
        print("TAIL:", repr(t[-400:]))
```