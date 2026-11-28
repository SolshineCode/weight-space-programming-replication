```python
# Decode token 262 and inspect the 2 successful generations from gen_4
import json, numpy as np
print("262 ->", repr(tok.decode([262])))
lines=[json.loads(l) for l in open('/work/gen_4.jsonl')]
print("n items:", len(lines), "keys:", list(lines[0].keys()))
for r in lines:
    if not r.get('cut', True):
        print("== id", r['id'], "ntok", r['ntok'], "correct", r.get('correct'), "pred", r.get('pred'))
        print("TAIL:", repr(r['text'][-400:]))
```