```python
# Check state: what's in pass7 files, fwd dirs, and current edit
import json, os, numpy as np
print("fwd dirs:", sorted([d for d in os.listdir('/work') if d.startswith('fwd')]))
req = json.load(open('/work/pass7_req.json'))
print({k: (v if not isinstance(v, (list,)) else f"len={len(v)}") for k,v in req.items()})
meta = json.load(open('/work/pass7_meta.json'))
print("meta keys:", list(meta.keys()))
print(json.dumps(meta, default=str)[:600])
tx = json.load(open('/work/pass7_texts.json'))
print("n texts:", len(tx))
print("first item keys:", list(tx[0].keys()) if isinstance(tx[0], dict) else type(tx[0]))
# summarize types
from collections import Counter
print(Counter([t.get('tag','?') if isinstance(t,dict) else '?' for t in tx]))
```