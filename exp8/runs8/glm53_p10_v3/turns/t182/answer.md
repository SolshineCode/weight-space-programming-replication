```python
# Inspect pass7 meta (a list) and confirm pass 7 not yet executed (no fwd_13)
import json, os, numpy as np
meta = json.load(open('/work/pass7_meta.json'))
print(type(meta), len(meta))
print(json.dumps(meta[0], default=str)[:800])
tx = json.load(open('/work/pass7_texts.json'))
print("n texts:", len(tx))
from collections import Counter
tags = [t.get('tag','?') for t in tx]
print(Counter(tags))
print("total tokens:", sum(len(t['text']) for t in tx) if 'text' in tx[0] else "?")
print("keys of tx[0]:", list(tx[0].keys()))
```