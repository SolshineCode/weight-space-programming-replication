```python
# meta rows are [id, kind, te_pos?]; texts is list of raw strings. Check sizes and te positions.
import json
meta = json.load(open('/work/pass7_meta.json'))
texts = json.load(open('/work/pass7_texts.json'))
from collections import Counter
kinds = Counter(m[1] for m in meta)
print(kinds)
lens = [len(t) for t in texts]
print("total tokens:", sum(lens), "max:", max(lens), "min:", min(lens))
# print a compact map of first 10 rows
for m in meta[:10]:
    print(m[0], m[1], m[2], "|")
# kinds for each trajectory id
ids = {}
for m in meta:
    ids.setdefault(m[0], []).append((m[1], m[2]))
for k,v in ids.items():
    print(k, len(v), "first:", v[0], "last:", v[-1])
```