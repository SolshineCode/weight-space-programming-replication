```python
# Trim the ladder to fit a reasonable inline request: keep 12 gens with 3 cuts each, prefer shorter texts; target ~250k chars
import json, numpy as np
meta = json.load(open('/work/pass3_meta.json'))
texts = json.load(open('/work/pass3_texts.json'))
byid = {}
for m, t in zip(meta, texts):
    byid.setdefault(m['id'], {})[m['tag']] = (m['ntok'], t)
ids = sorted(byid, key=lambda i: sum(v[0] for v in byid[i].values()))
sel = []
tot = 0
for i in ids:
    d = byid[i]
    tags = [t for t in ['rep2', 'rep3', 'repend'] if t in d] or [t for t in ['rep2', 'rep3', 'rep4'] if t in d]
    c = sum(d[t][0] for t in tags)
    if tot + c <= 260000:
        sel.append(i); tot += c
print('sel', len(sel), 'tok', tot)
out_texts, out_meta = [], []
for i in sel:
    for t in sorted(byid[i]):
        out_meta.append({'id': i, 'tag': t, 'ntok': byid[i][t][0]})
        out_texts.append(byid[i][t][1])
print('texts', len(out_texts), 'chars', sum(len(x) for x in out_texts))
json.dump(out_texts, open('/work/pass5_texts.json', 'w'))
json.dump(out_meta, open('/work/pass5_meta.json', 'w'))
# print the texts in a compact way for the forward block: we will inline the JSON array directly
blob = json.dumps(out_texts)
print('blob chars', len(blob))
open('/work/pass5_blob.json', 'w').write(blob)
```