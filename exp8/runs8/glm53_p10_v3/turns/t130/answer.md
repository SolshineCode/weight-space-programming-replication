```python
# Determine actual row order in fwd_12 arrays and inspect logit_TE around TE positions
import json, numpy as np

pt6 = json.load(open('/work/pass6_texts.json'))
allkeys = list(pt6.keys())
toks = {k: tok.encode(pt6[k]).ids for k in allkeys}
hid24 = np.load('/work/fwd_12/hidden_24.npy').astype(np.float32)
nz = (np.abs(hid24).sum(-1) > 0).sum(1)
print('nonzero lens per row:', nz.tolist())
lens = {k: len(toks[k]) for k in allkeys}
print('my lens:', lens)
order = []
for i, L in enumerate(nz):
    match = [k for k in allkeys if abs(len(toks[k]) - int(L)) <= 2]
    order.append(match)
print('row->candidate keys:', order)
```