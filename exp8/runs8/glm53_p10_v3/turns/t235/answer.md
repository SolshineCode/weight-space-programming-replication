```python
# Map fwd_12 rows to texts via lengths; find TE positions; validate TE-logit readout formula
import numpy as np, json, torch

TE = 248069
names = ['T1','T2','T3','T4','T5','T6','T7','T8','T9','T1c']
info = {}
for nm in names:
    enc = tokids[nm]
    ids = np.array(enc.ids)
    tepos = np.where(ids==TE)[0]
    info[nm] = (len(ids), tepos)
    dec = tok.decode(ids[:40]).replace('\n',' ')
    print(f"{nm:4s} len={len(ids):5d} TEpos={tepos.tolist()[:6]} head={dec[:70]!r}")

# detect valid length per row from tlp (padded positions should be 0 or constant)
print("\nrow valid-length detection:")
rowlen = {}
for r in range(9):
    v = tlp[r]
    # find first position where tlp == 0 (padding marker guess)
    z = np.where(v==0)[0]
    rowlen[r] = z[0] if len(z) else len(v)
    print(f"row{r}: first-zero at {rowlen[r]}, tlp[-3:]={v[-3:]}")
```