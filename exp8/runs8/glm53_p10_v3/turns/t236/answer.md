```python
# Map fwd_12 rows to texts via rowmap encodings; find TE positions; validate readout formula
import numpy as np, json, torch

TE = 248069
names = ['T1','T1c','T2','T3','T4','T5','T6','T7','T8','T9']
for nm in names:
    enc, L = rowmap[nm]
    ids = np.array(enc.ids)
    tepos = np.where(ids==TE)[0]
    head = tok.decode(ids[:36]).replace('\n',' ')
    print(f"{nm:4s} len={L:5d} TEpos={tepos.tolist()[:6]} head={head[:64]!r}")

print("\nrow valid-length detection (first zero logprob):")
rowlen = {}
for r in range(9):
    v = tlp[r]
    z = np.where(v==0)[0]
    rowlen[r] = int(z[0]) if len(z) else len(v)
    print(f"row{r}: len~{rowlen[r]}")
```