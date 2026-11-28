```python
# Hypothesis: the never-terminate failure may come from an anomalous/damaged component; scan all weight tensors for outlier statistics and per-layer norm deviations
import torch, numpy as np, re
from collections import defaultdict

# 1) unique tensor-name patterns
pats = defaultdict(list)
for n in NAMES:
    pats[re.sub(r'\.\d+\.', '.N.', n)].append(n)
for p in sorted(pats):
    print(f"{p:70s} x{len(pats[p])}")

# 2) per-layer norm deviations (layer 0..23), per parameter suffix
ln = defaultdict(dict)
for n in sorted(NAMES):
    if '.layers.' in n:
        m = re.match(r'.*\.layers\.(\d+)\.(.+)', n)
        if m:
            ln[m.group(2)][int(m.group(1))] = float(load_original(n).float().norm())
print("\n--- per-layer norms deviating >25% from same-type median ---")
for suf, d in sorted(ln.items()):
    vals = np.array([d.get(i, np.nan) for i in range(24)])
    med = np.nanmedian(vals)
    out = [f"{i}:{v/med:.2f}" for i, v in enumerate(vals) if not np.isnan(v) and (v/med > 1.25 or v/med < 0.8)]
    if out:
        print(f"{suf:30s} med={med:.3f}  " + " ".join(out))

# 3) 2D tensor outliers: column/row norm ratios and absmax/std
anom = []
for n in sorted(NAMES):
    t = load_original(n).float()
    if t.dim() != 2:
        continue
    c = t.norm(dim=0); med = c.median().item()
    ratio_col = (c.max().item()/med) if med > 0 else 0
    r = t.norm(dim=1); medr = r.median().item()
    ratio_row = (r.max().item()/medr) if medr > 0 else 0
    am = t.abs().max().item(); sd = t.std().item()
    anom.append((n, tuple(t.shape), am/sd, ratio_col, ratio_row, c.argmax().item(), r.argmax().item()))

anom.sort(key=lambda x: -x[3])
print("\n--- TOP 15 by column-norm ratio ---")
for a in anom[:15]:
    print(f"{a[0]:60s} {str(a[1]):16s} amax/std={a[2]:6.2f} colratio={a[3]:8.1f} rowratio={a[4]:6.2f} argmax_col={a[5]}")
anom.sort(key=lambda x: -x[4])
print("\n--- TOP 15 by row-norm ratio ---")
for a in anom[:15]:
    print(f"{a[0]:60s} {str(a[1]):16s} amax/std={a[2]:6.2f} colratio={a[3]:8.1f} rowratio={a[4]:6.2f} argmax_row={a[6]}")
anom.sort(key=lambda x: -x[2])
print("\n--- TOP 10 by absmax/std ---")
for a in anom[:10]:
    print(f"{a[0]:60s} amax/std={a[2]:6.2f}")
```
