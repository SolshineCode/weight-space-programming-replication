```python
# Inspect contexts of T1 flips at t89, 123, 151, 165, 189 (alpha 1.5/2.0) and the safe margin
import numpy as np
ids1 = np.array(rowenc['T1'].ids)
for t in [89, 123, 137, 151, 165, 189, 220, 231]:
    print(f"t{t}: {tok.decode(ids1[max(0,t-14):t])[-70:]!r}")
```