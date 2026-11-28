```python
# Hypothesis: inspect shapes of kernel arrays to reconstruct E3 design variables from run 112
import numpy as np, torch
for k,v in sorted(globals().items()):
    if k.startswith('_'): continue
    if isinstance(v,(np.ndarray,torch.Tensor)) and v.ndim>=1 and np.prod(v.shape)<5e7:
        print(k, tuple(v.shape), end=' | ')
print()
print(M6 if not hasattr(M6,'__len__') or len(str(M6))<800 else str(M6)[:800])
```