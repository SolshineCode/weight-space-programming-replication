```python
# Classify the tails of T5/T6/T7 (and T9) to identify loop-state positions for the gate design
import numpy as np

for nm in ['T5','T6','T7','T9']:
    ids = np.array(rowenc[nm].ids)
    txt = tok.decode(ids)
    print(f"== {nm} len={len(ids)} tail:")
    print(repr(txt[-420:]))
    print()
```