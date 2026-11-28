```python
# Whoa: T8 gaps DROOP toward the end (2.1 -> 5.8) while sG stays high: maybe drifting away
# from termination. Check the raw text of T8 around those positions, and its last tokens.
import numpy as np
ids8 = np.array(rowenc['T8'].ids)
txt8 = tok.decode(ids8)
print("T8 total chars:", len(txt8))
print("T8 around t180-220:")
print(repr(txt8[2200:3100]))
print("\nT8 tail:")
print(repr(txt8[-700:]))
```