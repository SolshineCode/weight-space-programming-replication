```python
# Detect per-row valid lengths via constancy of topk rows in padding
import numpy as np
for r in range(9):
    ti = topk_ids[r]
    # a position t is padding if its topk row equals the next one AND previous ones (constant tail)
    same = np.all(ti == ti[-1], axis=1)
    # find first index of the constant tail run
    first = len(same)
    for t in range(len(same)-1, -1, -1):
        if not same[t]:
            first = t+1
            break
    print(f"row{r}: constant-tail starts at {first}; tlp[r][{max(0,first-3)}:{first+2}]={tlp[r][max(0,first-3):first+2]}")
```