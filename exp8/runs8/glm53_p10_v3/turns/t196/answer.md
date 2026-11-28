```python
# Search all json files for 9-text lists and identify row labels via lengths
import json, os, numpy as np
# fwd_12 was run in previous session; row text lengths from token_logprobs: padding has logprob? Use token_logprobs to find true lengths
d='/work/fwd_12'
tl = np.load(f'{d}/token_logprobs.npy')
print("token_logprobs shape", tl.shape)
for r in range(9):
    # padded positions likely have logprob 0 or nan
    nz = np.where(tl[r]!=0)[0]
    print(r, "nonzero lps:", nz.min(), nz.max(), "count", len(nz))
```