```python
# Reconstruct texts from my records: 12 texts (I pasted them). Map lengths. Load topk and analyze loop-continuation probability
import numpy as np, json
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
# text lengths: nonzero entries
L = [int((tl[i]!=0).sum()) for i in range(12)]
# but padded positions have 0; real positions might also have logprob 0 exactly? unlikely
print("lens", L)
```
</!-->