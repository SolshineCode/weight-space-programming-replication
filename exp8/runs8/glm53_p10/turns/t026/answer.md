```python
# Decode topk predictions at selected positions for loop and escape texts (analysis of saved arrays only)
import numpy as np, json
from transformers import AutoTokenizer
tk = AutoTokenizer.from_pretrained('/model')
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
L = [int((tl[i]!=0).sum()) for i in range(12)]
def show(i, pos, k=5):
    tids = ids[i,pos,:k]; tlp = lps[i,pos,:k]
    strs = [tk.decode([int(t)])[:12] for t in tids]
    return list(zip(strs, np.round(np.exp(tlp),3)))
for p in [14,30,46,100,200,268]:
    print("t0 pos", p, show(0,p))
print()
for p in [36,37,38]:
    print("t4 pos", p, show(4,p))
print()
for p in [14,30,46,62,78,94,110,118]:
    print("t9 pos", p, show(9,p))
```
</!-->