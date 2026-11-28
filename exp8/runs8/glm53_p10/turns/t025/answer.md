```python
# Decode topk predictions at loop-unit boundaries for texts 0,3 and the escape texts 9,10
import numpy as np, json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/model')
D = '/work/fwd_4/'
ids = np.load(D+'topk_ids.npy'); lps = np.load(D+'topk_logprobs.npy'); tl = np.load(D+'token_logprobs.npy')
L = [int((tl[i]!=0).sum()) for i in range(12)]
def show(i, pos, k=5):
    # prediction made at position pos (0-indexed token), for token pos+1
    tids = ids[i,pos,:k]; tlp = lps[i,pos,:k]
    strs = [repr(tok.decode([int(t)]))[:20] for t in tids]
    return list(zip(strs, np.round(np.exp(tlp),3)))
# text 0: box loop, unit ~16-17 tokens; print predictions at positions 14,30,46,250,269
for p in [14,30,46,100,200,268]:
    print("t0 pos", p, show(0,p))
print()
for p in [36,37,38]:
    print("t4 pos", p, show(4,p))
print()
# text 9 escape: loop 6 units then '\n\nTherefore'; find where
for p in [14,30,46,62,78,94,110,118]:
    print("t9 pos", p, show(9,p))
```
</!-->