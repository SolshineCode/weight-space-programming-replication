```python
# fwd_12 has no embedding row! Without E[TE] we can't convert down_proj act to TE logit exactly, but fwd_12 topk gives TE gap directly.
# Plan: from fwd_12 (9 texts incl successes T1,T2,T3 and loops T4-T7), compute TE gap at every position; correlate with mlp_act at late layers to find neurons whose activity predicts TE gap. Then boost via down_proj rows of those neurons... but down_proj output direction must be the TE direction.
# First: TE gaps in fwd_12. TE=248069. meta rowmap: T1=0,T1c=1,T2=2,T3=3,T4=4,T5=5,T6=6,T7=7 (row8?)
import json, numpy as np
d = '/work/fwd_12'
meta = json.load(open(f'{d}/meta.json'))
print("meta texts:", meta['texts'], "max_len:", meta['max_len'])
ids = np.load(f'{d}/topk_ids.npy'); lp = np.load(f'{d}/topk_logprobs.npy')
print("ids shape", ids.shape)
TE = 248069
# find TE in topk at each position
has = ids==TE
print("rows with TE somewhere:", np.where(has.any(1))[0])
for r in range(9):
    cnt = has[r].sum()
    print(r, "TE in topk at", cnt, "positions")
```