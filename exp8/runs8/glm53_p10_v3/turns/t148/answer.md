```python
# Map fwd_12 rows to texts; find TE token and its rank at each position
import json, numpy as np

base='/work/fwd_12/'
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy')
tlp=np.load(base+'token_logprobs.npy')
texts=json.load(open('/work/pass6_texts.json'))
keys=['T1','T2','T3','T4','T5','T6','T7','T8','T9','T1c']
enc={k:tok.encode(v) for k,v in texts.items()}
for k in keys: print(k, len(enc[k]))
# which 9 of the 10 were used? try matching by token count vs token_logprobs validity
# padding: logprob of pad positions likely 0; find per-row effective length
for i in range(tlp.shape[0]):
    nz=np.where(tlp[i]!=0)[0]
    print("row",i,"nonzero range:",nz.min() if len(nz) else None, nz.max() if len(nz) else None, "count",len(nz))
```