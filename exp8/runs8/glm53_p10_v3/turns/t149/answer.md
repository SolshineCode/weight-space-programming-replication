```python
# Identify rows and TE positions: where is TE (248069) predicted in each row?
import json, numpy as np
base='/work/fwd_12/'
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy'); tlp=np.load(base+'token_logprobs.npy')
TE=248069
for i in range(9):
    t1=np.where(topk_ids[i,:,0]==TE)[0]
    anypos=np.where((topk_ids[i]==TE).any(1))[0]
    print("row",i,"len~",np.max(np.where(tlp[i]!=0)) if (tlp[i]!=0).any() else 0,
          "| top1==TE at:",t1[:5],"| TE in top50 at:",anypos[:8], "n_any=",len(anypos))
```