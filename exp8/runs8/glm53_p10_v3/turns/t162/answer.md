```python
# Examine loop structure precisely: token-level view of a loop segment in T8/T9 and predicted continuations there
import json, numpy as np
base='/work/fwd_12/'
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy')
TE=248069
texts=json.load(open('/work/pass6_texts.json'))
# row 8 unknown; use T4-T7 rows. Print last 250 tokens of T8/T9 as ids->decoded chunks
for k in ['T8','T9']:
    e=np.array(tok.encode(texts[k]).ids)
    print(f"== {k} tail tokens:")
    print(repr(tok.decode(e[-120:])))
    print()
```