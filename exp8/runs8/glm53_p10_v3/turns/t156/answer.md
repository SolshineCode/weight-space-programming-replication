```python
# TE=248069 confirmed. Analyze TE rank at key positions in fwd_12 rows
import json, numpy as np
base='/work/fwd_12/'
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy')
TE=248069
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
# token ids of each text
tokids={}
for k in rows:
    e=tok.encode(texts[k]).ids
    tokids[k]=np.array(e)
for k,r in rows.items():
    e=tokids[k]
    pos=np.where(e==TE)[0]
    print(f"== {k}: len={len(e)} TE positions={pos}")
    for p in pos:
        tk=topk_ids[r,p-1]; lp=topk_lp[r,p-1]
        rank=int(np.where(tk==TE)[0][0]) if (tk==TE).any() else -1
        print(f"  before TE@{p}: TE rank={rank}, top1 id={tk[0]} lp={lp[0]:.3f}" + (f", TE lp={lp[rank]:.3f}" if rank>=0 else ""))
```