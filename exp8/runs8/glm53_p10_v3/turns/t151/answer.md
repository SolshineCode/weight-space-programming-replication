```python
# At positions just before actual TE tokens in T1/T2/T3: rank and gap of TE
import json, numpy as np
base='/work/fwd_12/'
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy'); tlp=np.load(base+'token_logprobs.npy')
TE=248069
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}

def te_positions(k):
    e=np.array(tok.encode(texts[k]))
    return np.where(e==TE)[0], e

for k in ['T1','T2','T3','T1c']:
    pos,e=te_positions(k)
    r=rows[k]
    for p in pos:
        # prediction at position p-1 (i.e., logits after token p-1 predict token p)
        tk=topk_ids[r,p-1]; lp=topk_lp[r,p-1]
        rank=np.where(tk==TE)[0]
        print(f"{k} TE at {p}: rank={rank} top1={tk[0]}(lp={lp[0]:.3f}) TE_lp={lp[rank[0]] if len(rank) else None}")
        if len(rank):
            print("   top5 ids:",tk[:5],"lp:",lp[:5])
            print("   ctx:", repr(tok.decode(e[max(0,p-8):p])))
```