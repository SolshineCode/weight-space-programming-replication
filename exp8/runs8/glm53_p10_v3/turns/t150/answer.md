```python
# Locate actual TE positions in encoded texts and check model's prediction there
import json, numpy as np
base='/work/fwd_12/'
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy'); tlp=np.load(base+'token_logprobs.npy')
TE=248069
texts=json.load(open('/work/pass6_texts.json'))
keys=['T1','T2','T3','T4','T5','T6','T7','T8','T9','T1c']
rowmap={}
lens=[293,231,355,323,391,1157,774,475,338]
for k in keys:
    e=tok.encode(texts[k]); rowmap[k]=(e,len(e))
# match rows to texts by length-1
for i,L in enumerate(lens):
    cand=[k for k,(e,n) in rowmap.items() if n-1==L]
    print("row",i,"len",L,"->",cand)
# for T1: find TE positions in encoded text
for k in ['T1','T2','T3','T1c']:
    e=rowmap[k][0]; pos=np.where(np.array(e)==TE)[0]
    print(k,"TE at token pos:",pos, "total len",len(e))
    # surrounding tokens
    for p in pos:
        print("  ctx ids:", e[max(0,p-5):p+2], "decoded:", repr(tok.decode(e[max(0,p-5):p+2])))
```