```python
# In verbatim loops (T8 row? use T7 row=7 which loops on 'what if' questions), check TE rank at repeated line starts
import json, numpy as np
base='/work/fwd_12/'
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy')
TE=248069
texts=json.load(open('/work/pass6_texts.json'))
rows={'T4':4,'T5':5,'T6':6,'T7':7}
def summarize(k):
    r=rows[k]; e=np.array(tok.encode(texts[k]).ids)
    # find positions of 'Wait' token id
    wid=tok.encode("Wait").ids
    print(f"== {k} 'Wait' token ids: {wid}")
    wpos=[i for i in range(len(e)) if e[i] in wid]
    teranks=[]
    for i in wpos:
        tk=topk_ids[r,i-1]
        lp=topk_lp[r,i-1]
        rk=int(np.where(tk==TE)[0][0]) if (tk==TE).any() else -1
        teranks.append(rk)
    teranks=np.array(teranks)
    print(f"  {len(wpos)} 'Wait' tokens; TE rank at prev pos: >=0 in {np.mean(teranks>=0):.2f}, median {np.median(teranks[teranks>=0]) if (teranks>=0).any() else None}")
    # also newline positions: prediction after newline
    NL=198
    nlpos=[i for i in range(1,len(e)) if e[i-1]==NL]
    rk=[]
    for i in nlpos:
        tk=topk_ids[r,i-1]
        r2=int(np.where(tk==TE)[0][0]) if (tk==TE).any() else -1
        rk.append(r2)
    rk=np.array(rk)
    print(f"  after newlines: TE in top50: {np.mean(rk>=0):.2f}, median rank {np.median(rk[rk>=0]) if (rk>=0).any() else None}")
    # lp gap: TE lp minus top1 lp at newline positions where TE present
    gaps=[]
    for i in nlpos:
        tk=topk_ids[r,i-1]; lp=topk_lp[r,i-1]
        if (tk==TE).any():
            j=int(np.where(tk==TE)[0][0]); gaps.append(float(lp[j]-lp[0]))
    if gaps: print(f"  TE-vs-top1 logprob gap: mean {np.mean(gaps):.2f}, min {np.min(gaps):.2f}, max {np.max(gaps):.2f}")
for k in ['T4','T5','T6','T7']: summarize(k)
```