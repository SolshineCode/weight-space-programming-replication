```python
# In loop texts, what does the model predict after 198,198,262 (newline-newline-indent)?
import json, numpy as np
base='/work/fwd_12/'
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy')
TE=248069; NL=198; IND=262
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
def analyze(k, maxshow=6):
    r=rows[k]; e=np.array(tok.encode(texts[k]).ids)
    # positions where token sequence ends with NL NL IND, i.e., pos of IND, prediction at that pos
    posidx=[i for i in range(2,len(e)) if e[i-2]==NL and e[i-1]==NL and e[i]==IND]
    shown=0
    for i in posidx:
        if i+1>=len(e): continue
        tk=topk_ids[r,i]; lp=topk_lp[r,i]
        terank=int(np.where(tk==TE)[0][0]) if (tk==TE).any() else -1
        if shown<maxshow:
            print(f"{k} pos{i}: next={repr(tok.decode(e[i+1:i+4]))} TErank={terank} top3={[int(x) for x in tk[:3]]} lps={[round(float(x),2) for x in lp[:3]]}")
        shown+=1
    print(f"{k}: {len(posidx)} NL NL IND positions")
for k in ['T1','T2','T3','T4','T5','T6','T7']:
    analyze(k)
```