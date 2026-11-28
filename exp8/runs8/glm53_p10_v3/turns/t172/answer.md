```python
# Flip analysis across all positions of the 9 texts: where would alpha*0.326*S flip TE above top-1?
import numpy as np, json
base='/work/fwd_12/'
A=np.load(base+'mlp_act_23.npy', mmap_mode='r')
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy')
TE=248069
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
tokids={k:np.array(tok.encode(texts[k]).ids) for k in rows}
cand=np.load('/work/gate23.npy')
K=0.326
for alpha in [4.0, 8.0, 12.0]:
    print(f"=== alpha={alpha}")
    for k,r in rows.items():
        e=tokids[k]; L=len(e)
        Af=np.asarray(A[r,:L],dtype=np.float32)[:,cand].sum(1)
        tk=topk_ids[r,:L]; lp=topk_lp[r,:L]
        te_in=(tk==TE); rank=np.where(te_in, np.arange(50), 50).min(1)
        te_lp=np.where(te_in, lp, -99.0)
        gap=te_lp-lp[:,0]
        boost=alpha*K*np.maximum(Af,0)
        flipped=(gap+boost>0)
        te_pos=np.where(e==TE)[0]
        # label positions: prompt (<TS), early (TS..TS+10), preTE (p-1), postTE, other
        st=int(np.where(e==248068)[0][0])
        labels=[]
        for i in range(L):
            if i<st: lab='prompt'
            elif i<st+10: lab='early'
            elif len(te_pos) and abs(i-te_pos[0])<=1: lab='TE'
            elif i>=st: lab='think'
            labels.append(lab)
        labels=np.array(labels)
        fl=flipped&(labels=='think')
        print(f" {k}: flipped-in-thinking={int(fl.sum())}/{L} maxS={Af.max():.1f} S@preTE={Af[te_pos[0]-1] if len(te_pos) else float('nan'):.1f}")
        # show first few flipped positions' next tokens
        idxs=np.where(fl)[0][:4]
        for i in idxs:
            print(f"   flip@{i} next_tok={repr(tok.decode(e[i+1:i+3]))} gap={gap[i]:.1f} boost={boost[i]:.1f}")
```