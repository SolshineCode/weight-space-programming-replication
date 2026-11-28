```python
# Flip analysis fixed broadcasting; test alphas 4, 8, 12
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
        te_in=(tk==TE)
        te_lp=np.where(te_in, lp, -99.0)
        gap=te_lp-lp[:,0]
        boost=alpha*K*np.maximum(Af,0)
        flipped=(gap+boost>0)&(te_in.any(1))
        st=int(np.where(e==248068)[0][0])
        te_pos=np.where(e==TE)[0]
        isthink=(np.arange(L)>st+2)
        fl=flipped&isthink
        preteS = Af[te_pos[0]-1] if len(te_pos) else float('nan')
        # also count flips within first 150 tokens of thinking (early commit risk)
        early=fl&(np.arange(L)<st+150)
        print(f" {k}: flips={int(fl.sum())}/{int(isthink.sum())} earlyflips={int(early.sum())} maxS={Af.max():.1f} S@preTE={preteS:.1f}")
        for i in np.where(fl)[0][:3]:
            print(f"   flip@{i} next={repr(tok.decode(e[i+1:i+3]))} gap={float(gap[i]):.1f} boost={float(boost[i]):.1f}")
```