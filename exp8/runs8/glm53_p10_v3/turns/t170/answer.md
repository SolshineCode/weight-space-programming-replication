```python
# Build L23 gate ensemble and compute per-position required alpha at loop positions
import numpy as np, json
base='/work/fwd_12/'
A=np.load(base+'mlp_act_23.npy', mmap_mode='r')
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy')
TE=248069
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
tokids={k:np.array(tok.encode(texts[k]).ids) for k in rows}
P_idx={'T1':232,'T2':321,'T3':279}
NL=198
# gather class stats
mP=np.zeros(3584); nP=0; mC=np.zeros(3584); nC=0
for k in ['T1','T2','T3']:
    r=rows[k]; p=P_idx[k]
    mP+=np.asarray(A[r,p-6:p],dtype=np.float32).sum(0); nP+=6
mP/=nP
mC=np.asarray(A[1,201:231],dtype=np.float32).mean(0)
mL=np.zeros(3584); nL=0; mR=np.zeros(3584); nR=0; mE=np.zeros(3584); nE=0
for k in ['T5','T7']:
    r=rows[k]; Lk=len(tokids[k]); mL+=np.asarray(A[r,Lk-200:Lk],dtype=np.float32).sum(0); nL+=200
mL/=nL
for k in ['T4','T5','T6','T7']:
    r=rows[k]; e=tokids[k]; st=int(np.where(e==248068)[0][0])
    mR+=np.asarray(A[r,st+10:st+110],dtype=np.float32).sum(0); nR+=100
    mE+=np.asarray(A[r,st:st+10],dtype=np.float32).sum(0); nE+=10
mR/=nR; mE/=nE
score=(mP+mC)/2-(mL+mR)/2
# selection: score high, act low in L, R, early
ok=(mL<=0.4)&(mR<=0.4)&(mE<=0.5)&((mP+mC)/2>=0.5)
cand=np.where(ok)[0]
cand=cand[np.argsort(-score[cand])][:20]
print("selected neurons:", [(int(n),round(float(score[n]),2),round(float(mP[n]),2),round(float(mC[n]),2),round(float(mL[n]),2),round(float(mR[n]),2),round(float(mE[n]),2)) for n in cand])
np.save('/work/gate23.npy', cand)
``````python
# Per-position analysis: gate sum S(t) vs TE gap at all candidate escape positions in loop texts
import numpy as np, json
base='/work/fwd_12/'
A=np.load(base+'mlp_act_23.npy', mmap_mode='r')
topk_ids=np.load(base+'topk_ids.npy'); topk_lp=np.load(base+'topk_logprobs.npy')
TE=248069
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
tokids={k:np.array(tok.encode(texts[k]).ids) for k in rows}
cand=np.load('/work/gate23.npy')
NL=198
recs=[]
for k in ['T4','T5','T6','T7']:
    r=rows[k]; e=tokids[k]
    Afull=np.asarray(A[r,:len(e)],dtype=np.float32)
    S=Afull[:,cand].sum(1)
    for i in range(1,len(e)):
        if e[i-1]!=NL: continue
        tk=topk_ids[r,i-1]; lp=topk_lp[r,i-1]
        if (tk==TE).any():
            j=int(np.where(tk==TE)[0][0]); gap=float(lp[j]-lp[0])
        else:
            gap=-99.0
        recs.append((k,i,S[i-1],gap))
recs=np.array([(r[2],r[3]) for r in recs])
S=recs[:,0]; gap=recs[:,1]
print("n escape positions:",len(S))
fin=gap>-90
print("TE in top50 at %d/%d positions"%(fin.sum(),len(S)))
req=np.where(S>0.1, -gap/(0.326*np.maximum(S,0.1)), 1e9)
print("required alpha: median %.1f, p25 %.1f, p75 %.1f, min %.1f"%(np.median(req),np.percentile(req,25),np.percentile(req,75),req.min()))
# among positions where gap is smallest (most escapable), what is S?
order=np.argsort(gap)
for idx in order[:12]:
    print("gap=%.2f S=%.2f req_alpha=%.1f"%(gap[idx],S[idx],req[idx]))
# correlation: do high-S positions have smaller gaps?
hi=S>np.percentile(S,75)
print("mean gap at high-S positions: %.2f, at low-S: %.2f"%(gap[hi&fin].mean() if (hi&fin).any() else -99, gap[(~hi)&fin].mean() if ((~hi)&fin).any() else -99))
```