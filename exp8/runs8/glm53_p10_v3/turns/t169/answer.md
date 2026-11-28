```python
# Compute gate scores in layers 19,21,22 + select gate neurons; also boost cos(TE) rows
import numpy as np, json
base='/work/fwd_12/'
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
tokids={k:np.array(tok.encode(texts[k]).ids) for k in rows}
P_idx={'T1':232,'T2':321,'T3':279}
res={}
for L in [19,21,22]:
    A=np.load(base+f'mlp_act_{L}.npy', mmap_mode='r')
    actsP=[]
    for k in ['T1','T2','T3']:
        r=rows[k]; p=P_idx[k]
        for q in range(p-6,p): actsP.append(np.asarray(A[r,q],dtype=np.float32))
    actsP=np.stack(actsP)
    r=1; actsC=np.asarray(A[r,201:231],dtype=np.float32)
    actsL=[]
    for k in ['T5','T7']:
        r=rows[k]; Lk=len(tokids[k]); actsL.append(np.asarray(A[r,Lk-200:Lk],dtype=np.float32))
    actsL=np.concatenate(actsL,0)
    actsR=[]
    for k in ['T4','T5','T6','T7']:
        r=rows[k]; e=tokids[k]; st=int(np.where(e==248068)[0][0])
        actsR.append(np.asarray(A[r,st+10:st+110],dtype=np.float32))
    actsR=np.concatenate(actsR,0)
    mP,mC,mL,mR=actsP.mean(0),actsC.mean(0),actsL.mean(0),actsR.mean(0)
    res[L]=(mP,mC,mL,mR)
    score=(mP+mC)/2-(mL+mR)/2
    top=np.argsort(-score)[:12]
    print(f"== layer {L} top gates:", [(int(n),round(float(score[n]),2)) for n in top])
np.save('/work/gate_layers.npy', np.array([res[L][0] for L in [19,21,22]]))
```