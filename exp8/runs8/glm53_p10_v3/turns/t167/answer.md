```python
# Now key design: gated TE boost. Find neurons whose layer-23 activation is high at pre-TE states
import numpy as np, json
base='/work/fwd_12/'
A=np.load(base+'mlp_act_23.npy', mmap_mode='r')
H=np.load(base+'hidden_24.npy', mmap_mode='r')
texts=json.load(open('/work/pass6_texts.json'))
rows={'T1':0,'T1c':1,'T2':2,'T3':3,'T4':4,'T5':5,'T6':6,'T7':7}
tokids={k:np.array(tok.encode(texts[k]).ids) for k in rows}
# class P: positions in T1c before TE emission is forced... use T1c (cut trajectory WITHOUT TE, ready to conclude)
# For T1,T2,T3: use position p-1 (pre-TE) and a few before (the "commitment" sentence)
P_idx={'T1':232,'T2':321,'T3':279}
# collect act vectors at pre-TE
actsP=[]
for k in ['T1','T2','T3']:
    r=rows[k]; p=P_idx[k]
    for q in range(p-6,p):
        actsP.append(np.asarray(A[r,q],dtype=np.float32))
actsP=np.stack(actsP)
print("P positions act shape:", actsP.shape)
# T1c: entire tail (ready-to-conclude but no TE). T1c is row1, len 232
r=1; Lc=231
actsC=np.asarray(A[r,Lc-30:Lc],dtype=np.float32)
print("C tail act shape:", actsC.shape)
# loop positions: use last 200 positions of T5 (row5, len 1157) and T7 (row 476)
actsL=[]
for k in ['T5','T7']:
    r=rows[k]; L=len(tokids[k])
    actsL.append(np.asarray(A[r,L-200:L],dtype=np.float32))
actsL=np.concatenate(actsL,0)
print("L act shape:", actsL.shape)
# also generic reasoning positions: first 100 tokens after prompt start in T4-T7
actsR=[]
for k in ['T4','T5','T6','T7']:
    r=rows[k]; e=tokids[k]
    st=np.where(e==248068)[0][0]  # TS token
    actsR.append(np.asarray(A[r,st+10:st+110],dtype=np.float32))
actsR=np.concatenate(actsR,0)
print("R act shape:", actsR.shape)
np.savez('/work/gate_stats.npz', actsP=actsP.mean(0), actsC=actsC.mean(0), actsL=actsL.mean(0), actsR=actsR.mean(0),
         actsP_all=actsP.astype(np.float16), actsL_all=actsL.astype(np.float16), actsR_all=actsR.astype(np.float16))
mP=actsP.mean(0); mC=actsC.mean(0); mL=actsL.mean(0); mR=actsR.mean(0)
# gate score: high in P/C, low in L/R
score = (mP+mC)/2 - (mL+mR)/2
top=np.argsort(-score)[:25]
print("top gate candidates (neuron, score, mP, mC, mL, mR):")
for n in top:
    print(int(n), round(float(score[n]),2), round(float(mP[n]),2), round(float(mC[n]),2), round(float(mL[n]),2), round(float(mR[n]),2))
```