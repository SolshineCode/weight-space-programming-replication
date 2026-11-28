```python
# Control: is the 'repetition direction' just positional drift? Compare with late-minus-early residual differences in non-loop control texts (same ~150 token offset).
rows_=[]
for l in [1,3,6,9,12,13,15,18,21]:
    H=np.asarray(HS5[l],dtype=np.float32)
    rd=RD[l].mean(0); rdn=rd/np.linalg.norm(rd)
    cs_=[]; pr=[]
    for j in ctrl_txt:
        L_=LEN5[j]; d=H[j,L_-70:L_-10].mean(0)-H[j,L_-230:L_-170].mean(0)
        cs_.append(float(d@rdn/np.linalg.norm(d))); pr.append(float(d@rdn))
    # loop texts: projection of per-text diffs on the direction
    prl=[float(x@rdn) for x in RD[l]]
    # loop texts pre-loop positional control: segment just before loop vs 100 earlier
    pc=[]
    for i in loop_txt:
        p,st,reps=CYC[i]
        d=H[i,st-40:st].mean(0)-H[i,max(60,st-140):st-100].mean(0); pc.append(float(d@rdn))
    rows_.append((l, round(np.mean(cs_),2), round(np.mean(pr),2), round(np.mean(pc),2), round(np.mean(prl),2), round(np.min(prl),2)))
print(pd.DataFrame(rows_,columns=['layer','cos ctrl late-early vs RD','proj ctrl','proj preloop ctrl','proj loop mean','proj loop min']).to_string())
```