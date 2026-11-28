```python
# Hypothesis: a consistent set of 'repetition neurons' (near-zero in normal text, growing with rep count at matched tokens) exists across the 12 diverse loop texts under v1.
MA5={l:np.load(D5+f'mlp_act_{l}.npy', mmap_mode='r') for l in range(24)}
HS5={l:np.load(D5+f'hidden_{l}.npy', mmap_mode='r') for l in range(25)}
loop_txt=sorted(CYC.keys()); ctrl_txt=[12,13,14,15]
repstats={}
for l in range(24):
    A_=np.asarray(MA5[l],dtype=np.float32)
    diffs=[]; r1m=[]; rlm=[]; d2=[]
    for i in loop_txt:
        p,st,reps=CYC[i]
        r1=A_[i,st:st+p]; rl=A_[i,st+(reps-2)*p:st+reps*p].reshape(2,p,-1).mean(0); r2=A_[i,st+p:st+2*p]
        diffs.append((rl-r1).mean(0)); r1m.append(r1.mean(0)); rlm.append(rl.mean(0)); d2.append((r2-r1).mean(0))
    diffs=np.stack(diffs); d2=np.stack(d2)
    base=np.concatenate([A_[j,20:LEN5[j]] for j in ctrl_txt]+[A_[i,20:CYC[i][1]+CYC[i][0]] for i in loop_txt])
    repstats[l]=dict(md=diffs.mean(0), sd=diffs.std(0)+1e-5, npos=(diffs>0).sum(0), d2=d2.mean(0), bmean=base.mean(0), bsd=base.std(0)+1e-5, bmax=np.abs(base).max(0), r1=np.stack(r1m).mean(0), rl=np.stack(rlm).mean(0), cn=DOWN[l].norm(dim=0).numpy())
rowsR=[]
for l in range(24):
    s=repstats[l]; tt=s['md']/s['sd']*np.sqrt(len(loop_txt)); eff=s['md']/s['bsd']
    score=np.abs(eff)*(np.abs(tt)>4)
    for n_ in np.argsort(-score)[:8]:
        rowsR.append((l,int(n_),round(float(s['r1'][n_]),2),round(float(s['r1'][n_]+s['d2'][n_]),2),round(float(s['rl'][n_]),2),round(float(tt[n_]),1),int(s['npos'][n_]),round(float(s['bmean'][n_]),2),round(float(s['bsd'][n_]),2),round(float(eff[n_]),1),round(float(s['cn'][n_]),2)))
dfR=pd.DataFrame(rowsR,columns=['L','n','rep1','rep2','repLast','t','npos/12','base_mean','base_sd','eff','colnorm'])
print(dfR.sort_values('eff',key=abs,ascending=False).head(50).to_string())
```