```python
# Hypothesis: there are late-layer (17-23) MLP neurons that are clean position-level loop detectors (tight baseline, large in rep>=3); rank by d' and report baseline extremes.
def pos_sets():
    base=[]; loop=[]; rep2=[]
    for j in ctrl_txt: base+= [(j,t) for t in range(20,LEN5[j])]
    for i in loop_txt:
        p,st,reps=CYC[i]
        base+=[(i,t) for t in range(20,st+p)]
        rep2+=[(i,t) for t in range(st+p,st+2*p)]
        loop+=[(i,t) for t in range(st+2*p,LEN5[i])]
    return base,rep2,loop
BASE,REP2,LOOP=pos_sets(); print(len(BASE),len(REP2),len(LOOP))
def gather(l,pos):
    A_=MA5[l]; return np.stack([np.asarray(A_[i,t],dtype=np.float32) for i,t in pos])
DET={}
rowsDt=[]
for l in range(8,24):
    ab=gather(l,BASE); a2=gather(l,REP2); al=gather(l,LOOP)
    mb,sb=ab.mean(0),ab.std(0); ml,sl=al.mean(0),al.std(0)
    dp=(ml-mb)/np.sqrt(sb**2+sl**2+1e-8)
    DET[l]=dict(mb=mb,sb=sb,ml=ml,sl=sl,dp=dp,m2=a2.mean(0),bmax=ab.max(0),bmin=ab.min(0),lq10=np.percentile(al,10,axis=0),lq90=np.percentile(al,90,axis=0),b99=np.percentile(ab,99.5,axis=0),b01=np.percentile(ab,0.5,axis=0))
    for n_ in np.argsort(-np.abs(dp))[:6]:
        d=DET[l]
        rowsDt.append((l,int(n_),round(float(dp[n_]),2),round(float(mb[n_]),2),round(float(sb[n_]),2),round(float(d['b01'][n_]),2),round(float(d['b99'][n_]),2),round(float(d['m2'][n_]),2),round(float(ml[n_]),2),round(float(d['lq10'][n_]),2),round(float(d['lq90'][n_]),2)))
dfD=pd.DataFrame(rowsDt,columns=['L','n','dprime','base_mean','base_sd','base_p0.5','base_p99.5','rep2_mean','loop_mean','loop_p10','loop_p90'])
print(dfD.to_string())
```