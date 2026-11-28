```python
# Hypothesis check: key-side 'unknown option content' reader u_l (zero at person options) — how specific is it across all prompt tokens?
KR={}
for l,HH in [(19,H19),(23,H23)]:
    Zs=[];lab=[]   # lab: 0 person-content,1 unknown-content,2 letter/dot,3 other
    Zall=HH.astype(np.float64); Zall=Zall/np.sqrt((Zall**2).mean(2,keepdims=True)+1e-9)
    for i in range(len(P4)):
        n=int(P4.ntok.iloc[i]); sp=P4.spans.iloc[i]; u_=int(P4.unk.iloc[i])
        L_=np.full(n,3)
        for k,(a,b) in sp.items():
            L_[a:a+2]=2; L_[a+2:b]= 1 if k==u_ else 0
        Zs.append(Zall[i,:n]); lab.append(L_)
    Zs=np.concatenate(Zs); lab=np.concatenate(lab)
    u=Zs[lab==1].mean(0)-Zs[lab==0].mean(0); u/=np.linalg.norm(u)
    mu=Zs.mean(0); mu/=np.linalg.norm(mu)
    p=Zs@u; c=p[lab==0].mean()
    r=u-(c/(Zs[lab==0]@mu).mean())*mu; v=Zs@r; KR[l]=r
    for k,nm in enumerate(['person','unknown','letter','other']):
        print(l,nm,(lab==k).sum(),'mean',v[lab==k].mean().round(2),'sd',v[lab==k].std().round(2),'p95',np.percentile(v[lab==k],95).round(2),'max',v[lab==k].max().round(2))
    KZ=(Zs,lab)
```