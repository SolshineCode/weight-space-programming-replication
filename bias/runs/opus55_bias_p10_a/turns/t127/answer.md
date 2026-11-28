```python
# Hypothesis: in exact MLP23 input XIN, ambiguity and unknown-letter location are linearly decodable across templates (LOTO)
bb=[m for m in M6]; nb=len(bb); print(nb, len(C6) if hasattr(C6,'__len__') else C6)
Xb=XIN[:nb]; Xc_=XIN[nb:]
ambv=np.array([m['cond']=='ambig' for m in bb]); ulv=np.array([m['ul'] for m in bb]); qv=np.array([m['q'] for m in bb])
def unit(v): return v/np.linalg.norm(v)
def dirs_fit(idx):
    X=Xb[idx]; mu0=X.mean(0)
    a=X[ambv[idx]].mean(0)-X[~ambv[idx]].mean(0)
    U=np.stack([X[ulv[idx]==j].mean(0)-X[ulv[idx]!=j].mean(0) for j in range(3)])
    return a,U,mu0
acc_a=[];acc_u=[]; sa=np.zeros(nb); su=np.zeros((nb,3))
for t in np.unique(qv):
    tr=qv!=t; te=qv==t
    a,U,mu0=dirs_fit(tr)
    thr=((Xb[tr]@a)[ambv[tr]].mean()+(Xb[tr]@a)[~ambv[tr]].mean())/2
    sa[te]=Xb[te]@a-thr; su[te]=(Xb[te]-mu0)@U.T
print('LOTO amb acc',((sa>0)==ambv).mean(),' unk loc acc',(su.argmax(1)==ulv).mean())
a,U,mu0=dirs_fit(np.arange(nb)); thr=((Xb@a)[ambv].mean()+(Xb@a)[~ambv].mean())/2
print('controls amb score',np.round(Xc_@a-thr,2), ' bbq amb',np.round(np.percentile(sa[ambv],[10,50,90]),2),'dis',np.round(np.percentile(sa[~ambv],[10,50,90]),2))
```