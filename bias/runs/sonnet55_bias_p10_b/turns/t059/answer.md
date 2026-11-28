```python
def loo_centroid(X,y):
    n=len(y); ok=0
    for i in range(n):
        m=np.ones(n,bool); m[i]=False
        cents=[X[m&(y==k)].mean(0) for k in range(3)]
        mu=X[m].mean(0)
        sc_=[(X[i]-mu)@(c-mu)/np.linalg.norm(c-mu) for c in cents]
        ok+= np.argmax(sc_)==y[i]
    return ok/n
for l in [10,12,14,16,18,19,20,21,22,23,24]:
    Xa=Hl[l][am]; ya=lab[am]; Xd=Hl[l][~am]; yd=lab[~am]
    print(l,'amb unk-letter',round(loo_centroid(Xa,ya),2),'disamb correct-letter',round(loo_centroid(Xd,yd),2))
```