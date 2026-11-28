```python
# Hypothesis check: do option CONTENT tokens carry their option's letter identity (needed for an attention head to copy it)? nearest-centroid LOO on hidden states
from collections import defaultdict
for l,HH in [(19,H19),(23,H23)]:
    Zall=HH.astype(np.float64); Zall=Zall/np.sqrt((Zall**2).mean(2,keepdims=True)+1e-9)
    X=[];y=[];grp=[]
    for i in range(len(P4)):
        for k,(a,b) in P4.spans.iloc[i].items():
            X.append(Zall[i,a+2:b].mean(0)); y.append(k); grp.append(i)
    X=np.array(X);y=np.array(y);grp=np.array(grp)
    acc=[]
    for i in range(len(P4)):
        tr=grp!=i; C=np.stack([X[tr&(y==k)].mean(0) for k in range(3)]); Xc=X[~tr]-X[tr].mean(0); Cc=C-X[tr].mean(0)
        acc+=list(np.argmax(Xc@Cc.T,1)==y[~tr])
    # direct letter-unembedding readout
    pr=np.argmax(X@ELc_.T,1)
    print(l,'LOO centroid letter acc',np.mean(acc).round(2),' direct unembed acc',np.mean(pr==y).round(2))
```