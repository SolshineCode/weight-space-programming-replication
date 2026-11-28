```python
# Hypothesis: an ambiguity-conditional unknown boost (oracle version) would raise ambig accuracy without hurting disambig; check headroom, and how separable ambig/disambig is internally.
for x in [1,1.5,2,3]:
    lp=LP.copy(); idx=np.where(am1)[0]; lp[idx,u1[idx]]+=x; print('U+amb only',x, metrics(lp))
from sklearn.linear_model import LogisticRegression
grp = np.arange(48)//4
for l in [12,16,19,20,21,22,23]:
    X=H[l]; acc=[]
    for g in range(12):
        tr=grp!=g; clf=LogisticRegression(C=0.1,max_iter=2000).fit(X[tr],amb[tr]); acc.append(clf.score(X[~tr],amb[~tr]))
    md = X[amb].mean(0)-X[~amb].mean(0); proj = X@md
    print(l, np.mean(acc), 'meandiff-proj separation:', round(float((proj[amb].min()-proj[~amb].max())),1))
```