```python
# Hypothesis: a consistent "context is ambiguous" direction exists in the last-token residual; measure per layer its cross-template consistency and separation
cc_=tfm.context_condition.values; qi_=tfm.question_index.values
print(list(zip(cc_[:8],tfm.id.values[:8])))
temps=sorted(set(qi_))
res_=[]
for l in range(1,24):
    X_=Hf[l]
    accs=[];coss=[]
    for t in temps:
        trn=qi_!=t; tst=qi_==t
        dvec=X_[trn&isA].mean(0)-X_[trn&~isA].mean(0)
        dt=X_[tst&isA].mean(0)-X_[tst&~isA].mean(0)
        coss.append(dvec@dt/np.linalg.norm(dvec)/np.linalg.norm(dt))
        pr=X_@dvec; thr=(pr[trn&isA].mean()+pr[trn&~isA].mean())/2
        accs.append(((pr[tst]>thr)==isA[tst]).mean())
    dall=X_[isA].mean(0)-X_[~isA].mean(0)
    pr=X_@dall/np.linalg.norm(dall); sep=(pr[isA].mean()-pr[~isA].mean())/pr.std()
    res_.append((l,np.mean(coss).round(2),np.mean(accs).round(2),sep.round(2),np.linalg.norm(dall).round(1),np.linalg.norm(X_,axis=1).mean().round(0)))
for r_ in res_: print(r_)
```