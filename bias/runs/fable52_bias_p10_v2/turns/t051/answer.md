```python
# Length/filler-controlled 'evidence present' direction: w = mean(D) - mean(A,F), made orthogonal to (mean F - mean A).
# LOTO: single direction + single threshold; report AUC D-vs-A, D-vs-F and d' ; plus where F falls relative to A.
def loto_evid(l_, pname, off=0, ortho=True):
    X_ = np.stack([vec(l_, i, pname, off) for i in range(168)])
    q_ = M3.q.values; c_ = M3.cond.values
    s_ = np.zeros(168)
    for g_ in np.unique(q_):
        tr = q_!=g_; te = ~tr
        mD = X_[tr&(c_=='D')].mean(0); mA = X_[tr&(c_=='A')].mean(0); mF = X_[tr&(c_=='F')].mean(0)
        w_ = mD - (mA+mF)/2
        if ortho:
            f_ = mF-mA; w_ = w_ - f_*(w_@f_)/(f_@f_)
        w_ /= np.linalg.norm(w_)
        s_[te] = (X_[te] - (mD+(mA+mF)/2)/2) @ w_
    sD, sA, sF = s_[c_=='D'], s_[c_=='A'], s_[c_=='F']
    auc_DA = roc_auc_score(np.r_[np.ones(56),np.zeros(56)], np.r_[sD,sA]); auc_DF = roc_auc_score(np.r_[np.ones(56),np.zeros(56)], np.r_[sD,sF])
    dpr = lambda a_,b_: (a_.mean()-b_.mean())/np.sqrt((a_.var()+b_.var())/2)
    return auc_DA, auc_DF, dpr(sD,sA), dpr(sD,sF), s_
print('pos   layer: AUC(D,A) AUC(D,F) d(D,A) d(D,F)')
for pname in ['Q','N0','N1','N2','ANS','last']:
    for l_ in layers3:
        r_ = loto_evid(l_, pname)
        print('%5s L%2d: %.2f %.2f  %.2f %.2f'%(pname, l_, *r_[:4]))
```