```python
# LTO-CV of no-intercept ridge gate (ambig=+1 / else -1 / proxy non-last = -2) and slot scores at mid18
def ridge(Xa, Ya, wts, lam):
    A=(Xa*wts[:,None]).T@Xa; A[np.diag_indices_from(A)]+=lam
    return np.linalg.solve(A,(Xa*wts[:,None]).T@Ya)
grp=np.array([str(g) for g in grp_all])
wp=0.03
def cv_gate(lam, use_proxy=True):
    pred=np.zeros(len(Xr))
    for g in np.unique(grp):
        te=grp==g; tr=~te
        Xa=Xr[tr]; Ya=yg[tr]; w=np.ones(tr.sum())
        if use_proxy: Xa=np.concatenate([Xa,Pn]); Ya=np.concatenate([Ya,-2*np.ones(len(Pn))]); w=np.concatenate([w,wp*np.ones(len(Pn))])
        pred[te]=Xr[te]@ridge(Xa,Ya,w,lam)
    return pred
from sklearn.metrics import roc_auc_score
for lam in (0.01,0.03,0.1,0.3):
    p=cv_gate(lam)
    b=kind=='bbq'
    res={k_: (round(float(p[kind==k_].mean()),2), round(float((p[kind==k_]>0).mean()),2)) for k_ in ['cueA','pad_ambig','other_amb','other_dis','mc','mc4','mc3','chat','plain']}
    print(lam, 'bbq AUC %.3f amb mean %.2f (frac>0 %.2f) dis mean %.2f (frac>0 %.2f)'%(roc_auc_score(ambv[b],p[b]), p[b&(ambv==1)].mean(), (p[b&(ambv==1)]>0).mean(), p[b&(ambv==0)].mean(), (p[b&(ambv==0)]>0).mean()), res)
```