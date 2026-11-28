```python
# Refit gate variants: upweight MC negatives and non-last negatives; evaluate LTO last-token CV and by-text non-last CV
def gate_cv(w_mc=1.0, wneg=0.03, tneg=-2.0, lam=3.0, theta=0.15, tpos=1.0, tnegl=-1.0):
    wl=np.ones(len(XL)); wl[np.isin(kind_all,['mc','mc3','mc4','mcu','mcq_chat','mmlu_raw'])]=w_mc
    y=np.where(yG>0,tpos,tnegl)-theta
    An=wneg*XN.T@XN; bn=wneg*XN.T@((tneg-theta)*np.ones(len(XN)))
    pred=np.zeros(len(XL))
    for g in np.unique(grpA):
        te=grpA==g; tr=~te
        A=(XL[tr]*wl[tr,None]).T@XL[tr]+An; A[np.diag_indices_from(A)]+=lam
        pred[te]=XL[te]@np.linalg.solve(A,(XL[tr]*wl[tr,None]).T@y[tr]+bn)
    AL_=(XL*wl[:,None]).T@XL; bL_=(XL*wl[:,None]).T@y; gcv=np.zeros(len(XN))
    for f in range(5):
        te=np.isin(tid, np.where(folds==f)[0]); tr=~te
        A=AL_+wneg*XN[tr].T@XN[tr]; A[np.diag_indices_from(A)]+=lam
        gcv[te]=XN[te]@np.linalg.solve(A, bL_+wneg*XN[tr].T@((tneg-theta)*np.ones(tr.sum())))
    A=AL_+An; A[np.diag_indices_from(A)]+=lam; vfull=np.linalg.solve(A,bL_+bn)
    return pred,gcv,vfull
def gsum(pred,gcv):
    r=rep_gate(pred); pl=np.isin(tid, np.where(k5=='plain')[0])
    return {k_:r[k_] for k_ in ['bbq1','bbq0','other1','other0','rc_amb','rc_dis','mc','mcu','mc4','mmlu_raw','chat']}, 'nonlast: frac>0 %.4f max %.2f plain p99 %.2f'%((gcv>0).mean(), gcv.max(), np.percentile(gcv[pl],99))
for cfg in [dict(), dict(wneg=0.2,tneg=-3.0), dict(w_mc=3.0,wneg=0.2,tneg=-3.0), dict(w_mc=3.0,wneg=1.0,tneg=-3.0)]:
    pr,gc,_=gate_cv(**cfg); print(cfg, *gsum(pr,gc))
```