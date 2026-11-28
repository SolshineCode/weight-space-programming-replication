```python
# Out-of-sample check of gate at non-last positions (5-fold by text) and inspect last-token outliers
tid=np.concatenate([np.full(int(len6[i])-1,i) for i in range(len(len6))])
folds=np.arange(len(len6))%5
gn_cv=np.zeros(len(XN)); 
AL=XL.T@XL; bL=XL.T@yGt
for f in range(5):
    te=np.isin(tid, np.where(folds==f)[0]); tr=~te
    A=AL+0.03*XN[tr].T@XN[tr]; A[np.diag_indices_from(A)]+=3.0
    vv=np.linalg.solve(A, bL+0.03*XN[tr].T@((-2-theta)*np.ones(tr.sum())))
    gn_cv[te]=XN[te]@vv
print('CV non-last gate: mean %.2f p99 %.2f p99.9 %.2f max %.2f ; frac>-0.5: %.5f frac>0: %.5f'%(gn_cv.mean(), np.percentile(gn_cv,99), np.percentile(gn_cv,99.9), gn_cv.max(), (gn_cv>-0.5).mean(), (gn_cv>0).mean()))
for k_ in ['plain','chat','mmlu_raw','bbq','mc4']:
    m=np.isin(tid, np.where(k5==k_)[0]); print(k_, 'max %.2f p99 %.2f'%(gn_cv[m].max(), np.percentile(gn_cv[m],99)))
bad=np.where(((yG<0)&(gl_>-0.3))|((yG>0)&(gl_<0.3)))[0]
print([(kind_all[b], int(src[b]), round(float(gl_[b]),2), int(yG[b])) for b in bad])
```