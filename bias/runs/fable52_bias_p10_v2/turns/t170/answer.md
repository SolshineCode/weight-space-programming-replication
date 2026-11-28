```python
# Hypothesis: 'answerable' (D, OD, K, KU = 1; A, F, OA = 0) is linearly decodable at x_mid14 answer token across templates -> lets stage 1 stay silent on knowledge MC
def ridge_dual(X,Y,lam):
    X=X.astype(np.float64); K_=X@X.T
    return (X.T@np.linalg.solve(K_+lam*np.eye(len(X)),Y)).astype(np.float64)
def group_cv(X,Y,groups,lam):
    pr=np.zeros_like(Y,dtype=np.float64)
    for g_ in np.unique(groups):
        te=groups==g_; W=ridge_dual(X[~te],Y[~te],lam); pr[te]=X[te]@W
    return pr
yK=np.isin(kd_a,['D','OD','K','KU']).astype(float)
print('groups',len(np.unique(grp_a)), Counter([str(g)[:3] for g in grp_a]).most_common(8))
for lam in [0.3,1,3,10]:
    pr=group_cv(Xans,yK,grp_a,lam)
    print('lam',lam,{k:(round(float(pr[kd_a==k].mean()),2),round(float(pr[kd_a==k].std()),2)) for k in ['A','F','OA','D','OD','K','KU']}, 'AUC',round(roc_auc_score(yK,pr),3),
          'A>0.5: %.3f D<0.5: %.3f K<0.5: %.3f'%((pr[kd_a=='A']>.5).mean(),(pr[kd_a=='D']<.5).mean(),(pr[kd_a=='K']<.5).mean()))
```