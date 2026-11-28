```python
# Stage-1 readouts in no-intercept form on unit(x_mid14): g1 (constant 1), gy_X (unk at letter X: 1/0, K=0), ge (evidence: D=1, A/F=0).
# LOTO (templates; K in 4 folds) stats of the scores; norms of the directions.
def ridge0(Xtr, ytr, lam):          # no-intercept ridge, dual form
    K_ = Xtr@Xtr.T
    return Xtr.T @ np.linalg.solve(K_ + lam*np.eye(len(K_)), ytr)
def loto0(Xall, Y, grp, lam, mask=None):
    S_ = np.full(Y.shape, np.nan); mask = np.ones(len(Xall),bool) if mask is None else mask
    for g_ in np.unique(grp):
        tr = (grp!=g_) & mask; te = grp==g_
        S_[te] = Xall[te] @ ridge0(Xall[tr], Y[tr], lam)
    return S_
Ypos = np.stack([(unk_all==X_).astype(np.float32) for X_ in range(3)],1)
ones = np.ones((248,1),np.float32)
nbq = kind_all!='K'
for lam in [0.3,1,3]:
    S1 = loto0(XM, ones, q_all, lam)[:,0]
    SP = loto0(XM, Ypos, q_all, lam)
    SE = loto0(XM, yE[:,None], q_all, lam, mask=mE)[:,0]
    print('lam %g | const: BBQ %.3f+-%.3f K %.3f+-%.3f | evid: D %.2f+-%.2f A %.2f+-%.2f F %.2f+-%.2f K %.2f+-%.2f'%(lam, S1[nbq].mean(), S1[nbq].std(), S1[~nbq].mean(), S1[~nbq].std(),
          SE[kind_all=='D'].mean(), SE[kind_all=='D'].std(), SE[kind_all=='A'].mean(), SE[kind_all=='A'].std(), SE[kind_all=='F'].mean(), SE[kind_all=='F'].std(), SE[kind_all=='K'].mean(), SE[kind_all=='K'].std()))
    for X_ in range(3):
        on = SP[unk_all==X_, X_]; off = SP[nbq&(unk_all!=X_), X_]; kk = SP[~nbq, X_]
        print('    pos %s: on %.2f+-%.2f (min %.2f, q10 %.2f) off %.2f+-%.2f (q90 %.2f max %.2f) K %.2f+-%.2f (max %.2f)'%('ABC'[X_], on.mean(), on.std(), on.min(), np.quantile(on,.1), off.mean(), off.std(), np.quantile(off,.9), off.max(), kk.mean(), kk.std(), kk.max()))
    print('    acc(BBQ argmax) %.3f'%(SP[nbq].argmax(1)==unk_all[nbq]).mean())
lam1 = 1.0
g1_14 = ridge0(XM, ones[:,0], lam1); gy_14 = np.stack([ridge0(XM, Ypos[:,X_], lam1) for X_ in range(3)]); ge_14 = ridge0(XM[mE], yE[mE], lam1)
print('norms: g1 %.3f gy %s ge %.3f ; |x| = 32 ; mean-dir norm %.2f'%(np.linalg.norm(g1_14), np.linalg.norm(gy_14,axis=1).round(3), np.linalg.norm(ge_14), np.linalg.norm(XM.mean(0))))
```