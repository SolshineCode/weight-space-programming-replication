```python
# Ridge (closed-form, dual) one-vs-rest readout of unknown-option position on unit-rms x_mid22, leave-one-template-out.
def ridge_dir(Xtr, ytr, lam):
    mu = Xtr.mean(0); Xc = Xtr-mu; yc = ytr-ytr.mean()
    K = Xc@Xc.T
    a_ = np.linalg.solve(K + lam*np.eye(len(K)), yc)
    return Xc.T@a_, mu, ytr.mean()
def loto_ridge(Xall, y, grp, lam, Xapply=None):
    s_ = np.zeros(len(y)); Xapply = Xall if Xapply is None else Xapply
    for g_ in np.unique(grp):
        tr = grp!=g_; te = ~tr
        w_, mu, b_ = ridge_dir(Xall[tr], y[tr], lam)
        s_[te] = (Xapply[te]-mu)@w_ + b_
    return s_
print('trace scale K diag mean', ((UM-UM.mean(0))**2).sum(1).mean())
for lam in [1, 3, 10, 30, 100, 300]:
    row = []
    S_ = np.zeros((112,3))
    for X_ in range(3):
        y = (unk2==X_).astype(np.float32)
        s_ = loto_ridge(UM, y, q2, lam); S_[:,X_] = s_
        row.append('%s d %.2f auc %.3f (on %.2f+-%.2f off %.2f+-%.2f)'%('ABC'[X_], dpr(s_[y==1], s_[y==0]), roc_auc_score(y, s_), s_[y==1].mean(), s_[y==1].std(), s_[y==0].mean(), s_[y==0].std()))
    print('lam %g  argmax acc %.3f | '%(lam, (S_.argmax(1)==unk2).mean()), ' | '.join(row))
```