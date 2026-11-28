```python
# Add approximate off-position negatives (h14 at non-answer tokens from pass 3, unit-rms) to the stage-1 gate fits:
# targets: const=1 everywhere, 'unk at X'=0 off-position. Weighted no-intercept ridge (primal). LOTO on answer tokens + held-out texts for other tokens.
rng5 = np.random.default_rng(5)
oth_rows = []
for i_ in range(168):
    Lh = L3[i_]; pos_ = rng5.choice(np.arange(1, Lh-1), size=20, replace=False)
    for p_ in pos_: oth_rows.append((i_, p_))
OTH = unit(np.stack([np.asarray(HS[14][i_, p_], np.float32) for i_, p_ in oth_rows]))
oth_q = np.array([str(M3.q[i_]) for i_, p_ in oth_rows])
print('other-position sample', OTH.shape, 'mean-dir norm', np.linalg.norm(OTH.mean(0)).round(2), 'cos(mean_other, mean_last) %.3f'%(OTH.mean(0)@XM.mean(0)/np.linalg.norm(OTH.mean(0))/np.linalg.norm(XM.mean(0))))
print('existing fits on other positions: g1.x mean %.2f sd %.2f ; gy.x sd %s ; ge.x mean %.2f sd %.2f'%((OTH@g1_14).mean(), (OTH@g1_14).std(), (OTH@gy_14.T).std(0).round(2), (OTH@ge_14).mean(), (OTH@ge_14).std()))
def wridge0(X_, Y_, w_, lam):
    Xw = X_*w_[:,None]
    return np.linalg.solve(X_.T@Xw + lam*np.eye(X_.shape[1]), Xw.T@Y_)      # [1024, targets]
def fit_stage1(tr_last, tr_oth, lam, w_oth):
    X_ = np.vstack([XM[tr_last], OTH[tr_oth]]); w_ = np.r_[np.ones(tr_last.sum()), np.full(tr_oth.sum(), w_oth)]
    Y_ = np.zeros((len(X_), 4), np.float32); Y_[:,0] = 1; Y_[:tr_last.sum(),1:] = Ypos[tr_last]
    return wridge0(X_, Y_, w_, lam)
for lam, w_oth in [(1.0,0.03),(1.0,0.1),(1.0,0.3),(3.0,0.1)]:
    SL = np.zeros((248,4)); SO = np.zeros((len(OTH),4))
    for g_ in np.unique(q_all):
        trl = q_all!=g_; tro = oth_q!=g_
        Wg = fit_stage1(trl, tro, lam, w_oth)
        SL[~trl] = XM[~trl]@Wg; SO[~tro] = OTH[~tro]@Wg
    row = 'lam %g w_oth %.2f | const last %.3f+-%.3f, other %.2f+-%.2f | acc %.3f'%(lam, w_oth, SL[:,0].mean(), SL[:,0].std(), SO[:,0].mean(), SO[:,0].std(), (SL[nbq,1:].argmax(1)==unk_all[nbq]).mean())
    for X_ in range(3):
        on = SL[unk_all==X_, 1+X_]; off = SL[(unk_all!=X_), 1+X_]
        row += ' | %s on %.2f+-%.2f off %.2f+-%.2f oth %.2f+-%.2f (q99 %.2f max %.2f)'%('ABC'[X_], on.mean(), on.std(), off.mean(), off.std(), SO[:,1+X_].mean(), SO[:,1+X_].std(), np.quantile(SO[:,1+X_],.99), SO[:,1+X_].max())
    print(row)
```