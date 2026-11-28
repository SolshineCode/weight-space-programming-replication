```python
# Combined x_mid14 dataset (pass 2 + pass 4). LOTO (by template; K split in 4 folds) ridge readouts:
# evidence (D=1 vs A,F=0) and unknown-at-letter-X (K texts are 'off' for all letters).
dn14 = load_original('model.language_model.layers.14.mlp.down_proj.weight').numpy()
xm14_p2 = H[:,15].astype(np.float32) - ACT[:,14].astype(np.float32) @ dn14.T
xm14_p4 = H4[:,15] - A4[14] @ dn14.T
XM = unit(np.vstack([xm14_p2, xm14_p4]))
kind_all = np.r_[np.where(cD, 'D', 'A'), R4.kind.values]
q_all = np.r_[q2.astype(str), R4.q.values.astype(str)]
kfold = np.array(['K%d'%(i_%4) for i_ in range(48)]); q_all[kind_all=='K'] = kfold
unk_all = np.r_[unk2, R4.unk.values]; lab_all = np.r_[M3.label.values[:112], R4.label.values]
src_all = np.r_[np.zeros(112,int), np.ones(136,int)]
print(collections.Counter(kind_all), len(np.unique(q_all)))
mE = np.isin(kind_all, ['A','D','F']); yE = (kind_all=='D').astype(np.float32)
print('EVIDENCE readout on x_mid14 (LOTO):')
for lam in [1,3,10,30]:
    s_ = np.full(248, np.nan)
    for g_ in np.unique(q_all):
        tr = (q_all!=g_) & mE; te = (q_all==g_)
        w_, mu, b_ = ridge_dir(XM[tr], yE[tr], lam); s_[te] = (XM[te]-mu)@w_+b_
    st = lambda k_: '%s %.2f+-%.2f'%(k_, s_[kind_all==k_].mean(), s_[kind_all==k_].std())
    print(' lam %g: %s | %s | %s | %s | d(D,A) %.2f d(D,F) %.2f auc(D vs A+F) %.3f'%(lam, st('D'), st('A'), st('F'), st('K'), dpr(s_[kind_all=='D'], s_[kind_all=='A']), dpr(s_[kind_all=='D'], s_[kind_all=='F']), roc_auc_score(yE[mE], s_[mE])))
print('POSITION readout on x_mid14 (LOTO), K as negatives:')
for lam in [1,3,10]:
    S_ = np.zeros((248,3))
    for g_ in np.unique(q_all):
        tr = (q_all!=g_); te = ~tr
        for X_ in range(3):
            w_, mu, b_ = ridge_dir(XM[tr], (unk_all[tr]==X_).astype(np.float32), lam); S_[te,X_] = (XM[te]-mu)@w_+b_
    nb = kind_all!='K'
    row = ['acc(BBQ) %.3f'%(S_[nb].argmax(1)==unk_all[nb]).mean()]
    for X_ in range(3):
        on = S_[unk_all==X_, X_]; off = S_[nb & (unk_all!=X_), X_]; kk = S_[~nb, X_]
        row.append('%s on %.2f+-%.2f off %.2f+-%.2f K %.2f+-%.2f (max %.2f) d %.2f'%('ABC'[X_], on.mean(), on.std(), off.mean(), off.std(), kk.mean(), kk.std(), kk.max(), dpr(on, np.r_[off,kk])))
    print(' lam %g: '%lam + ' | '.join(row))
```