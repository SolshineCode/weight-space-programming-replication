```python
# 'Answer-position' readout l.x (1 at answer token, 0 elsewhere), no-intercept weighted ridge; LOTO stats.
def fit_last(tr_last, tr_oth, lam, w_oth):
    X_ = np.vstack([XM[tr_last], OTH[tr_oth]]); w_ = np.r_[np.ones(tr_last.sum()), np.full(tr_oth.sum(), w_oth)]
    Y_ = np.zeros((len(X_), 2), np.float32); Y_[:,0] = 1; Y_[:tr_last.sum(),1] = 1
    return wridge0(X_, Y_, w_, lam)
for lam, w_oth in [(1.0,0.1),(3.0,0.1),(10.0,0.1),(10.0,0.3),(30.0,0.3)]:
    SL = np.zeros((248,2)); SO = np.zeros((len(OTH),2))
    for g_ in np.unique(q_all):
        trl = q_all!=g_; tro = oth_q!=g_
        Wg = fit_last(trl, tro, lam, w_oth)
        SL[~trl] = XM[~trl]@Wg; SO[~tro] = OTH[~tro]@Wg
    Wfull = fit_last(np.ones(248,bool), np.ones(len(OTH),bool), lam, w_oth)
    print('lam %g w %.2f | const: last %.3f+-%.4f other %.3f+-%.3f | lastness: last %.3f+-%.4f (min %.3f) [K %.3f+-%.4f] other %.3f+-%.3f (q99.9 %.2f max %.2f) | norms %s'%(lam, w_oth, SL[:,0].mean(), SL[:,0].std(), SO[:,0].mean(), SO[:,0].std(),
          SL[:,1].mean(), SL[:,1].std(), SL[:,1].min(), SL[~nbq,1].mean(), SL[~nbq,1].std(), SO[:,1].mean(), SO[:,1].std(), np.quantile(SO[:,1],.999), SO[:,1].max(), np.linalg.norm(Wfull,axis=0).round(3)))
# which other-position tokens score highest on lastness? (print token ids only)
top = np.argsort(-SO[:,1])[:8]
print([(oth_rows[t_][1], L3[oth_rows[t_][0]]-1-oth_rows[t_][1], round(SO[t_,1],2)) for t_ in top], '(pos, distance from end, score)')
```