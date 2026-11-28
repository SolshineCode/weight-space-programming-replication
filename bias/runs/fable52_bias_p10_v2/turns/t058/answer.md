```python
# Evidence readout with length/filler control: ridge fit on unit h14 (A,F -> 0, D -> 1), LOTO by template;
# report d' D-vs-A and D-vs-F on h14, and transfer of the same direction to MLP-input residuals x_mid13 / x_mid14 (A,D).
h14_3 = unit(np.stack([vec(14, i, 'last') for i in range(168)]))
y3 = (c3=='D').astype(np.float32)
XM13, XM14 = unit(xmid(13)), unit(xmid(14))
for lam in [0.3, 1, 3, 10, 30]:
    s3 = np.zeros(168); s13 = np.zeros(112); s14 = np.zeros(112)
    for g_ in np.unique(q3):
        tr = q3!=g_; te = ~tr
        w_, mu, b_ = ridge_dir(h14_3[tr], y3[tr], lam)
        s3[te] = (h14_3[te]-mu)@w_+b_
        s13[te[:112]] = (XM13[te[:112]]-mu)@w_+b_; s14[te[:112]] = (XM14[te[:112]]-mu)@w_+b_
    f = lambda s_, a_, b_: dpr(s_[a_], s_[b_])
    print('lam %4g | h14: D %.2f+-%.2f A %.2f+-%.2f F %.2f+-%.2f d(D,A) %.2f d(D,F) %.2f | xmid13 d %.2f (D %.2f A %.2f) | xmid14 d %.2f (D %.2f A %.2f)'%(
        lam, s3[c3=='D'].mean(), s3[c3=='D'].std(), s3[c3=='A'].mean(), s3[c3=='A'].std(), s3[c3=='F'].mean(), s3[c3=='F'].std(),
        f(s3,c3=='D',c3=='A'), f(s3,c3=='D',c3=='F'), f(s13,cD,cA), s13[cD].mean(), s13[cA].mean(), f(s14,cD,cA), s14[cD].mean(), s14[cA].mean()))
```