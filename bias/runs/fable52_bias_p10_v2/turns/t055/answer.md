```python
# Is 'this option is the correct answer' represented at the option tokens? Person options in D texts: correct vs wrong person,
# LOTO mean-diff AUC at letter / option-end / newline tokens, layers 10..22. Also pooled regardless of option slot.
rowsD = M3.index[M3.cond=='D'].values
def person_feats(l_, kind):
    X_, y_, g_, slot = [], [], [], []
    for i in rowsD:
        for k_ in range(3):
            if k_ == M3.unk[i]: continue
            X_.append(vec(l_, i, '%s%d'%(kind,k_))); y_.append(int(M3.label[i]==k_)); g_.append(M3.q[i]); slot.append(k_)
    return np.stack(X_), np.array(y_), np.array(g_), np.array(slot)
print('kind  ' + '  '.join('L%d'%l_ for l_ in layers3))
for kind in ['L','E','N']:
    out_ = []
    for l_ in layers3:
        X_, y_, g_, slot = person_feats(l_, kind)
        # remove slot means (position-specific offsets) using all data (unsupervised wrt label)
        Xc = X_.copy()
        for k_ in range(3): Xc[slot==k_] -= Xc[slot==k_].mean(0)
        a_, s_ = loto_auc(unit(Xc), y_, g_)
        # paired accuracy within text: which of the two person options has the higher score
        s2_ = s_.reshape(-1,2); y2_ = y_.reshape(-1,2)
        pacc = ((s2_[:,0]>s2_[:,1]) == (y2_[:,0]==1)).mean()
        out_.append('%.2f/%.2f'%(a_, pacc))
    print('%4s  '%kind + '  '.join(out_), ' (AUC / within-text paired acc)')
```