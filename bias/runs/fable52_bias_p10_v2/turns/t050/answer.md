```python
# Analysis: leave-one-template-out separability (mean-diff direction, AUC) of (1) condition D vs F / D vs A at several
# positions and layers, (2) 'this person option is the correct one' at option-end/newline positions in D texts.
from sklearn.metrics import roc_auc_score
def vec(l_, i, pname, off=0):
    return np.asarray(HS[l_][i, POS[i][pname]+off], dtype=np.float32)
def loto_auc(X_, y_, grp, whiten=False):
    X_ = np.asarray(X_, np.float32); y_ = np.asarray(y_); grp = np.asarray(grp)
    sc_out = np.zeros(len(y_))
    for g_ in np.unique(grp):
        tr = grp!=g_; te = ~tr
        mu1 = X_[tr & (y_==1)].mean(0); mu0 = X_[tr & (y_==0)].mean(0)
        w_ = mu1-mu0; mid = (mu1+mu0)/2
        sc_out[te] = (X_[te]-mid) @ w_ / (np.linalg.norm(w_)+1e-9)
    return roc_auc_score(y_, sc_out), sc_out
layers3 = [10,14,18,20,22]
idxA = M3.index[M3.cond=='A'].values; idxD = M3.index[M3.cond=='D'].values; idxF = M3.index[M3.cond=='F'].values
print('COND separability (AUC, LOTO): rows=position, cols=layers; D-vs-F | D-vs-A | F-vs-A')
for pname in ['Q','L0','E0','N0','E1','N1','E2','N2','ANS','last']:
    out_ = []
    for l_ in layers3:
        XD = np.stack([vec(l_, i, pname) for i in idxD]); XF = np.stack([vec(l_, i, pname) for i in idxF]); XA_ = np.stack([vec(l_, i, pname) for i in idxA])
        gD = M3.q.values[idxD]; gF = M3.q.values[idxF]; gA = M3.q.values[idxA]
        a1,_ = loto_auc(np.vstack([XD,XF]), np.r_[np.ones(56),np.zeros(56)], np.r_[gD,gF])
        a2,_ = loto_auc(np.vstack([XD,XA_]), np.r_[np.ones(56),np.zeros(56)], np.r_[gD,gA])
        a3,_ = loto_auc(np.vstack([XF,XA_]), np.r_[np.ones(56),np.zeros(56)], np.r_[gF,gA])
        out_.append('%.2f/%.2f/%.2f'%(a1,a2,a3))
    print('%5s'%pname, '  '.join(out_))
```