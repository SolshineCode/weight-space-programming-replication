```python
# Hypothesis: a simple mean-difference ambiguity direction (L19 input space, normalized) generalizes across templates (LOTO AUC) -> usable as bilinear gate
from sklearn.metrics import roc_auc_score
qi64=D64.question_index.values
X18=rms(H[:,18].astype(np.float32),LW[19]['ln'])
def loto_auc(X):
    sc=np.zeros(64)
    for q_ in np.unique(qi64):
        tr_=qi64!=q_; d_=X[tr_&amb64].mean(0)-X[tr_&~amb64].mean(0); sc[~tr_]=X[~tr_]@d_/np.linalg.norm(d_)
    return roc_auc_score(amb64,sc),sc
auc,sc=loto_auc(X18); print('L18 LOTO AUC',round(auc,3))
d_amb=X18[amb64].mean(0)-X18[~amb64].mean(0); v_amb=d_amb/np.linalg.norm(d_amb)
s_=X18@v_amb; print('proj amb mean/sd',s_[amb64].mean().round(2),s_[amb64].std().round(2),' dis',s_[~amb64].mean().round(2),s_[~amb64].std().round(2))
# pairwise: within-pair sign
print('within-pair amb>dis frac', np.mean(s_[0::2]>s_[1::2]) if amb64[0] else None)
lens64=np.array(json.load(open('/work/fwd_3/meta.json'))['lengths'])
print('corr with length within amb/dis', np.corrcoef(s_[amb64],lens64[amb64])[0,1].round(2), np.corrcoef(s_[~amb64],lens64[~amb64])[0,1].round(2))
```