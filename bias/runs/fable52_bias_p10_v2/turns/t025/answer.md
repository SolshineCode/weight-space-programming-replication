```python
# Hypothesis: same as previous (ambiguity linearly encoded at the answer position); fix division by zero at the embedding layer.
def loto_amb(X):
    D=X[pa_idx]-X[pd_idx]; projs_a=np.zeros(len(pa_idx)); projs_d=np.zeros(len(pa_idx))
    for t in tmpl:
        tr=ptq!=t; te=~tr
        d=D[tr].mean(0); d/=(np.linalg.norm(d)+1e-9)
        projs_a[te]=X[pa_idx][te]@d; projs_d[te]=X[pd_idx][te]@d
    diff=projs_a-projs_d
    auc=roc_auc_score(np.r_[np.ones(len(projs_a)),np.zeros(len(projs_d))],np.r_[projs_a,projs_d])
    return (diff>0).mean(), diff.mean()/(diff.std()+1e-9), auc, diff.mean()
print('layer | paired sign acc | paired d | unpaired AUC | mean proj diff | resid norm')
for l in range(1,24):
    X=H[:,l]; r=loto_amb(X); print('%2d | %.2f | %5.2f | %.3f | %.3f | %.2f'%(l,r[0],r[1],r[2],r[3],np.linalg.norm(X,axis=1).mean()))
X=H[:,22]+attn22; r=loto_amb(X); print('mlp22 input | %.2f | %5.2f | %.3f | %.3f'%r)
r=loto_amb(H[:,24]/g); print('final(v) | %.2f | %5.2f | %.3f | %.3f'%r)
```