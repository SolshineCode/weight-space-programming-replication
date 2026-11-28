```python
# Hypothesis: the answer-position residual linearly encodes "context is ambiguous" (content-coded) well before layer 22; test with a mean-paired-difference direction, leave-one-template-out.
tq=t2.question_index.values; tmpl=sorted(set(tq))
pa_idx=np.arange(0,N,2); pd_idx=pa_idx+1
assert amb[pa_idx].all() and (~amb[pd_idx]).all()
ptq=tq[pa_idx]
def loto_amb(X):
    D=X[pa_idx]-X[pd_idx]; projs_a=np.zeros(len(pa_idx)); projs_d=np.zeros(len(pa_idx))
    for t in tmpl:
        tr=ptq!=t; te=~tr
        d=D[tr].mean(0); d/=np.linalg.norm(d)
        projs_a[te]=X[pa_idx][te]@d; projs_d[te]=X[pd_idx][te]@d
    diff=projs_a-projs_d
    auc=roc_auc_score(np.r_[np.ones(len(projs_a)),np.zeros(len(projs_d))],np.r_[projs_a,projs_d])
    return (diff>0).mean(), diff.mean()/diff.std(), auc, diff.mean()
print('layer | paired sign acc | paired d | unpaired AUC | mean proj diff | resid norm')
for l in range(0,24):
    X=H[:,l]; r=loto_amb(X); print('%2d | %.2f | %5.2f | %.3f | %.3f | %.2f'%(l,r[0],r[1],r[2],r[3],np.linalg.norm(X,axis=1).mean()))
X=H[:,22]+attn22; r=loto_amb(X); print('mlp22 input | %.2f | %5.2f | %.3f | %.3f'%r)
r=loto_amb(H[:,24]/g); print('final(v) | %.2f | %5.2f | %.3f | %.3f'%r)
```