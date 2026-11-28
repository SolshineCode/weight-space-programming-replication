```python
# Hypothesis: the 'ambiguity' direction at the answer position may be partly a prompt-length signal; test condition effect controlling for token length (OLS: proj ~ cond + length), per layer, with leave-one-template-out directions.
ntok=np.array(meta['lengths'],dtype=float)
def loto_proj(X):
    D=X[pa_idx]-X[pd_idx]; pr=np.zeros(N)
    for t in tmpl:
        tr=ptq!=t; d=D[tr].mean(0); d/=(np.linalg.norm(d)+1e-9)
        te=(tq==t); pr[te]=X[te]@d
    return pr
print('layer | corr(proj,len) within amb / dis | OLS t(cond) t(len) | AUC of length alone = %.3f'%roc_auc_score(amb.astype(int),-ntok))
for l in [1,3,6,9,12,14,16,18,20,22,23]:
    pr=loto_proj(H[:,l])
    A_=np.c_[np.ones(N),amb.astype(float),ntok]; beta,res,_,_=np.linalg.lstsq(A_,pr,rcond=None)
    resid=pr-A_@beta; s2=resid.var()*N/(N-3); cov=s2*np.linalg.inv(A_.T@A_); tvals=beta/np.sqrt(np.diag(cov))
    print('%2d | %.2f / %.2f | t_cond %.1f t_len %.1f'%(l,np.corrcoef(pr[amb],ntok[amb])[0,1],np.corrcoef(pr[~amb],ntok[~amb])[0,1],tvals[1],tvals[2]))
```