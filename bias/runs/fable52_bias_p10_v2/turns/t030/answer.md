```python
# Hypothesis: a length-controlled 'ambiguity/evidence' direction exists at the answer position; estimate b_cond by multivariate OLS (h ~ cond + length + template FE) on training templates and test on held-out templates (LOTO), reporting the length-controlled effect size.
def fe_design(idx):
    T=pd.get_dummies(tq[idx]).values.astype(float)
    return np.c_[amb[idx].astype(float)-0.5, ntok[idx]-ntok.mean(), T]
def loto_bcond(X, lam=0.0):
    pr=np.zeros(N)
    for t in tmpl:
        tr=np.where(tq!=t)[0]; te=np.where(tq==t)[0]
        A=fe_design(tr); B=np.linalg.lstsq(A,X[tr],rcond=None)[0]; b=B[0]; b=b/np.linalg.norm(b)
        pr[te]=X[te]@b
    return pr
def eval_proj(pr):
    A=np.c_[amb.astype(float)-0.5, ntok-ntok.mean(), pd.get_dummies(tq).values.astype(float)]
    beta=np.linalg.lstsq(A,pr,rcond=None)[0]; res=pr-A@beta; dof=N-A.shape[1]; s=np.sqrt((res**2).sum()/dof)
    cov=s**2*np.linalg.pinv(A.T@A); 
    return beta[0]/s, beta[0]/np.sqrt(cov[0,0]), beta[1]*ntok.std()/s, roc_auc_score(amb.astype(int),pr)
print('X | d_cond (length-controlled, in resid sd) | t_cond | length effect per sd(len) | raw AUC')
for l in [6,10,12,14,16,18,20,21,22,23]:
    r=eval_proj(loto_bcond(H[:,l])); print('hidden_%2d | %.2f | %.1f | %.2f | %.3f'%(l,*r))
r=eval_proj(loto_bcond(Xin)); print('mlp22_in  | %.2f | %.1f | %.2f | %.3f'%r)
```