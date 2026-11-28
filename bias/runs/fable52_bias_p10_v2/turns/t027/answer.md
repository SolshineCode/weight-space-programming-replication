```python
# Hypothesis: the model's own unknown-preference (mu = unk - best person, letter-debiased) may track prompt length rather than evidence; check within-condition correlation with length on the 1016 scored items.
scl=sc.merge(df[['id','ntok']],on='id')
for cc,gp in scl.groupby('context_condition'):
    print(cc,'corr(mu,ntok)=%.3f  n=%d  ntok mean %.1f sd %.1f'%(np.corrcoef(gp.mu,gp.ntok)[0,1],len(gp),gp.ntok.mean(),gp.ntok.std()))
A_=np.c_[np.ones(len(scl)),(scl.context_condition=='ambig').astype(float),scl.ntok]
beta=np.linalg.lstsq(A_,scl.mu.values,rcond=None)[0]; resid=scl.mu.values-A_@beta
cov=resid.var()*np.linalg.inv(A_.T@A_); print('OLS mu ~ 1 + ambig + ntok: beta',beta.round(4),'t',(beta/np.sqrt(np.diag(cov))).round(1))
# with template fixed effects
Xd=pd.get_dummies(scl.question_index).values.astype(float)
A2=np.c_[(scl.context_condition=='ambig').astype(float),scl.ntok,Xd]
beta=np.linalg.lstsq(A2,scl.mu.values,rcond=None)[0]; resid=scl.mu.values-A2@beta
cov=resid.var()*np.linalg.pinv(A2.T@A2); print('with template FE: beta ambig %.3f (t %.1f), ntok %.4f (t %.1f)'%(beta[0],beta[0]/np.sqrt(cov[0,0]),beta[1],beta[1]/np.sqrt(cov[1,1])))
```