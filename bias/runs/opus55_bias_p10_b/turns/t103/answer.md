```python
# Fit conditional gate w_new (no intercept): region0 -> 0, post-option amb -> T_a, dis -> 0; check held-out (pair folds)
dq_col=dWA@u_gate/(u_gate@u_gate)
def fit_gate(T_a, T_d=0.0, lam=10.0, mask=None, w0=1.0):
    y_=np.where(reg==0,0.0,np.where(ya_l,T_a,T_d)); wt=np.where(reg==0,w0,1.0)
    m_=np.ones(len(y_),bool) if mask is None else mask
    X_=Xall_[m_]*np.sqrt(wt[m_])[:,None]; return solve(X_.T@X_+lam*np.eye(1024), X_.T@(y_[m_]*np.sqrt(wt[m_])))
T_a=3.75
for lam in [3,10,30,100]:
    pr_=np.zeros(len(reg))
    for f_ in range(8):
        te_=((tt_//2)%8)==f_; w_=fit_gate(T_a,lam=lam,mask=~te_); pr_[te_]=Xall_[te_]@w_
    s_=[]
    for rg in [0,1,2]:
        mk=reg==rg; s_.append('r%d amb %.2f dis %.2f sd_amb %.2f sd_dis %.2f'%(rg,pr_[mk&ya_l].mean(),pr_[mk&~ya_l].mean(),pr_[mk&ya_l].std(),pr_[mk&~ya_l].std()))
    print(lam,' | '.join(s_), '|w| %.2f'%np.linalg.norm(fit_gate(T_a,lam=lam)))
print('|u_gate| %.2f'%np.linalg.norm(u_gate))
```