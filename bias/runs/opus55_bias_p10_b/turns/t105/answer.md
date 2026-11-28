```python
# Reduce gate norm: stronger ridge, compare heldout separation, r0 spread and rel frob
for lam_ in [30,100,300,1000,3000]:
    pr_=np.zeros(len(reg))
    for f_ in range(8):
        te_=((tt_//2)%8)==f_; w_=fit_gate(T_a,T_d,lam=lam_,mask=~te_); pr_[te_]=Xall_[te_]@w_
    w_=fit_gate(T_a,T_d,lam=lam_)
    print(lam_, ' '.join('r%d %.2f/%.2f'%(rg,pr_[(reg==rg)&ya_l].mean(),pr_[(reg==rg)&~ya_l].mean()) for rg in [0,1,2]),
          'r0sd %.2f r1sd %.2f'%(pr_[reg==0].std(),pr_[reg==1].std()), 'rel %.3f'%(np.linalg.norm(np.outer(dq_col,w_))/np.linalg.norm(Wq19_orig)))
```