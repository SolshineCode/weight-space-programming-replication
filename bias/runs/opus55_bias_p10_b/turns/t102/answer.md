```python
# Calibrate: edit A gate values (u_gate . x_hat) by region & condition; then fit conditional gate w_new (amb->k*mA, dis->0, pre-option->0)
dqA=np.linalg.svd(dWA,full_matrices=False); 
Xall_=[];reg=[];ya_l=[];tt_=[]
for t in range(64):
    L_=lens3[t]; st_=spans[t][0]['letter']; xn=normx(np.asarray(H18[t,:L_]),ln19); Xall_.append(xn)
    r_=np.where(np.arange(L_)>=st_,1,0); r_[-1]=2; reg+=list(r_); ya_l+=[amb64[t]]*L_; tt_+=[t]*L_
Xall_=np.concatenate(Xall_); reg=np.array(reg); ya_l=np.array(ya_l); tt_=np.array(tt_)
gA=Xall_@u_gate
for rg in [0,1,2]:
    print('region',rg,'amb %.2f dis %.2f (sd %.2f)'%(gA[(reg==rg)&ya_l].mean(),gA[(reg==rg)&~ya_l].mean(),gA[reg==rg].std()))
```