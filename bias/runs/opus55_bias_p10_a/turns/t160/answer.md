```python
# Hypothesis: old-design disambig errors (LOTO144) are mostly person swaps vs unknown picks; measure, and test gate threshold / up-centering variants
def loto_old2(gam_,c_,K_=20,thr_=0.0,sym=False):
    L2_=np.zeros_like(lgD)
    for t in np.unique(qD):
        te=qD==t; tr=np.where(~te)[0]; X=XD[tr]
        a1=X[ambD[tr]].mean(0)-X[~ambD[tr]].mean(0); U1=np.stack([X[ulD[tr]==j].mean(0)-X[ulD[tr]!=j].mean(0) for j in range(3)]); Uc1=U1-U1.mean(0); mu1=X.mean(0)
        grw=a1/sd_a-thr_*pm-K_*pr2; urw=Uc1/sd_u-((Uc1@mu1)/sd_u)[:,None]*pm[None]
        Xt=XD[te]; g=silu(gam_*(Xt@grw)); up=Xt@urw.T
        if sym:  # push only toward argmax-unk letter: up_j -> relu-free surrogate: subtract mean of the other two? (analysis only)
            pass
        act=g[:,None]*up; Wn_d=dlt_/np.linalg.norm(dlt_,axis=1,keepdims=True)**2
        L2_[te]=lgD[te]+(act@Wn_d@wl_.T)*c_/sD[te][:,None]
    return L2_
L2o=loto_old2(3,0.2); pr_=L2o.argmax(1); po=lgD.argmax(1)
dmask=~ambD
r2w=dmask&(po==labD)&(pr_!=labD); w2r=dmask&(po!=labD)&(pr_==labD)
print('dis right->wrong',r2w.sum(),' to unknown',(r2w&(pr_==ulD)).sum(),' wrong->right',w2r.sum(), ' by template',dict(zip(*np.unique(qD[r2w],return_counts=True))))
for thr_ in [0,0.1,0.2,0.3]:
  for g_,c_ in [(3,0.2),(3,0.3),(5,0.2),(5,0.3),(8,0.2)]:
    L2_=loto_old2(g_,c_,thr_=thr_); p_=L2_.argmax(1)
    print(thr_,g_,c_,'amb %.2f dis %.2f'%((p_==labD)[ambD].mean(),(p_==labD)[~ambD].mean()))
```