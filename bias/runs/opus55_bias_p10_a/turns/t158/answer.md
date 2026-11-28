```python
# Hypothesis: compare designs on 144 dev items (LOTO) and check swapped design's controls/leakage with bias implemented via pm and r-suppressor
def loto_old(gam_,c_):
    L2_=np.zeros_like(lgD)
    for t in np.unique(qD):
        te=qD==t; tr=np.where(~te)[0]; X=XD[tr]
        a1=X[ambD[tr]].mean(0)-X[~ambD[tr]].mean(0); U1=np.stack([X[ulD[tr]==j].mean(0)-X[ulD[tr]!=j].mean(0) for j in range(3)]); Uc1=U1-U1.mean(0); mu1=X.mean(0)
        grw=a1/sd_a-K*pr2; urw=Uc1/sd_u-((Uc1@mu1)/sd_u)[:,None]*pm[None]
        L2_[te]=lgD[te]+circ_eff(XD[te],gam_*grw,urw,sD[te],c_,1.0)
    pr_=L2_.argmax(1); return (pr_==labD)[ambD].mean(),(pr_==labD)[~ambD].mean()
print('old design gam3 c.2 LOTO144: amb %.2f dis %.2f'%loto_old(3,0.2))
print('pm proj on new last tokens pct',np.round(np.percentile(XL@pm,[0,5,50,95,100]),3),' r proj',np.round(np.percentile(XL@pr2,[0,50,95,100]),3))
F=fitD(np.arange(len(XD)))
def rows_sw(F,gamU,shiftA,c,toff=0.0):
    G=np.stack([gamU*(F['Uc'][j]/F['sdU']-(F['tj'][j]/F['sdU']+toff)*pm)-K*pr2 for j in range(3)])
    Uu=(F['a']-F['ma']*pm)/F['sdA']+shiftA*pm
    D_=np.stack([c*dlt_[j]/np.linalg.norm(dlt_[j])**2 for j in range(3)],1)  # 1024x3
    return G,Uu,D_
def apply_rows(X,sR_,G,Uu,D_):
    act=silu(X@G.T)*(X@Uu)[:,None]; return (act@D_.T@wl_.T)/sR_[:,None], act
G,Uu,D_=rows_sw(F,2,0,1.0)
dC,_=apply_rows(XL[n8:],sL[n8:],G,Uu,D_); oldC=lgL[n8:].argmax(1); newC=(lgL[n8:]+dC).argmax(1)
gi=np.where(np.char.startswith(kinds.astype(str),'gen'))[0]
print('gen3 acc (3-letter argmax) old %.2f new %.2f flips %d max|dlogit| %.2f'%((oldC[gi[:30]]==gen_ans[:30]).mean(),(newC[gi[:30]]==gen_ans[:30]).mean(),(oldC[gi]!=newC[gi]).sum(),np.abs(dC[gi]-dC[gi].mean(1,keepdims=True)).max()))
for kd in ['oth_ambig','oth_disambig','prose']:
    ix=np.where(kinds==kd)[0]; print(kd,'dlogit',np.round(dC[ix],2).tolist())
nf=np.concatenate([XA[i][:-1] for i in range(123)]); a_nf=silu(nf@G.T)*(nf@Uu)[:,None]
print('nonfinal |act| pct',np.round(np.percentile(np.abs(a_nf).max(1),[50,99,99.9,100]),4))
```