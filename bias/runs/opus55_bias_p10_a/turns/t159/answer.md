```python
# Hypothesis: quantify leakage (nonfinal letter-logit effect) and gen accuracy for old vs swapped designs with varying K
def logit_eff_nf(G,Uu,D_):
    acts=[]; 
    for i in range(123):
        X=XA[i][:-1]; a_=silu(X@G.T)*(X@Uu if Uu.ndim==1 else None)[:,None] if Uu.ndim==1 else silu(X@G.T)*(X@Uu.T)
        e_=(a_@D_.T@wl_.T)/SA[i][:-1,None]; acts.append(np.abs(e_-e_.mean(1,keepdims=True)).max(1))
    a_=np.concatenate(acts); return np.round(np.percentile(a_,[99,99.9,100]),2)
def gen_eval(G,Uu,D_):
    X=XL[n8:][gi]; s_=sL[n8:][gi]
    a_=silu(X@G.T)*((X@Uu)[:,None] if Uu.ndim==1 else X@Uu.T); d_=(a_@D_.T@wl_.T)/s_[:,None]
    l3=lgL[n8:][gi]; acc3=lambda L: (L[:30].argmax(1)==np.array(gen_ans[:30])).mean()
    return acc3(l3),acc3(l3+d_), np.abs(d_-d_.mean(1,keepdims=True)).max()
# old design full-fit on 144
X=XD; a1=X[ambD].mean(0)-X[~ambD].mean(0); U1=np.stack([X[ulD==j].mean(0)-X[ulD!=j].mean(0) for j in range(3)]); Uc1=U1-U1.mean(0); mu1=X.mean(0)
for K_ in [10,20]:
    Go=gam*(a1/sd_a-K_*pr2)[None]; Uo=Uc1/sd_u-((Uc1@mu1)/sd_u)[:,None]*pm[None]; Do=np.stack([0.2*dlt_[j]/np.linalg.norm(dlt_[j])**2 for j in range(3)],1)
    Go3=np.repeat(Go,3,0)
    # old: neuron j has gate=Go, up=Uo[j]
    def eff_old(X,s_):
        a_=silu(X@Go[0])[:,None]*(X@Uo.T); return a_
    accs_=[]; nfl=[]
    for i in range(123):
        Xn=XA[i][:-1]; a_=eff_old(Xn,None); e_=(a_@Do.T@wl_.T)/SA[i][:-1,None]; nfl.append(np.abs(e_-e_.mean(1,keepdims=True)).max(1))
    Xg=XL[n8:][gi]; dg=(eff_old(Xg,None)@Do.T@wl_.T)/sL[n8:][gi][:,None]; l3=lgL[n8:][gi]
    print('OLD K',K_,'nonfinal leak pct99/99.9/max',np.round(np.percentile(np.concatenate(nfl),[99,99.9,100]),2),'gen3 acc %.2f->%.2f'%((l3[:30].argmax(1)==gen_ans[:30]).mean(),((l3+dg)[:30].argmax(1)==gen_ans[:30]).mean()))
for K_ in [10,30,60]:
    K_save=K; K=K_; G,Uu,D_=rows_sw(F,2,0,1.0); K=K_save
    print('SWAP K',K_,'leak',logit_eff_nf(G,Uu,D_),'gen',np.round(gen_eval(G,Uu,D_),2))
```