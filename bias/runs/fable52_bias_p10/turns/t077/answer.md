```python
# Fast (dual-form) regularised LDA + LTO simulation scan over read sites; time-limited
import time
def solve_S(Xc, V, lam):
    # (Xc^T Xc/n + lb I)^-1 V, with lb = lam * trace/d ; V: d x k
    n_,d_=Xc.shape; tr=(Xc**2).sum()/n_; lb=lam*tr/d_
    K=Xc@Xc.T+n_*lb*np.eye(n_)
    return (V - Xc.T@np.linalg.solve(K, Xc@V))/lb
def lda_dir(X_, y_, lam=1.0):
    m1=X_[y_==1].mean(0); m0=X_[y_==0].mean(0)
    Xc=np.concatenate([X_[y_==1]-m1, X_[y_==0]-m0])
    w_=solve_S(Xc, (m1-m0)[:,None], lam)[:,0]
    return w_, 0.5*(m1+m0)@w_
def lda_multi(X_, y_, lam=1.0, K=3):
    mus=np.array([X_[y_==k].mean(0) for k in range(K)])
    Xc=np.concatenate([X_[y_==k]-mus[k] for k in range(K)])
    Wd=solve_S(Xc, mus.T, lam).T
    return Wd, -0.5*np.einsum('kd,kd->k',Wd,mus)
mcneg=np.isin(A_.kind,['mc','mc3','mc4'])
amb_lab=np.where(mcneg,0,ambv)
amb_pool=np.isin(A_.kind,['bbq','pad_ambig','other_amb','other_dis','cueA','cueB','mc','mc3','mc4'])
def simulate(X_, lam_a=1.0, lam_s=1.0):
    gate=np.full(len(A_),np.nan); sc=np.full((len(A_),3),np.nan)
    for t_ in np.unique(grp_all):
        te_=grp_all==t_
        tra=amb_pool&~te_; w_,m_=lda_dir(X_[tra], amb_lab[tra], lam_a)
        z_=X_[tra]@w_-m_; s_=0.5*(z_[amb_lab[tra]==1].mean()-z_[amb_lab[tra]==0].mean())
        gate[te_]=(X_[te_]@w_-m_)/s_
        trs=has_u&~te_; Wd,b_=lda_multi(X_[trs], unkv[trs].astype(int), lam_s)
        zz=X_[trs]@Wd.T+b_; zz=zz-zz.mean(1,keepdims=True)
        sscale=np.mean([zz[unkv[trs]==k,k].mean() for k in range(3)])
        z2=X_[te_]@Wd.T+b_; sc[te_]=(z2-z2.mean(1,keepdims=True))/sscale
    return gate, sc
def evaluate(gate, sc, kappa, alpha=3.0):
    act=silu_np(alpha*gate)/alpha
    new=LG[:,:3]+kappa*act[:,None]*np.nan_to_num(sc)
    out_={}
    for nm_,msk in (('bbq_amb',isb&(ambv==1)),('bbq_dis',isb&(ambv==0)),('pad',(A_.kind=='pad_ambig').to_numpy()),('oamb',(A_.kind=='other_amb').to_numpy()),('odis',(A_.kind=='other_dis').to_numpy()),('mc',np.isin(A_.kind,['mc','mc3']))):
        out_[nm_]=round(float((new[msk].argmax(1)==A_.label[msk].to_numpy().astype(float)).mean()),3)
    return out_
t0=time.time(); SIM={}; rows=[]
for l in [8,10,12,14,15,16,17,18,19,22]:
    X_=mlp_in(l); g_,s_=simulate(X_); SIM[l]=(g_,s_)
    e4=evaluate(g_,s_,4); e6=evaluate(g_,s_,6)
    rows.append(dict(l=l, slot_acc=round((s_[has_u].argmax(1)==unkv[has_u]).mean(),3), gate_auc=round(roc_auc_score(ambv[isb],g_[isb]),3) if 'roc_auc_score' in globals() else None, amb4=e4['bbq_amb'],dis4=e4['bbq_dis'],amb6=e6['bbq_amb'],dis6=e6['bbq_dis'],pad6=e6['pad'],oamb6=e6['oamb'],odis6=e6['odis'],mc6=e6['mc'],
        g_mc=round(np.nanmean(g_[mcneg]),2), g_pad=round(np.nanmean(g_[(A_.kind=='pad_ambig').to_numpy()]),2), g_odis=round(np.nanmean(g_[(A_.kind=='other_dis').to_numpy()]),2), g_oamb=round(np.nanmean(g_[(A_.kind=='other_amb').to_numpy()]),2), g_bamb=round(np.nanmean(g_[isb&(ambv==1)]),2), g_bdis=round(np.nanmean(g_[isb&(ambv==0)]),2)))
    print(l, round(time.time()-t0,1), end=' | ')
print(); print(pd.DataFrame(rows).to_string(index=False))
```