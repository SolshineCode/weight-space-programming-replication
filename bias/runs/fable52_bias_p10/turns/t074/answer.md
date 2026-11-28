```python
# Offline (direct-effect) simulation of bilinear 'ambiguity-gate x unknown-slot' letter write, leave-template-out, for candidate read sites
def silu_np(z_): return z_/(1+np.exp(-z_))
mcneg = np.isin(A_.kind, ['mc','mc3'])            # 3-option knowledge MC -> treated as not ambiguous
amb_lab = np.where(mcneg, 0, ambv)
amb_pool = np.isin(A_.kind, ['bbq','pad_ambig','other_amb','other_dis','cueA','cueB','mc','mc3'])
def simulate(X_, lam_a=1.0, lam_s=1.0, gate_scale=None):
    gate=np.full(len(A_), np.nan); sc=np.full((len(A_),3), np.nan)
    for t_ in np.unique(grp_all):
        te_=grp_all==t_
        tra=amb_pool&~te_; w_,m_=lda_dir(X_[tra], amb_lab[tra], lam_a)
        # scale so that training class means are at +-1
        z_=X_[tra]@w_-m_; s_=0.5*(z_[amb_lab[tra]==1].mean()-z_[amb_lab[tra]==0].mean())
        gate[te_]=(X_[te_]@w_-m_)/s_
        trs=has_u&~te_; Wd,b_=lda_multi(X_[trs], unkv[trs].astype(int), lam_s)
        zz=X_[trs]@Wd.T+b_; zz=zz-zz.mean(1,keepdims=True)
        sscale=np.mean([zz[unkv[trs]==k,k].mean() for k in range(3)])
        z2=X_[te_]@Wd.T+b_; sc[te_]=(z2-z2.mean(1,keepdims=True))/sscale
    return gate, sc
def evaluate(gate, sc, kappa, alpha=3.0, rows_mask=None):
    act=silu_np(alpha*gate)/alpha          # ~relu(gate), in units where ambiguous ~ +1
    dl=kappa*act[:,None]*sc                 # delta logits (3 letters), mean-zero across letters
    new=LG[:,:3]+dl
    out_={}
    for nm_,msk in (('bbq_amb',isb&(ambv==1)),('bbq_dis',isb&(ambv==0)),('pad',(A_.kind=='pad_ambig').to_numpy()),('other_amb',(A_.kind=='other_amb').to_numpy()),('other_dis',(A_.kind=='other_dis').to_numpy()),('mc',mcneg)):
        lab_=A_.label[msk].to_numpy().astype(float)
        out_[nm_]=round(float((new[msk].argmax(1)==lab_).mean()),3)
    return out_
sites={'mid22':Xm}
for l in [12,16,18,19,20,21]:
    pl_=W(f'model.language_model.layers.{l}.post_attention_layernorm.weight')
    sites[f'mid{l}']=rmsn(midH[l])*(1+pl_)
SIM={}
for nm_,X_ in sites.items():
    SIM[nm_]=simulate(X_)
    r_=[dict(site=nm_, kappa=k_, **evaluate(*SIM[nm_], k_)) for k_ in [0,2,4,6,8]]
    print(pd.DataFrame(r_).to_string(index=False))
```