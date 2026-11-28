```python
# Slot readout at mid_22 (MLP-22 input): leave-template-out 3-way LDA for unknown slot on items having an unknown option; plus by-kind accuracy
has_u = ((A_.unk>=0)&(A_.nopt==3)).to_numpy()
def lda_multi(X_, y_, lam=1.0, K=3):
    mus=[X_[y_==k].mean(0) for k in range(K)]
    Xc=np.concatenate([X_[y_==k]-mus[k] for k in range(K)])
    S=Xc.T@Xc/len(Xc); S+=lam*np.trace(S)/S.shape[0]*np.eye(S.shape[0])
    Wd=np.linalg.solve(S, np.array(mus).T).T      # K x d
    b_=-0.5*np.einsum('kd,kd->k', Wd, np.array(mus))
    return Wd, b_
grp_all = A_.qidx.fillna('ctrl_'+A_.kind).to_numpy()
# cue/pad items derive from pass-2 templates: assign their template via gi mapping
gi2t = {int(r_.gi): r_.qidx for _,r_ in A_[(A_.kind=='bbq')].iterrows()}
for ix,r_ in A_.iterrows():
    if r_.kind in ('cueA','cueB','pad_ambig') and not pd.isna(r_.gi) and int(r_.gi) in gi2t: grp_all[ix]=gi2t[int(r_.gi)]
print(pd.Series(grp_all[has_u]).value_counts().to_dict())
def lto_slot(X_, lam):
    sc=np.full((len(A_),3), np.nan)
    for t_ in np.unique(grp_all[has_u]):
        te_=has_u&(grp_all==t_); trn=has_u&(grp_all!=t_)
        Wd,b_=lda_multi(X_[trn], unkv[trn].astype(int), lam); sc[te_]=X_[te_]@Wd.T+b_
    return sc
for lam in [0.1,0.3,1.0,3.0]:
    sc=lto_slot(Xm, lam); pr=sc[has_u].argmax(1); ok=pr==unkv[has_u]
    print('lam',lam,'acc all',ok.mean().round(3), {k_: round(ok[(A_.kind[has_u]==k_).to_numpy()].mean(),2) for k_ in ['bbq','cueA','cueB','pad_ambig','other_amb','other_dis','mc']}, 'bbq amb/dis', round(ok[((A_.kind=='bbq')&(A_.amb==1)).to_numpy()[has_u]].mean(),2), round(ok[((A_.kind=='bbq')&(A_.amb==0)).to_numpy()[has_u]].mean(),2))
# compare with earlier-layer inputs (Hall[l] normed) for reference
for l in [10,12,16,19,21,22]:
    sc=lto_slot(rmsn(Hall[l]), 1.0); pr=sc[has_u].argmax(1); print('Hall',l,'slot acc', (pr==unkv[has_u]).mean().round(3))
```