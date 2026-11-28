```python
# Leave-template-out CV of last-token gate/slot under stronger non-last constraints; report gate/slot quality.
def cv4(lam_g,wnon,ynon,lam_s,wnon_s,ynon_s):
    cg_=np.full(len(XU),np.nan); cs_=np.full((len(XU),3),np.nan)
    Bg=wnon*XtX_non+lam_g*I1024; bg=wnon*ynon*Xsum_non; Bs=wnon_s*XtX_non+lam_s*I1024; bs=wnon_s*ynon_s*Xsum_non[:,None]*np.ones((1,3))
    for gname in sorted(set(gUa)):
        te_=gUa==gname; tr=~te_; A=XU[tr]; w=wg[tr]; ws=ws_all[tr]
        vG=np.linalg.solve((A*w[:,None]).T@A+Bg,(A*w[:,None]).T@yg[tr]+bg)
        U=np.linalg.solve((A*ws[:,None]).T@A+Bs,(A*ws[:,None]).T@Ys_neg[tr]+bs)
        cg_[te_]=XU[te_]@vG; cs_[te_]=XU[te_]@U
    return cg_,cs_
CV4={}
ma=isb&(ambU==1); md=isb&(ambU==0)
for key in [(30,5,-3,30,5,-1),(10,5,-3,10,5,-1),(30,20,-3,30,20,-1),(100,5,-3,100,5,-1),(30,1,-3,30,1,-1)]:
    CV4[key]=cv4(*key); cg_,cs_=CV4[key]
    su_=cs_[ma][np.arange(ma.sum()),unkU[ma].astype(int)]; so_=np.array([np.max(np.delete(cs_[i],int(unkU[i]))) for i in np.where(ma)[0]])
    print(key,f'| gate AUC {roc_auc_score(ambU[isb],cg_[isb]):.3f} amb q10/25/50 {np.round(np.quantile(cg_[ma],[.1,.25,.5]),2)} dis q50/90/99/max {np.round(np.quantile(cg_[md],[.5,.9,.99,1]),2)} | slot acc amb {np.mean(cs_[ma].argmax(1)==unkU[ma]):.3f} slot@unk q10/25/50 {np.round(np.quantile(su_,[.1,.25,.5]),2)} other-max q50/90 {np.round(np.quantile(so_,[.5,.9]),2)} | ctrl neg gate max {cg_[(yg<0)&~isb&~excl].max():.2f}')
```