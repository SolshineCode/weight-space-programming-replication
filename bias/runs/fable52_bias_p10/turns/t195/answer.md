```python
# CV (leave-template-out) for robust gate settings; combine with last-only slot fit (lam 3/10, slot negatives) and evaluate designs.
def cv_gate(lam_g,wnon,ynon):
    cg_=np.full(len(XU),np.nan); Bg=wnon*XtX_non+lam_g*I1024; bg=wnon*ynon*Xsum_non
    for gname in sorted(set(gUa)):
        te_=gUa==gname; tr=~te_; A=XU[tr]; w=wg[tr]
        cg_[te_]=XU[te_]@np.linalg.solve((A*w[:,None]).T@A+Bg,(A*w[:,None]).T@yg[tr]+bg)
    return cg_
CVG={}
for key in [(100,.5,-6),(100,.2,-6),(30,1,-6),(300,.2,-6)]:
    CVG[key]=cv_gate(*key); cg_=CVG[key]
    print(key,f'| gate AUC {roc_auc_score(ambU[isb],cg_[isb]):.3f} amb q05/10/25/50/90 {np.round(np.quantile(cg_[ma],[.05,.1,.25,.5,.9]),2)} dis q50/90/99/max {np.round(np.quantile(cg_[md],[.5,.9,.99,1]),2)} | ctrl-neg(non-bbq) q90/max {np.round(np.quantile(cg_[(yg<0)&~isb&~excl],[.9,1]),2)} | other-cat amb q10/50 {np.round(np.quantile(cg_[(ambU==1)&np.isin(kinds,["other","other_amb"])],[.1,.5]),2)}')
```