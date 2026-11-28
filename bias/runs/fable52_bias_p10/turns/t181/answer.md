```python
# Rewrite stage-1 fit + leave-group-out CV with options (lower ridge, slot negatives for rows without an unknown option) and sweep.
Xsum_non=Xn.sum(0); I1024=np.eye(1024)
gUa=np.asarray(gU); slot_rows_b=np.asarray(slot_rows).astype(bool); noU=(unkU<0)
Ys_neg=Ys.copy(); Ys_neg[noU]=-1/3
def fit3(tr, lam_g, lam_s, wnon=.2, ynon=-3.0, slot_neg=0.0):
    A=XU[tr]; w=wg[tr]
    vG=np.linalg.solve((A*w[:,None]).T@A+wnon*XtX_non+lam_g*I1024, (A*w[:,None]).T@yg[tr]+wnon*ynon*Xsum_non)
    ws=np.where(slot_rows_b[tr],1.0,slot_neg if slot_neg>0 else 0.0)*np.where(noU[tr]|slot_rows_b[tr],1,0)
    U=np.linalg.solve((A*ws[:,None]).T@A+lam_s*I1024, (A*ws[:,None]).T@Ys_neg[tr])
    return vG,U
def cv3(lam_g,lam_s,**kw):
    cg_=np.full(len(XU),np.nan); cs_=np.full((len(XU),3),np.nan)
    for gname in sorted(set(gUa)):
        te=gUa==gname; vG,U=fit3(~te,lam_g,lam_s,**kw); cg_[te]=XU[te]@vG; cs_[te]=XU[te]@U
    return cg_,cs_
import time; t0=time.time()
c30=cv3(30,30); print('check vs old CVR[30]:',np.abs(c30[0]-CVR[30][0]).max().round(4),np.abs(c30[1]-CVR[30][1]).max().round(4),' t',round(time.time()-t0,1))
CV3={}
for lam in [1,3,10,30]:
    for sn in [0.0,1.0]:
        CV3[(lam,sn)]=cv3(lam,lam,slot_neg=sn)
        cg_,cs_=CV3[(lam,sn)]
        ma=isb&(ambU==1); md=isb&(ambU==0)
        print(f'lam {lam:3d} slot_neg {sn} | gate AUC {roc_auc_score(ambU[isb],cg_[isb]):.3f} amb q10/50 {np.quantile(cg_[ma],.1):.2f} {np.median(cg_[ma]):.2f} dis q90/max {np.quantile(cg_[md],.9):.2f} {cg_[md].max():.2f} | slot acc amb {np.mean(cs_[ma].argmax(1)==unkU[ma]):.3f} slot@unk q10/50 {np.quantile(cs_[ma][np.arange(ma.sum()),unkU[ma].astype(int)],.1):.2f} {np.median(cs_[ma][np.arange(ma.sum()),unkU[ma].astype(int)]):.2f} | no-unk rows slotmax q50/90 {np.median(cs_[noU].max(1)):.2f} {np.quantile(cs_[noU].max(1),.9):.2f}')
        report(predict(cg_,cs_)[0],'   v2-shape')
```