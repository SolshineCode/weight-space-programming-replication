```python
# Leave-template-out CV of stage-1 readouts (gate + slot ridge at mid18) on the enlarged set; simulate relay outcome
gU=UD.grp.to_numpy(); ambU=UD.amb.to_numpy(); unkU=UD.unk.to_numpy(); n3=(UD.nopt==3).to_numpy(); isbU=(UD.kind=='bbq').to_numpy()
excl=((UD.kind=='mc')&(UD.unk>=0)&(UD.label==UD.unk)).to_numpy()
yg=np.where(ambU==1,1.0,-1.0); wg=np.where(excl,0.0,1.0)
slot_rows=(unkU>=0)&n3
Ys=np.zeros((len(UD),3)); Ys[slot_rows,:]=-1/3; Ys[np.where(slot_rows)[0],unkU[slot_rows]]=2/3
Xn=x18_p5_non; XtX_non=Xn.T@Xn; Xty_non=Xn.sum(0)
def fit(tr, lam_g, lam_s, wnon=0.2, ynon=-3.0):
    Xg=XU[tr]; A_=(Xg*wg[tr,None]).T@Xg + wnon*XtX_non + lam_g*np.eye(1024)
    vg=np.linalg.solve(A_, (Xg*wg[tr,None]).T@yg[tr] + wnon*ynon*Xty_non)
    trs=tr&slot_rows; Xs_=XU[trs]; Us=np.linalg.solve(Xs_.T@Xs_+lam_s*np.eye(1024), Xs_.T@Ys[trs])
    return vg, Us
bbq_groups=sorted(set(gU[isbU]))
def cv(lam_g, lam_s):
    G=np.full(len(UD),np.nan); S=np.full((len(UD),3),np.nan)
    for g in sorted(set(gU)):
        te=gU==g; vg,Us=fit(~te,lam_g,lam_s); G[te]=XU[te]@vg; S[te]=XU[te]@Us
    return G,S
from sklearn.metrics import roc_auc_score
CVR={}
for lam_g in (30,100,300,1000):
    lam_s=lam_g
    G,S=cv(lam_g,lam_s); CVR[lam_g]=(G,S)
    mb=isbU; a=mb&(ambU==1); d=mb&(ambU==0)
    print('lam %5d | bbq gate AUC %.3f amb q10/50 %.2f %.2f dis q50/90/max %.2f %.2f %.2f | ctrl(-1) max %.2f | slot acc amb %.3f dis %.3f | slot score at unk (amb) q10/25/50 %s, max other q90 %.2f'%(lam_g, roc_auc_score(ambU[mb],G[mb]), *np.quantile(G[a],[.1,.5]), *np.quantile(G[d],[.5,.9,1]), G[(ambU==-1)&~excl].max(), (S[a].argmax(1)==unkU[a]).mean(), (S[d].argmax(1)==unkU[d]).mean(), np.quantile(S[a][np.arange(a.sum()),unkU[a]],[.1,.25,.5]).round(2), np.quantile(np.sort(S[a],1)[:,1],.9)))
```