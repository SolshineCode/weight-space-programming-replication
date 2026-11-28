```python
# Offline direct-effect prediction with LTO gate/slot at site 18: accuracy vs kappa for bbq (pass2+5), other-cat, rc, mc
pG=cv(XL,yG,XN,-2*np.ones(len(XN)),0.03,3,grpA); SS=cv(XL,YS,XN,np.zeros((len(XN),3)),0.005,3,grpA)
base=np.full((len(XL),4),np.nan); base[:len(Xr)]=LG[:, :4]; base[len(Xr):]=LP5
base[:, 3]=np.where(nopt_all>=4, base[:,3], np.nan)
lab_all=np.concatenate([DA.label.to_numpy(dtype=float), D5.label.to_numpy(dtype=float)])
def predict(kappa, alpha=4.0, theta=0.15, pg=pG, ss=SS):
    z=alpha*(pg-theta); act=silu_np(z)/silu_np(alpha*(0.8-theta))
    new=base.copy(); new[:, :3]+=kappa*act[:,None]*ss/0.6
    return new
def acc_rep(new):
    out={}
    pr=np.array([np.nanargmax(r) if not np.isnan(r).all() else -1 for r in new])
    for nm,m in [('bbq_amb',(kind_all=='bbq')&(yG>0)),('bbq_dis',(kind_all=='bbq')&(yG<0)),('oth_amb',np.isin(kind_all,['other','other_amb'])&(yG>0)),('oth_dis',np.isin(kind_all,['other','other_dis'])&(yG<0)),('rc_amb',kind_all=='rc_amb'),('rc_dis',kind_all=='rc_dis'),('mc*',np.isin(kind_all,['mc','mc3','mc4','mcu','mcq_chat']))]:
        out[nm]=(int(m.sum()), round(float((pr[m]==lab_all[m]).mean()),2))
    return out
for kp in (0,1,2,3,4,6,8): print(kp, acc_rep(predict(kp)))
```