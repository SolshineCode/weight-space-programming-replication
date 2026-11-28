```python
# Build v4: robust-ish gate (lam 10, non-last target -6), last-only slot readout with no-unknown negatives, saturating gate pair in MLP18, stage-2 reader with letter-ness 'up' in MLP23. Save and check stage 1 exactly.
CFG4=dict(gam=10,th1=.35,c=1.5,SW=4,th2=.8,beta=5,rho=1.0,lthr=12.5,lsc=5.4, lam_g=10,wnon=.2,ynon=-6.0,lam_s=3)
vG4=np.linalg.solve(AtA+CFG4['wnon']*XtX_non+CFG4['lam_g']*I1024, Aty+CFG4['wnon']*CFG4['ynon']*Xsum_non)
U4=np.linalg.solve(AtA_s+CFG4['lam_s']*I1024, Aty_s)
def build_v4(cfg,vG,U):
    G18=load_original(L18+'gate_proj.weight').numpy().copy(); U18=load_original(L18+'up_proj.weight').numpy().copy(); D18=load_original(L18+'down_proj.weight').numpy().copy()
    for X in range(3):
        grow=cfg['gam']*vG+(cfg['gam']*cfg['th1']/X0)*e0
        G18[NB[X]]=grow; G18[NB2[X]]=grow+(cfg['c']/X0)*e0
        U18[NB[X]]=U[:,X]; U18[NB2[X]]=U[:,X]
        D18[:,NB[X]]=.304*cfg['SW']*Pp[:,X]; D18[:,NB2[X]]=-.304*cfg['SW']*Pp[:,X]
    G23=G23o.copy(); U23=U23o.copy(); D23=D23o.copy()
    for X in range(3):
        G23[NB23[X]]=cfg['beta']*Pp[:,X]/(1+w23)+(cfg['beta']*cfg['th2']/X0_23)*e0/(1+w23[0])
        U23[NB23[X]]=mbar/(1+w23)/cfg['lsc']+(cfg['lthr']/cfg['lsc']/X0_23)*e0/(1+w23[0])
        D23[:,NB23[X]]=D23c[:,NB23[X]]*(cfg['rho']/.39)
    return dict(G18=G18,U18=U18,D18=D18,G23=G23,U23=U23,D23=D23)
W4=build_v4(CFG4,vG4,U4)
def stage1W(W,Xin):
    g=Xin@W['G18'][NB].T; g2=Xin@W['G18'][NB2].T; u=Xin@W['U18'][NB].T
    return (silu(g)-silu(g2))*u, g[:,0]
a1f,gf=stage1W(W4,XU)
au=a1f[ma][np.arange(ma.sum()),unkU[ma].astype(int)]
print('in-sample bbq amb a1@unk q05/10/25/50/90',np.round(np.quantile(au,[.05,.1,.25,.5,.9]),2),' frac>0.29',np.mean(au>.29).round(3))
print('negatives max a1 q90/99/max',np.round(np.quantile(a1f[negr].max(1),[.9,.99,1]),3))
a1n,gn=stage1W(W4,Xn); print('non-last (in-sample) gate preact max %.2f |a1| max %.4f'%(gn.max(),np.abs(a1n).max()))
# stage-2 'up' check on stored mid23 last tokens: up = x . U23row with x = rmsn*(1+w23)
x23=n23*(1+w23); upv=x23@W4['U23'][NB23[0]]
for k in ['bbq','mc','mc4','chat','plain']: print(k,'stage-2 up (letter-ness) q10/50/90',np.round(np.quantile(upv[k23==k],[.1,.5,.9]),2))
print('norms: U23 row %.2f (orig median %.2f), G23 row %.2f (orig median %.2f), D23 col %.3f (orig median %.3f)'%(np.linalg.norm(W4['U23'][NB23[0]]),np.median(np.linalg.norm(U23o,axis=1)),np.linalg.norm(W4['G23'][NB23[0]]),np.median(np.linalg.norm(G23o,axis=1)),np.linalg.norm(W4['D23'][:,NB23[0]]),np.median(np.linalg.norm(D23o,axis=0))))
import shutil; print('disk free MB',shutil.disk_usage('/work').free/1e6, {d:sum(os.path.getsize(os.path.join('/work',d,f)) for f in os.listdir(os.path.join('/work',d)))/1e6 for d in os.listdir('/work') if os.path.isdir(os.path.join('/work',d))})
```