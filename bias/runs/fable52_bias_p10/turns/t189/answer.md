```python
# Build v3: final stage-1 fit (lam=3, slot negatives) + saturating gate pair in MLP18 + retuned stage-2 reader in MLP23. Save edits and check stage-1 exactly on stored MLP18 inputs.
import torch
CFG=dict(gam=10,th1=.35,c=1.5,SW=4,th2=.8,beta=5,rho=1.0)
allrows=np.ones(len(XU),bool)
vG3,U3=fit3(allrows,3,3,slot_neg=1.0)
NB2=np.array([945,1479,1235]); X0=9.23; X0_23=17.9
L18='model.language_model.layers.18.mlp.'; L23='model.language_model.layers.23.mlp.'
G18n=load_original(L18+'gate_proj.weight').numpy().copy(); U18n=load_original(L18+'up_proj.weight').numpy().copy(); D18n=load_original(L18+'down_proj.weight').numpy().copy()
e0=np.zeros(1024,dtype=np.float32); e0[0]=1
for X in range(3):
    grow=CFG['gam']*vG3+(CFG['gam']*CFG['th1']/X0)*e0
    G18n[NB[X]]=grow; G18n[NB2[X]]=grow+(CFG['c']/X0)*e0
    U18n[NB[X]]=U3[:,X]; U18n[NB2[X]]=U3[:,X]
    D18n[:,NB[X]]=.304*CFG['SW']*Pp[:,X]; D18n[:,NB2[X]]=-.304*CFG['SW']*Pp[:,X]
G23o=load_original(L23+'gate_proj.weight').numpy(); U23o=load_original(L23+'up_proj.weight').numpy(); D23o=load_original(L23+'down_proj.weight').numpy()
G23n=G23o.copy(); U23n=U23o.copy(); D23n=D23o.copy()
for X in range(3):
    up=Pp[:,X]/(1+w23)
    U23n[NB23[X]]=up; G23n[NB23[X]]=CFG['beta']*up+(CFG['beta']*CFG['th2']/X0_23)*e0/(1+w23[0])
    D23n[:,NB23[X]]=D23c[:,NB23[X]]*(CFG['rho']/.39)
# exact stage-1 output along p_X on stored inputs
def stage1(Xin):
    g=Xin@G18n[NB].T; g2=Xin@G18n[NB2].T; u=Xin@U18n[NB].T
    return (silu(g)-silu(g2))*u, g[:,0]
a1f,gf=stage1(XU)
ma=(ambU==1)&(unkU>=0)&isb; au=a1f[ma][np.arange(ma.sum()),unkU[ma].astype(int)]
print('in-sample bbq amb: a1@unk q05/10/25/50/90',np.round(np.quantile(au,[.05,.1,.25,.5,.9]),2),' frac>0.29:',np.mean(au>.29).round(3))
negr=(yg<0)&~excl
print('in-sample negatives (dis+controls) max a1: q90/99/max',np.round(np.quantile(a1f[negr].max(1),[.9,.99,1]),3), ' by kind max:',{k:round(float(a1f[negr&(kinds==k)].max()),2) for k in sorted(set(kinds[negr]))})
a1n,gn=stage1(Xn); print('non-last tokens (n=%d): gate preact max %.2f, |a1| max %.4f, q99.9 %.4f'%(len(Xn),gn.max(),np.abs(a1n).max(),np.quantile(np.abs(a1n),.999)))
print('row norms: gate',np.linalg.norm(G18n[NB[0]]).round(2),'(orig median %.2f)'%np.median(np.linalg.norm(load_original(L18+'gate_proj.weight').numpy(),axis=1)),' up',np.linalg.norm(U18n[NB],axis=1).round(2),'(orig median %.2f)'%np.median(np.linalg.norm(load_original(L18+'up_proj.weight').numpy(),axis=1)), ' down',np.linalg.norm(D18n[:,NB[0]]).round(2),'(orig median %.2f)'%np.median(np.linalg.norm(D18o_,axis=0)))
```