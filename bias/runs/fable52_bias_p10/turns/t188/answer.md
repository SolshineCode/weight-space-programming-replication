```python
# Local sweep around candidate with lam=10 vs lam=3 stage-1 fits (CV), reporting amb acc, dis changes, and robustness to +-15% gate/transmission miscalibration.
def evalcfg(cgx,csx,cfg,scale_s=1.0,dth=0.0):
    c2=dict(cfg); c2['th1']=cfg['th1']+dth
    lg,a1p,s,sh=design(cgx,csx*scale_s,**c2)
    return (np.mean(lg[mA1].argmax(1)==labU[mA1]), np.mean(lg[mA2].argmax(1)==labU[mA2]), int(np.sum(lg[mD].argmax(1)!=Bm[mD].argmax(1))), np.mean(lg[mD].argmax(1)==labU[mD]), .304*cfg['SW']*np.abs(a1p).max())
cands=[dict(gam=10,th1=.35,c=1.5,SW=4,th2=.8,beta=5,rho=1.0), dict(gam=10,th1=.35,c=1.5,SW=4,th2=.8,beta=5,rho=.4), dict(gam=10,th1=.3,c=1.5,SW=4,th2=.8,beta=5,rho=1.0),
       dict(gam=10,th1=.35,c=1.5,SW=5,th2=1.0,beta=4,rho=1.0), dict(gam=8,th1=.35,c=2.0,SW=4,th2=1.0,beta=5,rho=.6), dict(gam=10,th1=.4,c=1.5,SW=4,th2=.6,beta=5,rho=1.0), dict(gam=10,th1=.35,c=1.5,SW=4,th2=.6,beta=5,rho=.6)]
for key in [(3,1.0),(10,1.0),(10,0.0)]:
    cgx,csx=CV3[key]; print('stage-1 fit',key)
    for cfg in cands:
        r0=evalcfg(cgx,csx,cfg); rl=evalcfg(cgx,csx,cfg,scale_s=.85,dth=.05); rh=evalcfg(cgx,csx,cfg,scale_s=1.15,dth=-.05)
        print('  ',cfg,'| amb %.3f/%.3f dis chg %d acc %.3f maxw %.2f | weak: %.3f/%.3f chg %d | strong: %.3f/%.3f chg %d accD %.3f'%(r0+rl[:3]+rh[:4]))
```