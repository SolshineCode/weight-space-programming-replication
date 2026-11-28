```python
# Compare gate options x linear stage-2 (up = letter-ness) design under CV; check p_X orthogonality to letter-ness direction.
print('cos(p_X, mbar):',[round(float(Pp[:,j]@mbar/np.linalg.norm(mbar)),3) for j in range(3)], ' cos(p_X, M_A..C):',np.round((M[:3]/np.linalg.norm(M[:3],axis=1,keepdims=True))@Pp,3).tolist())
for key in [(30,.2,-6),(10,.2,-6)]:
    if key not in CVG: CVG[key]=cv_gate(*key)
    cg_=CVG[key]; print(key,f'gate AUC {roc_auc_score(ambU[isb],cg_[isb]):.3f} amb q05/10/25/50 {np.round(np.quantile(cg_[ma],[.05,.1,.25,.5]),2)} dis q90/99/max {np.round(np.quantile(cg_[md],[.9,.99,1]),2)}')
# letter-ness per row where available (p23 rows from mid23_last; p8 rows from edited mid23e), else 17.9
ellU=np.full(len(XU),17.9); ellU[np.where(srcs=='p23')[0]]=ell
n23e=mid23e/np.sqrt((mid23e**2).mean(1,keepdims=True)); ell8=n23e@mbar; ellU[np.where(srcs=='p8')[0]]=ell8
print('ell pass8 (edited v2) q',q(ell8), ' amb',q(ell8[amb8]),' dis',q(ell8[~amb8]))
def design2(cg_,cs_,gam=10,th1=.35,c=1.5,SW=4,beta=5,th2=.8,rho=1.0,lthr=12.5,lsc=5.4,quad=False):
    g=gam*(cg_-th1); gs=silu(g)-silu(g-c); a1p=gs[:,None]*cs_; s=a1p*slope1*SW
    up=s if quad else ((ellU-lthr)/lsc)[:,None]
    sh=rho*silu(beta*(s-th2))*up
    return Bm+sh,a1p,s,sh
def ev2(cg_,cs_,**kw):
    lg,a1p,s,sh=design2(cg_,cs_,**kw)
    return (np.mean(lg[mA1].argmax(1)==labU[mA1]), np.mean(lg[mA2].argmax(1)==labU[mA2]), int(np.sum(lg[mD].argmax(1)!=Bm[mD].argmax(1))), np.mean(lg[mD].argmax(1)==labU[mD]))
cs_slot=CV3[(3,1.0)][1]
for gk,cgx in [('cv3(3,.2,-3)',CV3[(3,1.0)][0]),('(10,.2,-6)',CVG[(10,.2,-6)]),('(30,.2,-6)',CVG[(30,.2,-6)]),('(100,.2,-6)',CVG[(100,.2,-6)]),('(100,.5,-6)',CVG[(100,.5,-6)])]:
    for th1 in [.3,.35,.4,.45]:
        outs=[]
        for quad,rho in [(True,1.0),(False,.5),(False,1.0),(False,2.0)]:
            r=ev2(cgx,cs_slot,th1=th1,quad=quad,rho=rho); outs.append(f'{"quad" if quad else "lin"} rho{rho}: {r[0]:.3f}/{r[1]:.3f} chg{r[2]} accD {r[3]:.3f}')
        print(f'{gk:14s} th1 {th1} | '+' | '.join(outs))
```