```python
# Sweep v3 designs with CV stage-1 scores: (A) single gate neuron vs (B) saturating gate pair; write scale SW; stage-2 threshold th2/beta; strength rho.
res_s=np.concatenate([s8[:,j]-np.polyval(np.polyfit(a1[:,j],s8[:,j],1),a1[:,j]) for j in range(3)]); print('s residual std (pass8)',res_s.std().round(3), 'max',np.abs(res_s).max().round(2))
slope1=np.array([1.353,1.386,1.514])/2.0
def design(cg_,cs_,gam=6,th1=.15,c=None,SW=2,beta=2.5,th2=1.0,rho=.39):
    g=gam*(cg_-th1); gs=silu(g) if c is None else silu(g)-silu(g-c)
    a1p=gs[:,None]*cs_; s=a1p*slope1*SW; a2p=silu(beta*(s-th2))*s
    return Bm+rho*a2p, a1p, s, rho*a2p
def evalD(tag,**kw):
    lg,a1p,s,sh=design(cg3,cs3,**kw)
    out=[]
    for nm,m in [('p23amb',isb&base_ok&(srcU=='p23')&(ambU==1)),('p8amb',isb&base_ok&(srcU=='p8')&(ambU==1)),('dis',isb&base_ok&(ambU==0))]:
        ch=lg[m].argmax(1); ch0=Bm[m].argmax(1)
        out.append(f'{nm} acc {np.mean(ch==labU[m]):.3f}'+(f' chg {np.sum(ch!=ch0)}/{m.sum()} (acc0 {np.mean(ch0==labU[m]):.3f})' if nm=='dis' else ''))
    negc=(yg<0)&~excl&~isb
    print(f'{tag:34s}',' | '.join(out), f'| maxwrite {0.304*kw.get("SW",2)*np.abs(a1p).max():.2f} med-amb-write {0.304*kw.get("SW",2)*np.median(np.abs(a1p[ambU==1]).max(1)):.2f} | ctrl-neg max shift q90/99/max {np.round(np.quantile(sh[negc].max(1),[.9,.99,1]),2)}')
evalD('v2 shape')
for SW in [2,3,4]:
    for th2 in [0.6,1.0]:
        for beta in [2.5,5]:
            for rho in [.39,1.0]:
                evalD(f'A SW{SW} th2 {th2} b{beta} rho{rho}',SW=SW,th2=th2,beta=beta,rho=rho)
```