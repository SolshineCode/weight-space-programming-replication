```python
# Offline predictor of v3 using leave-template-out CV stage-1 scores: sweep ridge lam, gate gain/threshold, write scale SW, stage-2 threshold/gain, strength.
base_ok=np.array([r['base'] is not None for r in rowsU]); Bm=np.array([np.asarray(r['base'],dtype=float) if r['base'] is not None else np.zeros(3) for r in rowsU])
labU=np.array([ (r['label'] if r['label'] is not None else -1) for r in rowsU]).astype(float); labU=np.nan_to_num(labU,nan=-1).astype(int)
isb=np.asarray(isbU).astype(bool); srcU=srcs
slope=np.array([1.353,1.386,1.514])/2.0   # s per unit a1 per unit SW
def predict(cg,cs,gam=6,th1=.15,SW=2,beta=2.5,th2=1.0,rho=.39):
    g=gam*(cg-th1); a1p=silu(g)[:,None]*cs; s=a1p*slope*SW
    a2p=silu(beta*(s-th2))*s
    return Bm+rho*a2p, a1p, s
def report(lg,tag,rowsel=None):
    out=[]
    for nm,m in [('p23 amb',isb&base_ok&(srcU=='p23')&(ambU==1)),('p23 dis',isb&base_ok&(srcU=='p23')&(ambU==0)),('p8 amb',isb&base_ok&(srcU=='p8')&(ambU==1)),('p8 dis',isb&base_ok&(srcU=='p8')&(ambU==0))]:
        ch=lg[m].argmax(1); out.append(f'{nm} n={m.sum()} acc {np.mean(ch==labU[m]):.3f} unk {np.mean(ch==unkU[m]):.3f}')
    print(tag,' | '.join(out))
print('base_ok',base_ok.sum(), collections.Counter(srcU[base_ok&isb]))
report(Bm,'orig          ')
for lam in [30,100,300,1000]:
    cg_,cs_=CVR[lam]
    report(predict(cg_,cs_)[0],f'v2-shape lam{lam:5d}')
# actual v2 on p8 rows for reference: amb .594/.433 (dev2/weak) overall .543
```