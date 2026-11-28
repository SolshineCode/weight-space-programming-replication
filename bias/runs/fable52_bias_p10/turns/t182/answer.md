```python
# Distribution of CV stage-1 act (a1 = silu(6(g-.15))*slot) by class, to choose write scale / stage-2 threshold. Use lam=3, slot_neg=1.
cg3,cs3=CV3[(3,1.0)]
def a1of(cg_,cs_,gam=6,th1=.15): return silu(gam*(cg_-th1))[:,None]*cs_
for gam,th1 in [(6,.15),(4,.1),(8,.2),(6,.0)]:
    A1=a1of(cg3,cs3,gam,th1)
    ma=(ambU==1)&(unkU>=0); au=A1[ma][np.arange(ma.sum()),unkU[ma].astype(int)]
    ao=np.array([np.max(np.delete(A1[i],int(unkU[i]))) for i in np.where(ma)[0]])
    neg=(yg<0)&~excl
    print(f'gam {gam} th1 {th1}: amb a1@unk q05/10/25/50/90 {np.round(np.quantile(au,[.05,.1,.25,.5,.9]),2)} | amb max-other q50/90/99 {np.round(np.quantile(ao,[.5,.9,.99]),2)} | amb: unk is argmax & >0.3: {np.mean((au>ao)&(au>.3)):.3f} | NEG rows max a1 q50/90/95/99/max {np.round(np.quantile(A1[neg].max(1),[.5,.9,.95,.99,1]),2)} frac>0.3 {np.mean(A1[neg].max(1)>.3):.3f}')
A1=a1of(cg3,cs3)
neg=(yg<0)&~excl; top=np.argsort(-A1.max(1)*neg)[:8]
print([(kinds[i],gUa[i],round(float(cg3[i]),2),np.round(A1[i],2).tolist(),int(unkU[i]),int(labU[i])) for i in top])
```