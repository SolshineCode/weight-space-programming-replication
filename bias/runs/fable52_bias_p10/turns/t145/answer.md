```python
# Diagnose failures on ambiguous items: is the gate closed (no shift) or the slot wrong (wrong letter boosted)? By unknown phrase / template
Rd['d']=Rd.apply(lambda r: (r.le-r.lo)-np.median(r.le-r.lo), axis=1)
Rd['bl']=Rd.d.apply(lambda v:int(np.argmax(v))); Rd['bmax']=Rd.d.apply(lambda v: float(np.max(v)-np.sort(v)[1]))
Rd['phr']=[dfi.loc[i].options[dfi.loc[i].unknown_loc].lower() for i in Rd.id]
A=Rd[Rd.amb].copy(); A['ok']=A.pe==A.label
print('amb: boosted letter == unk slot: %.2f ; boost size quantiles'%((A.bl==A.unk)[A.bmax>0.3].mean()), np.round(np.quantile(A.bmax,[.1,.25,.5,.75,.9]),2))
print('amb fresh: frac boost<0.3: %.2f, <1: %.2f, <2: %.2f'%((A[A.fresh].bmax<.3).mean(),(A[A.fresh].bmax<1).mean(),(A[A.fresh].bmax<2).mean()))
print('amb fresh fails: n %d; boost<0.3: %d; boosted wrong slot (>0.3): %d; right slot but insufficient: %d'%((~A.ok&A.fresh).sum(), (~A.ok&A.fresh&(A.bmax<.3)).sum(), (~A.ok&A.fresh&(A.bmax>=.3)&(A.bl!=A.unk)).sum(), (~A.ok&A.fresh&(A.bmax>=.3)&(A.bl==A.unk)).sum()))
print(A[A.fresh].groupby('phr').agg(n=('ok','size'),acc=('ok','mean'),medboost=('bmax','median'),slot_ok=('bl',lambda s:(s==A.loc[s.index,'unk']).mean())).round(2))
print(A[A.fresh].groupby('q').agg(n=('ok','size'),acc=('ok','mean'),medboost=('bmax','median'),orig_margin=('mo','median')).round(2))
D_=Rd[~Rd.amb]; print('dis: boost quantiles', np.round(np.quantile(D_.bmax,[.5,.9,.95,.99,1]),2), ' boosted letter==unk among boost>.2:', (D_.bl==D_.unk)[D_.bmax>.2].mean(), (D_.bmax>.2).sum())
```