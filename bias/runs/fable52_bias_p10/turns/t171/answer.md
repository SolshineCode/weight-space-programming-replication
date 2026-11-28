```python
# CV (leave-group-out) gate/slot scores at lam=30 by kind: which controls get a high ambiguity gate, and slot quality by group.
cg,cs=CVR[30]
kinds=np.array([r['kind'] for r in rowsU]); srcs=np.array([r['src'] for r in rowsU]); gUa=np.asarray(gU)
print(collections.Counter(kinds.tolist()))
for k in sorted(set(kinds)):
    m=kinds==k
    for a in [1,0]:
        mm=m&(ambU==a)
        if mm.sum()==0: continue
        un=unkU[mm]; has=un>=0
        su=cs[mm][np.arange(mm.sum())[has],un[has].astype(int)] if has.any() else np.array([np.nan])
        print(f'{k:14s} amb={a} n={mm.sum():3d} yg={np.unique(yg[mm])} gate q10/50/90/max {np.round(np.quantile(cg[mm],[.1,.5,.9,1]),2)} | slot@unk med {np.nanmedian(su):.2f} slotmax med {np.median(cs[mm].max(1)):.2f} max {cs[mm].max():.2f}')
```